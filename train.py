import argparse
import math
import os
import random
import warnings

import gsplat
import torch
import torch.nn as nn
import yaml
import numpy as np
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from core.data import Blender
from core.libs import ConfigDict, ssim
from core.model import Simple3DGS


# APPEARANCE DECODER
class AppearanceDecoder(nn.Module):
    def __init__(self, num_images, embedding_dim=48):
        super().__init__()
        self.embeds = nn.Embedding(num_images, embedding_dim)
        nn.init.normal_(self.embeds.weight, std=0.01)

        self.net = nn.Sequential(
            nn.Conv2d(embedding_dim + 3, 64, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 6, 1) 
        )
        
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, rendered_rgb, img_idx=None):
        if not self.training or img_idx is None:
            return rendered_rgb, torch.tensor(0.0, device=rendered_rgb.device), None, None

        H, W = rendered_rgb.shape[0], rendered_rgb.shape[1]
        x = rendered_rgb.permute(2, 0, 1).unsqueeze(0) 

        emb = self.embeds(torch.tensor([img_idx], device=x.device))
        emb = emb.view(1, -1, 1, 1).expand(-1, -1, H, W)

        net_in = torch.cat([x, emb], dim=1)
        out = self.net(net_in) 
        
        gain = torch.exp(torch.tanh(out[:, :3, :, :]) * 1.5)
        bias = torch.tanh(out[:, 3:, :, :]) * 0.1

        adjusted_rgb = (x * gain + bias).clamp(0.0, 1.0)

        return adjusted_rgb.squeeze(0).permute(1, 2, 0), self.embeds.weight[img_idx], gain, bias


#  PEARSON DEPTH LOSS
def pearson_depth_loss(pred_depth, gt_depth):
    pred = pred_depth.reshape(-1)
    gt = -gt_depth.reshape(-1)
    
    pred_mean = pred - pred.mean()
    gt_mean = gt - gt.mean()
    
    cov = (pred_mean * gt_mean).mean()
    pred_var = (pred_mean ** 2).mean()
    gt_var = (gt_mean ** 2).mean()
    
    corr = cov / (torch.sqrt(pred_var * gt_var) + 1e-6)
    return 1.0 - corr

import torch.nn.functional as F

def pearson_depth_loss_lita(pred_depth, gt_depth, patch_size=128):
    pred = pred_depth.reshape(-1)
    gt = gt_depth.reshape(-1) 
    p_m, g_m = pred - pred.mean(), gt - gt.mean()
    global_corr = (p_m * g_m).mean() / (torch.sqrt((p_m ** 2).mean() * (g_m ** 2).mean()) + 1e-6)
    loss_global = 1.0 - global_corr

    pred_2d = pred_depth.squeeze(-1) 
    gt_2d = gt_depth 

    pred_unsqueeze = pred_2d.unsqueeze(0).unsqueeze(0)
    gt_unsqueeze = gt_2d.unsqueeze(0).unsqueeze(0) 

    pred_patches = F.unfold(pred_unsqueeze, kernel_size=patch_size, stride=patch_size) 
    gt_patches = F.unfold(gt_unsqueeze, kernel_size=patch_size, stride=patch_size)

    pred_patches = pred_patches.squeeze(0).t()
    gt_patches = gt_patches.squeeze(0).t()

    num_patches = pred_patches.shape[0]

    sample_size = max(1, num_patches // 2)
    indices = torch.randperm(num_patches, device=pred_depth.device)[:sample_size]
    
    p_sampled = pred_patches[indices] 
    g_sampled = gt_patches[indices]

    p_mean = p_sampled.mean(dim=1, keepdim=True)
    g_mean = g_sampled.mean(dim=1, keepdim=True)

    p_m_local = p_sampled - p_mean
    g_m_local = g_sampled - g_mean

    cov = (p_m_local * g_m_local).mean(dim=1)
    p_var = (p_m_local ** 2).mean(dim=1)
    g_var = (g_m_local ** 2).mean(dim=1)

    patch_corrs = cov / (torch.sqrt(p_var * g_var) + 1e-6)
    loss_local = (1.0 - patch_corrs).mean()

    return loss_global + loss_local

def train(config_path, device="cuda"):
    meta_cfg = ConfigDict(config_path=config_path)
    print(meta_cfg)
    cfg = meta_cfg.MODEL
    
    output_dir = os.path.join("outputs", meta_cfg.EXP_STR, meta_cfg.TIME_STR)
    os.makedirs(os.path.join(output_dir, "examples"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "test"), exist_ok=True)
    with open(os.path.join(output_dir, "config.yaml"), "w") as f:
        yaml.dump(dict(meta_cfg), f, default_flow_style=False)

    train_dataset = Blender(meta_cfg.DATASET, split="train")
    val_dataset = Blender(meta_cfg.DATASET, split="val", load_images=False)
    num_train = len(train_dataset._records_keys)

    model = Simple3DGS(cfg, train_dataset._data_info, num_train_images=num_train).to(device)
    print(f"Initialized {model.num_gaussians} Gaussians")
    
    app_decoder = AppearanceDecoder(num_train).to(device)

    lr_map = {
        "means": cfg.LR_MEANS,
        "quats": cfg.LR_QUATS,
        "scales": cfg.LR_SCALES,
        "opacities": cfg.LR_OPACITIES,
        "sh0": cfg.LR_SH0,
        "shN": cfg.LR_SHN,
    }
    optimizers = {}
    for name, param in model.splats.items():
        optimizers[name] = torch.optim.Adam([param], lr=lr_map[name], eps=1e-15)
        
    app_optimizer = torch.optim.Adam(app_decoder.parameters(), lr=1e-3, eps=1e-15)
    
    total_steps = cfg.TRAIN_TOTAL_STEP
    lr_final_factor = cfg.LR_MEANS_FINAL / cfg.LR_MEANS
    schedulers = {
        "means": torch.optim.lr_scheduler.ExponentialLR(
            optimizers["means"], gamma=lr_final_factor ** (1.0 / total_steps)
        )
    }

    strategy = gsplat.DefaultStrategy(
        verbose=True,
        refine_start_iter=cfg.DENSIFY_START_STEP,
        refine_stop_iter=cfg.DENSIFY_STOP_STEP,
        refine_every=cfg.DENSIFY_INTERVAL,
        grow_grad2d=cfg.DENSIFY_GRAD_THRESH,         
        reset_every=cfg.OPACITY_RESET_INTERVAL,
    )
    strategy_state = strategy.initialize_state(scene_scale=cfg.SCENE_SCALE)

    train_aug_images = []
    pbar = tqdm(range(total_steps))
    for step in pbar:
        if step > 0 and step % cfg.SH_UPGRADE_INTERVAL == 0:
            model.sh_degree = min(model.sh_degree + 1, model.sh_degree_max)

        img_idx = random.randint(0, num_train - 1)
        data = train_dataset[img_idx]
        
        raw_frame_name = train_dataset._records_keys[img_idx]
        frame_name = os.path.splitext(raw_frame_name)[0]
        clean_name = frame_name.split("_")[-1]

        gt_image = data["images"].to(device)
        camtoworld = data["transforms"].to(device)
        H, W = gt_image.shape[1], gt_image.shape[2]
        
        depth_path = os.path.join(meta_cfg.DATASET.DATA_PATH, "train", f"{clean_name}_depth.npy")
        gt_depth_pseudo = torch.from_numpy(np.load(depth_path)).to(device)

        rendered_rgb_base, rendered_depth, alphas, info = model(camtoworld, H, W, img_idx=img_idx)

        app_decoder.train()
        rendered_rgb, current_emb, gain, bias = app_decoder(rendered_rgb_base, img_idx)

        gt_hwc = gt_image.permute(1, 2, 0)
        l1_loss = torch.abs(rendered_rgb - gt_hwc).mean()
        ssim_val = ssim(rendered_rgb, gt_hwc)
        color_loss = (1.0 - cfg.LAMBDA_SSIM) * l1_loss + cfg.LAMBDA_SSIM * (1.0 - ssim_val)
        
        # depth loss (0.02)
        depth_loss = pearson_depth_loss_lita(rendered_depth, gt_depth_pseudo)
        
        # reg loss
        emb_reg_loss = torch.mean(current_emb ** 2)
        app_reg_loss = torch.mean((gain - 1.0)**2) + torch.mean(bias**2)

        near_mask = (rendered_depth < 0.1).float()
        near_field_penalty = (alphas * near_mask).mean()
        
        loss = color_loss + 0.02 * depth_loss + 0.01 * emb_reg_loss + 0.1 * app_reg_loss + 0.1 * near_field_penalty

        # backward
        strategy.step_pre_backward(model.splats, optimizers, strategy_state, step, info)
        loss.backward()
        strategy.step_post_backward(model.splats, optimizers, strategy_state, step, info, packed=False)

        # step
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
            
        app_optimizer.step()
        app_optimizer.zero_grad(set_to_none=True)
        
        for sch in schedulers.values():
            sch.step()

        # logging
        if step % cfg.LOG_INTERVAL_STEP == 0:
            with torch.no_grad():
                mse = ((rendered_rgb - gt_hwc) ** 2).mean()
                psnr = -10.0 * math.log10(mse.clamp_min(1e-10).item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", psnr=f"{psnr:.2f}", n_gs=model.num_gaussians)

        if train_aug_images is not None:
            train_aug_images.append(gt_image.clamp(0, 1))
            if len(train_aug_images) >= 4:
                grid = make_grid(train_aug_images[:4], nrow=2)
                save_image(grid, os.path.join(output_dir, "examples", "train_aug.jpg"))
                train_aug_images = None

        if step > 0 and step % cfg.VAL_INTERVAL_STEP == 0:
            validate(model, app_decoder, val_dataset, step, device, output_dir)
            torch.save({
                'splats': model.splats.state_dict(),
                'app_decoder': app_decoder.state_dict()
            }, os.path.join(output_dir, "latest.pt"))

    torch.save({
        'splats': model.splats.state_dict(),
        'app_decoder': app_decoder.state_dict()
    }, os.path.join(output_dir, "latest.pt"))
    print(f"Model saved to {output_dir}/latest.pt")

    test_dataset = Blender(meta_cfg.DATASET, split="test", load_images=False)
    evaluate(model, app_decoder, test_dataset, device, output_dir)

@torch.no_grad()
def validate(model, app_decoder, val_dataset, step, device, output_dir):
    model.eval()
    app_decoder.eval()
    H, W = val_dataset._data_info["img_h"], val_dataset._data_info["img_w"]
    num_val = len(val_dataset._records_keys)
    val_images = []
    for i in range(num_val):
        data = val_dataset[i]
        camtoworld = data["transforms"].to(device)
        rendered_rgb_base, _, _, _ = model(camtoworld, H, W)
        
        rendered_rgb = app_decoder(rendered_rgb_base, img_idx=None)[0]
        
        if i < 4:
            val_images.append(rendered_rgb.permute(2, 0, 1).clamp(0, 1))
    if val_images:
        grid = make_grid(val_images, nrow=2)
        save_image(grid, os.path.join(output_dir, "examples", f"val_step{step}.jpg"))
    model.train()
    app_decoder.train()

@torch.no_grad()
def evaluate(model, app_decoder, test_dataset, device, output_dir):
    model.eval()
    app_decoder.eval()
    H, W = test_dataset._data_info["img_h"], test_dataset._data_info["img_w"]
    num_test = len(test_dataset._records_keys)
    for i in range(num_test):
        data = test_dataset[i]
        camtoworld = data["transforms"].to(device)
        rendered_rgb_base, _, _, _ = model(camtoworld, H, W)
        
        rendered_rgb = app_decoder(rendered_rgb_base, img_idx=None)[0]
        
        frame_name = test_dataset._records_keys[i]
        save_image(
            rendered_rgb.permute(2, 0, 1).clamp(0, 1),
            os.path.join(output_dir, "test", f"{frame_name}.png"),
        )
    print(f"Test renders saved to {output_dir}/test/")
    model.train()
    app_decoder.train()


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=".*You are using the default legacy behaviour of the.*")
    warnings.filterwarnings("ignore", message=".*clean_up_tokenization_spaces.*")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", "-c", required=True, type=str)
    args = parser.parse_args()
    print("Command Line Args: {}".format(args))

    train(args.config_path)