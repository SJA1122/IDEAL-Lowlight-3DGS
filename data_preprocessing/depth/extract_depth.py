import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from PIL import Image

from depth_anything_3.api import DepthAnything3

def extract_depths_best(image_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if torch.cuda.is_available():
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"{total_mem:.1f}GB")
    
    model_name = "depth-anything/DA3NESTED-GIANT-LARGE"
    
    model = DepthAnything3.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = sorted([f for f in os.listdir(image_dir) 
                         if f.lower().endswith(valid_exts)])
    
    if not image_files:
        print(f"Error!")
        return
    
    
    for img_name in tqdm(image_files, desc="extract depth"):
        img_path = os.path.join(image_dir, img_name)
        
        try:
            with Image.open(img_path) as raw_img:
                orig_width, orig_height = raw_img.size
            
            with torch.no_grad():
                prediction = model.inference([img_path])
                
                if hasattr(prediction, 'depth'):
                    depth = prediction.depth
                elif isinstance(prediction, dict):
                    depth = prediction.get('depth')
                else:
                    depth = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
                
                if not torch.is_tensor(depth):
                    depth = torch.from_numpy(np.array(depth)).to(device)
                
                if depth.dim() == 2:
                    depth = depth.unsqueeze(0).unsqueeze(0)
                elif depth.dim() == 3:
                    depth = depth.unsqueeze(0) 
                
                depth_rescaled = F.interpolate(
                    depth, 
                    size=(orig_height, orig_width), 
                    mode='bilinear', 
                    align_corners=False
                )
                
                depth_np = depth_rescaled.squeeze().cpu().numpy()
            
            base_name = os.path.splitext(img_name)[0]
            save_path = os.path.join(image_dir, f"{base_name}_depth.npy")
            np.save(save_path, depth_np.astype(np.float32))
            
        except Exception as e:
            continue

if __name__ == '__main__':
    DATASET_DIR = ""
    extract_depths_best(DATASET_DIR)