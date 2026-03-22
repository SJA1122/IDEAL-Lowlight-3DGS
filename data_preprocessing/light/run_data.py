import os
import torch
import torchvision
import numpy as np
from PIL import Image
import glob
import model

def process_my_images(input_dir, output_dir, weight_path):
    os.makedirs(output_dir, exist_ok=True)
    print("Load Zero-DCE++ ...")
    DCE_net = model.enhance_net_nopool(1).cuda()
    DCE_net.load_state_dict(torch.load(weight_path))
    DCE_net.eval()
    image_list = glob.glob(os.path.join(input_dir, "*.*"))
    
    with torch.no_grad():
        for img_path in image_list:
            img_name = os.path.basename(img_path)
            
            img = Image.open(img_path).convert('RGB')
            img_array = (np.asarray(img) / 255.0)
            img_tensor = torch.from_numpy(img_array).float()
            
            img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).cuda()
            
            enhanced_image, params_maps = DCE_net(img_tensor)
            
            save_path = os.path.join(output_dir, img_name)
            torchvision.utils.save_image(enhanced_image, save_path)

if __name__ == '__main__': 
    INPUT_FOLDER = ""
    OUTPUT_FOLDER = ""       
    WEIGHT_FILE = "data_preprocessing/finetuned_weight.pth"
    
    process_my_images(INPUT_FOLDER, OUTPUT_FOLDER, WEIGHT_FILE)