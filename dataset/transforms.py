import torch
import torchvision.transforms.functional as F
import random
from PIL import Image
import numpy as np

class ResizeAndPad:
    def __init__(self, target_h, target_w=None):
        self.h = target_h
        self.target_w = target_w # If None, keep aspect ratio (dynamic width)

    def __call__(self, img):
        # img is PIL Image
        w, h = img.size
        
        # Aspect Ratio Resize
        new_w = int(self.h * (w / h))
        img = img.resize((new_w, self.h), resample=Image.BILINEAR)
        
        # Convert to Tensor (0-1)
        img_tensor = F.to_tensor(img) # (C, H, W)
        
        # Normalize (Mean/Std for Grayscale usually 0.5)
        # We'll just stick to 0-1 or sub 0.5
        img_tensor = img_tensor - 0.5
        
        return img_tensor