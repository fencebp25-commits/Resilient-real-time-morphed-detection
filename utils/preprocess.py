import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pywt
import torch
import os

class ImagePreprocessor:
    def __init__(self, img_size=224):
        self.img_size = img_size
        self.transform = A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def preprocess_image(self, img_path):
        if not os.path.exists(img_path):
            print(f"❌ Image not found: {img_path}")
            return torch.zeros(3, 224, 224)
        
        image = cv2.imread(img_path)
        if image is None:
            print(f"❌ Cannot read image: {img_path}")
            return torch.zeros(3, 224, 224)
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.transform(image=image)['image']
    
    def extract_dwt_features(self, image):
        # FIXED: Check if image is None or empty
        if image is None or image.size == 0:
            return np.zeros(1024)
        
        try:
            coeffs = pywt.dwt2(image.astype(np.float32), 'haar')
            cA, (cH, cV, cD) = coeffs
            features = np.hstack([cA.flatten()[:512], cH.flatten()[:512]])
            return features[:1024]
        except:
            return np.zeros(1024)
