import torch
from torch.utils.data import Dataset
import cv2
import os
import random
from utils.preprocess import ImagePreprocessor

class SiameseDataset(Dataset):
    def __init__(self, data_dir='data'):
        self.preprocessor = ImagePreprocessor()
        self.genuine_paths = []
        self.morphed_paths = []
        
        genuine_dir = os.path.join(data_dir, 'genuine')
        morphed_dir = os.path.join(data_dir, 'morphed')
        
        if os.path.exists(genuine_dir):
            self.genuine_paths = [os.path.join(genuine_dir, f) for f in os.listdir(genuine_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        if os.path.exists(morphed_dir):
            self.morphed_paths = [os.path.join(morphed_dir, f) for f in os.listdir(morphed_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    
    def __len__(self):
        return min(len(self.genuine_paths), len(self.morphed_paths)) * 100  # More triplets
    
    def __getitem__(self, idx):
        # Anchor: genuine, Positive: genuine, Negative: morphed
        anchor_path = random.choice(self.genuine_paths)
        positive_path = random.choice(self.genuine_paths)
        negative_path = random.choice(self.morphed_paths)
        
        anchor_img = self.preprocessor.preprocess_image(anchor_path)
        positive_img = self.preprocessor.preprocess_image(positive_path)
        negative_img = self.preprocessor.preprocess_image(negative_path)
        
        return anchor_img, positive_img, negative_img
