import os
import torch
from torch.utils.data import Dataset
import cv2
from utils.preprocess import ImagePreprocessor

class MorphingDataset(Dataset):
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.preprocessor = ImagePreprocessor()
        self.image_paths = []
        self.labels = []
        
        # Load genuine images (label 0)
        genuine_dir = os.path.join(data_dir, 'genuine')
        if os.path.exists(genuine_dir):
            for img_file in os.listdir(genuine_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(genuine_dir, img_file))
                    self.labels.append(0)
        
        # Load morphed images (label 1)
        morphed_dir = os.path.join(data_dir, 'morphed')
        if os.path.exists(morphed_dir):
            for img_file in os.listdir(morphed_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(morphed_dir, img_file))
                    self.labels.append(1)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = self.preprocessor.preprocess_image(img_path)
        gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        dwt_features = self.preprocessor.extract_dwt_features(gray_img)
        
        return image, torch.FloatTensor(dwt_features), torch.tensor(self.labels[idx])
