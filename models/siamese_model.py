import torch
import torch.nn as nn
import torch.nn.functional as F

class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128)  # 128-dim embedding
        )
    
    def forward_once(self, x):
        return self.encoder(x)
    
    def forward(self, img1, img2=None):
        emb1 = self.forward_once(img1)
        if img2 is not None:
            emb2 = self.forward_once(img2)
            return emb1, emb2  # Return tuple for pairs
        return emb1  # Return single embedding [batch, 128]

class TripletLoss(nn.Module):
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin
    
    def forward(self, anchor, positive, negative):
        # ✅ FIX: Extract embeddings from tuples if needed
        if isinstance(anchor, tuple):
            anchor = anchor[0]
        if isinstance(positive, tuple):
            positive = positive[0] 
        if isinstance(negative, tuple):
            negative = negative[0]
        
        # Calculate distances
        pos_dist = F.pairwise_distance(anchor, positive)
        neg_dist = F.pairwise_distance(anchor, negative)
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()
