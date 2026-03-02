import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionFusionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Individual model processors
        self.cnn_proj = nn.Linear(2, 64)
        self.vit_proj = nn.Linear(2, 64) 
        self.dwt_proj = nn.Linear(2, 64)
        self.siamese_proj = nn.Linear(128, 64)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )
    
    def forward(self, cnn_out, vit_out, dwt_out, siamese_emb):
        batch_size = cnn_out.shape[0]
        
        # ✅ ENSURE ALL TENSORS HAVE BATCH DIMENSION [batch, features]
        cnn_feat = F.relu(self.cnn_proj(cnn_out))           # [4, 2] → [4, 64]
        vit_feat = F.relu(self.vit_proj(vit_out))           # [4, 2] → [4, 64]
        dwt_feat = F.relu(self.dwt_proj(dwt_out))           # [4, 2] → [4, 64]
        
        # ✅ FIX: Ensure siamese_emb has batch dimension
        if siamese_emb.dim() == 1:  # [64] → [1, 64] → repeat to [4, 64]
            siamese_emb = siamese_emb.unsqueeze(0).repeat(batch_size, 1)
        siamese_feat = F.relu(self.siamese_proj(siamese_emb))  # [4, 128] → [4, 64]
        
        # ✅ NOW ALL ARE [4, 64] → Stack safely
        model_feats = torch.stack([cnn_feat, vit_feat, dwt_feat, siamese_feat], dim=1)  # [4, 4, 64]
        
        # Attention fusion
        fused, _ = self.attention(model_feats, model_feats, model_feats)
        fused = fused.mean(dim=1)  # [4, 64]
        
        # Final prediction
        return self.classifier(fused)  # [4, 2]
