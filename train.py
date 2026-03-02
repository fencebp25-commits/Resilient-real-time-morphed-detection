import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

# Import ALL 5 models and datasets
from utils.data_loader import MorphingDataset
from utils.siamese_data import SiameseDataset
from models.cnn_model import MorphCNN
from models.vit_model import MorphViT
from models.dwt_model import DWTClassifier
from models.siamese_model import SiameseNetwork, TripletLoss
from models.fusion_model import AttentionFusionMLP

def train_complete_5_model():
    device = torch.device('cpu')
    print("🔬 COMPLETE 5-MODEL MORPH DETECTOR TRAINING")
    print("1️⃣ CNN (ResNet18)")
    print("2️⃣ ViT (Vision Transformer)")
    print("3️⃣ DWT (Discrete Wavelet Transform)") 
    print("4️⃣ Siamese Network + Triplet Loss")
    print("5️⃣ Attention Fusion + MLP")
    
    # Datasets
    class_dataset = MorphingDataset('data')
    siamese_dataset = SiameseDataset('data')
    
    if len(class_dataset) == 0:
        print("❌ NO IMAGES FOUND! Add to data/genuine/ and data/morphed/")
        return
    
    class_loader = DataLoader(class_dataset, batch_size=4, shuffle=True)
    siamese_loader = DataLoader(siamese_dataset, batch_size=4, shuffle=True)
    
    print(f"📊 Classification: {len(class_dataset)} images")
    print(f"📊 Siamese triplets: {len(siamese_dataset)}")
    
    # Initialize ALL 5 MODELS
    print("\n🤖 Initializing models...")
    cnn = MorphCNN().to(device)
    vit = MorphViT().to(device)
    dwt = DWTClassifier().to(device)
    siamese = SiameseNetwork().to(device)
    fusion = AttentionFusionMLP().to(device)
    
    # Separate optimizers
    class_optimizer = optim.Adam([
        {'params': cnn.parameters(), 'lr': 0.001},
        {'params': vit.parameters(), 'lr': 0.0001},
        {'params': dwt.parameters(), 'lr': 0.001},
        {'params': fusion.parameters(), 'lr': 0.001}
    ])
    
    siamese_optimizer = optim.Adam(siamese.parameters(), lr=0.0005)
    class_criterion = nn.CrossEntropyLoss()
    triplet_loss_fn = TripletLoss()
    
    best_accuracy = 0
    
    # TRAINING LOOP (20 epochs)
    for epoch in range(3):
        print(f"\n🔄 Epoch {epoch+1}/3")
        
        # PHASE 1: Classification Training (Models 1-5)
        cnn.train(); vit.train(); dwt.train(); fusion.train()
        total_loss = 0
        correct = 0
        total = 0
        
        class_pbar = tqdm(class_loader, desc="Classification")
        for images, dwt_feats, labels in class_pbar:
            images, dwt_feats, labels = images.to(device), dwt_feats.to(device), labels.to(device)
            
            # Forward through all 5 models
            cnn_out = cnn(images)
            vit_out = vit(images)
            dwt_out = dwt(dwt_feats)
            siamese_emb = siamese(images)  # Model 4: [batch, 128]
            
            # Fusion (Model 5)
            final_out = fusion(cnn_out, vit_out, dwt_out, siamese_emb)
            
            loss = class_criterion(final_out, labels)
            
            class_optimizer.zero_grad()
            loss.backward()
            class_optimizer.step()
            
            total_loss += loss.item()
            _, predicted = final_out.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            class_pbar.set_postfix({
                'Loss': f'{loss.item():.3f}',
                'Acc': f'{100.*correct/total:.1f}%'
            })
        
        epoch_acc = 100. * correct / total
        
        # PHASE 2: Siamese Triplet Training (Model 4 only)
        siamese.train()
        triplet_losses = []
        siamese_pbar = tqdm(siamese_loader, desc="Siamese", leave=False)
        for anchor, positive, negative in siamese_pbar:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            
            # Get individual embeddings
            anchor_emb = siamese(anchor)      # [batch, 128]
            positive_emb = siamese(positive)  # [batch, 128]
            negative_emb = siamese(negative)  # [batch, 128]
            
            loss = triplet_loss_fn(anchor_emb, positive_emb, negative_emb)
            
            siamese_optimizer.zero_grad()
            loss.backward()
            siamese_optimizer.step()
            
            triplet_losses.append(loss.item())
            siamese_pbar.set_postfix({'TripletLoss': f'{loss.item():.3f}'})
        
        avg_triplet_loss = sum(triplet_losses) / len(triplet_losses)
        
        print(f"📈 Epoch {epoch+1}: Class Acc={epoch_acc:.1f}%, Triplet Loss={avg_triplet_loss:.3f}")
        
        if epoch_acc > best_accuracy:
            best_accuracy = epoch_acc
            torch.save({
                'cnn': cnn.state_dict(),
                'vit': vit.state_dict(),
                'dwt': dwt.state_dict(),
                'siamese': siamese.state_dict(),
                'fusion': fusion.state_dict(),
                'accuracy': best_accuracy
            }, 'complete_5_model_morph_detector.pth')
    
    print(f"\n🎉 TRAINING COMPLETE!")
    print(f"🏆 Best Accuracy: {best_accuracy:.1f}%")
    print(f"💾 Saved: complete_5_model_morph_detector.pth")

if __name__ == "__main__":
    train_complete_5_model()
