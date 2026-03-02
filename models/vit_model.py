from transformers import ViTForImageClassification
import torch.nn as nn

class MorphViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            num_labels=2,
            ignore_mismatched_sizes=True
        )
    
    def forward(self, x):
        return self.model(pixel_values=x).logits
