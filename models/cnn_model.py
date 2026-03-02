import torch.nn as nn
import torchvision.models as models

class MorphCNN(nn.Module):
    def __init__(self):
        super().__init__()
        model = models.resnet18(pretrained=True)
        model.fc = nn.Linear(512, 2)
        self.model = model
    
    def forward(self, x):
        return self.model(x)
