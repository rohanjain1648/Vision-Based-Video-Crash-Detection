import torch
import torch.nn as nn
from torchvision import models

class CrashDetectionModel(nn.Module):
    def __init__(self, num_classes=2, feature_extract=True):
        """
        Args:
            num_classes (int): Number of output classes (default 2 for crash/no_crash).
            feature_extract (bool): If True, freeze the pre-trained weights.
        """
        super(CrashDetectionModel, self).__init__()
        # Load pre-trained DenseNet121
        self.model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        
        if feature_extract:
            for param in self.model.parameters():
                param.requires_grad = False
        
        # Replace the classifier
        # DenseNet121 classifier is a Linear layer: (classifier): Linear(in_features=1024, out_features=1000, bias=True)
        num_ftrs = self.model.classifier.in_features
        self.model.classifier = nn.Linear(num_ftrs, num_classes)
        
    def forward(self, x):
        return self.model(x)
