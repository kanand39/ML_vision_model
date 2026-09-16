"""
NovaDet Backbone - Pretrained ResNet-50 feature extractor.

Extracts multi-scale features (C3, C4, C5) from layers 2, 3, 4 of ResNet-50.
Supports freezing early layers for transfer learning stability.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class ResNetBackbone(nn.Module):
    """
    ResNet-50 backbone for multi-scale feature extraction.
    
    Returns features at three scales:
        - C3: stride 8,  channels 512
        - C4: stride 16, channels 1024
        - C5: stride 32, channels 2048
    
    Args:
        pretrained: Use ImageNet pretrained weights (default: True)
        freeze_bn: Freeze batch normalization layers (default: True)
        freeze_stages: Number of early stages to freeze (0-2, default: 1)
    """
    
    # Output channels at each feature level
    OUT_CHANNELS = {
        'C3': 512,
        'C4': 1024,
        'C5': 2048,
    }
    
    def __init__(self, pretrained: bool = True, freeze_bn: bool = True, freeze_stages: int = 1):
        super().__init__()
        
        # Load ResNet-50
        if pretrained:
            weights = ResNet50_Weights.IMAGENET1K_V2
            resnet = resnet50(weights=weights)
        else:
            resnet = resnet50(weights=None)
        
        # Extract layers for multi-scale features
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        self.layer1 = resnet.layer1  # C2: stride 4, 256 channels
        self.layer2 = resnet.layer2  # C3: stride 8, 512 channels
        self.layer3 = resnet.layer3  # C4: stride 16, 1024 channels
        self.layer4 = resnet.layer4  # C5: stride 32, 2048 channels
        
        self.freeze_bn = freeze_bn
        self.freeze_stages = freeze_stages
        
        # Apply freezing
        self._freeze_layers()
    
    def _freeze_layers(self):
        """Freeze early layers and optionally batch norm."""
        # Always freeze stem
        if self.freeze_stages >= 0:
            for param in self.stem.parameters():
                param.requires_grad = False
        
        # Freeze additional stages
        freeze_map = {1: [self.layer1], 2: [self.layer1, self.layer2]}
        for stage_idx in range(1, self.freeze_stages + 1):
            if stage_idx in freeze_map:
                for layer in freeze_map[stage_idx]:
                    for param in layer.parameters():
                        param.requires_grad = False
        
        # Freeze batch norm
        if self.freeze_bn:
            self._freeze_batch_norm()
    
    def _freeze_batch_norm(self):
        """Set all BatchNorm layers to eval mode."""
        for module in self.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
    
    def train(self, mode: bool = True):
        """Override train to keep frozen BN in eval."""
        super().train(mode)
        if self.freeze_bn:
            self._freeze_batch_norm()
        return self
    
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Forward pass extracting multi-scale features.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Dictionary with keys 'C3', 'C4', 'C5' mapping to feature tensors
        """
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        
        return {'C3': c3, 'C4': c4, 'C5': c5}
    
    def get_out_channels(self) -> list[int]:
        """Return output channels for C3, C4, C5."""
        return [self.OUT_CHANNELS['C3'], self.OUT_CHANNELS['C4'], self.OUT_CHANNELS['C5']]
