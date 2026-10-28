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
        'C2': 256,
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
        
        return {'C2': c2, 'C3': c3, 'C4': c4, 'C5': c5}
    
    def get_out_channels(self) -> list[int]:
        """Return output channels for C3, C4, C5."""
        return [self.OUT_CHANNELS['C3'], self.OUT_CHANNELS['C4'], self.OUT_CHANNELS['C5']]

    def fuse(self):
        """
        Fuse Conv2d and BatchNorm2d layers in ResNet-50 for high-throughput inference.
        Eliminates 53 BatchNorm layers, reducing kernel launches and memory bandwidth.
        """
        from torchvision.models.resnet import Bottleneck
        from torch.nn.utils.fusion import fuse_conv_bn_eval

        self.eval()
        # Stem: conv1 + bn1
        if isinstance(self.stem[0], nn.Conv2d) and isinstance(self.stem[1], (nn.BatchNorm2d, nn.SyncBatchNorm)):
            self.stem[0] = fuse_conv_bn_eval(self.stem[0], self.stem[1])
            self.stem[1] = nn.Identity()

        # ResNet stages 1-4
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer:
                if isinstance(block, Bottleneck):
                    if isinstance(block.bn1, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                        block.conv1 = fuse_conv_bn_eval(block.conv1, block.bn1)
                        block.bn1 = nn.Identity()
                    if isinstance(block.bn2, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                        block.conv2 = fuse_conv_bn_eval(block.conv2, block.bn2)
                        block.bn2 = nn.Identity()
                    if isinstance(block.bn3, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                        block.conv3 = fuse_conv_bn_eval(block.conv3, block.bn3)
                        block.bn3 = nn.Identity()
                    if block.downsample is not None:
                        if isinstance(block.downsample[1], (nn.BatchNorm2d, nn.SyncBatchNorm)):
                            block.downsample[0] = fuse_conv_bn_eval(block.downsample[0], block.downsample[1])
                            block.downsample[1] = nn.Identity()
        return self


class ConvNeXtBackbone(nn.Module):
    """
    ConvNeXt-Tiny modern ConvNet backbone for multi-scale feature extraction.
    
    Features 7x7 depthwise convolutions, inverted bottlenecks, LayerNorm, and GELU.
    Returns features at three scales:
        - C3: stride 8,  channels 192
        - C4: stride 16, channels 384
        - C5: stride 32, channels 768
    
    Args:
        pretrained: Use ImageNet-1K pretrained weights (default: True)
        freeze_stages: Number of early stages to freeze (0-2, default: 1)
    """
    OUT_CHANNELS = {
        'C2': 96,
        'C3': 192,
        'C4': 384,
        'C5': 768,
    }

    def __init__(self, pretrained: bool = True, freeze_stages: int = 1):
        super().__init__()
        from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = convnext_tiny(weights=weights)

        # Stage 0 (stem conv) and 1 (res block 0) -> C2 (stride 4, 96 ch)
        self.stage0_1 = nn.Sequential(model.features[0], model.features[1])
        # Stage 2 (downsample) and 3 (res block 1) -> C3 (stride 8, 192 ch)
        self.stage2_3 = nn.Sequential(model.features[2], model.features[3])
        # Stage 4 (downsample) and 5 (res block 2) -> C4 (stride 16, 384 ch)
        self.stage4_5 = nn.Sequential(model.features[4], model.features[5])
        # Stage 6 (downsample) and 7 (res block 3) -> C5 (stride 32, 768 ch)
        self.stage6_7 = nn.Sequential(model.features[6], model.features[7])

        self.freeze_stages = freeze_stages
        if freeze_stages >= 1:
            for p in self.stage0_1.parameters():
                p.requires_grad = False
        if freeze_stages >= 2:
            for p in self.stage2_3.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c2 = self.stage0_1(x)
        c3 = self.stage2_3(c2)
        c4 = self.stage4_5(c3)
        c5 = self.stage6_7(c4)
        return {'C2': c2, 'C3': c3, 'C4': c4, 'C5': c5}

    def get_out_channels(self) -> list[int]:
        return [self.OUT_CHANNELS['C3'], self.OUT_CHANNELS['C4'], self.OUT_CHANNELS['C5']]


def build_backbone(backbone_type: str = 'resnet50', pretrained: bool = True, freeze_stages: int = 1) -> nn.Module:
    """Factory function to build detection backbones."""
    backbone_type = backbone_type.lower()
    if backbone_type == 'resnet50':
        return ResNetBackbone(pretrained=pretrained, freeze_bn=True, freeze_stages=freeze_stages)
    elif backbone_type in ('convnext_tiny', 'convnext'):
        return ConvNeXtBackbone(pretrained=pretrained, freeze_stages=freeze_stages)
    else:
        raise ValueError(f"Unknown backbone_type '{backbone_type}'. Supported: 'resnet50', 'convnext_tiny'")

