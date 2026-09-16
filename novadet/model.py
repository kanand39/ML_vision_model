"""
NovaDet - Full Model Assembly.

Combines backbone, FPN, attention, and detection head into a single module.
Supports training and inference modes, model save/load, and .pt export.
"""

import torch
import torch.nn as nn
from pathlib import Path

from .backbone import ResNetBackbone
from .fpn import FPN
from .attention import MultiScaleAttention
from .head import FCOSHead
from .postprocess import postprocess_detections


# FPN strides for each level P3-P7
FPN_STRIDES = [8, 16, 32, 64, 128]


class NovaDet(nn.Module):
    """
    NovaDet: Anchor-free object detection model.
    
    Architecture:
        ResNet-50 Backbone → FPN (P3-P7) → CBAM Attention → FCOS Detection Head
    
    Args:
        num_classes: Number of object classes (default: 20 for VOC)
        pretrained_backbone: Use ImageNet pretrained backbone (default: True)
        fpn_channels: FPN output channels (default: 256)
        freeze_backbone_stages: Stages to freeze in backbone (default: 1)
    """
    
    def __init__(
        self,
        num_classes: int = 20,
        pretrained_backbone: bool = True,
        fpn_channels: int = 256,
        freeze_backbone_stages: int = 1,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.strides = FPN_STRIDES
        
        # Backbone: ResNet-50
        self.backbone = ResNetBackbone(
            pretrained=pretrained_backbone,
            freeze_bn=True,
            freeze_stages=freeze_backbone_stages,
        )
        
        # FPN: C3-C5 → P3-P7
        backbone_channels = self.backbone.get_out_channels()
        self.fpn = FPN(
            in_channels_list=backbone_channels,
            out_channels=fpn_channels,
            extra_levels=2,
        )
        
        num_levels = self.fpn.get_num_levels()
        
        # Attention: CBAM at each FPN level
        self.attention = MultiScaleAttention(
            channels=fpn_channels,
            num_levels=num_levels,
        )
        
        # Detection Head: FCOS-style
        self.head = FCOSHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
            num_convs=4,
            num_levels=num_levels,
        )
    
    def forward(self, images: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            images: (B, 3, H, W) input images (normalized)
        
        Returns:
            Dict with per-level predictions:
                'cls_logits': [(B, num_classes, Hi, Wi), ...]
                'bbox_pred':  [(B, 4, Hi, Wi), ...]
                'centerness': [(B, 1, Hi, Wi), ...]
        """
        # Extract backbone features
        features = self.backbone(images)
        
        # Build feature pyramid
        fpn_features = self.fpn(features)
        
        # Apply attention
        enhanced_features = self.attention(fpn_features)
        
        # Detection head predictions
        predictions = self.head(enhanced_features)
        
        return predictions
    
    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        image_sizes: list[tuple[int, int]] = None,
        score_threshold: float = 0.3,
        nms_threshold: float = 0.5,
        max_detections: int = 100,
    ) -> list[dict[str, torch.Tensor]]:
        """
        Run inference and return post-processed detections.
        
        Args:
            images: (B, 3, H, W) normalized input images
            image_sizes: Original (H, W) per image for box clamping
            score_threshold: Minimum detection confidence
            nms_threshold: NMS IoU threshold
            max_detections: Maximum detections per image
        
        Returns:
            List of dicts per image with 'boxes', 'scores', 'labels'
        """
        self.eval()
        
        if image_sizes is None:
            image_sizes = [(images.shape[2], images.shape[3])] * images.shape[0]
        
        predictions = self.forward(images)
        
        results = postprocess_detections(
            cls_logits_list=predictions['cls_logits'],
            bbox_pred_list=predictions['bbox_pred'],
            centerness_list=predictions['centerness'],
            image_sizes=image_sizes,
            strides=self.strides,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            max_detections=max_detections,
        )
        
        return results
    
    def count_parameters(self) -> dict[str, int]:
        """Count parameters in each component."""
        counts = {
            'backbone': sum(p.numel() for p in self.backbone.parameters()),
            'fpn': sum(p.numel() for p in self.fpn.parameters()),
            'attention': sum(p.numel() for p in self.attention.parameters()),
            'head': sum(p.numel() for p in self.head.parameters()),
        }
        counts['total'] = sum(counts.values())
        counts['trainable'] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return counts
    
    def save_checkpoint(self, path: str, optimizer=None, epoch: int = 0, metrics: dict = None):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'num_classes': self.num_classes,
            'epoch': epoch,
            'metrics': metrics or {},
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
    
    @classmethod
    def load_checkpoint(cls, path: str, device: str = 'cpu', num_classes: int = 20):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        
        nc = checkpoint.get('num_classes', num_classes)
        model = cls(num_classes=nc, pretrained_backbone=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
        return model, checkpoint
    
    def export_torchscript(self, path: str, image_size: int = 512):
        """Export model as TorchScript for deployment."""
        self.eval()
        device = next(self.parameters()).device
        dummy = torch.randn(1, 3, image_size, image_size, device=device)
        
        # Trace the forward pass only (not predict, since it has dynamic control flow)
        traced = torch.jit.trace(self, dummy)
        traced.save(path)
        print(f"Exported TorchScript model to {path}")
        return path
