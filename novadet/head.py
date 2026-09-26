"""
NovaDet Detection Head - FCOS-style anchor-free detection head.

Produces per-pixel predictions at each FPN level:
- Classification scores for each class
- Bounding box regression (l, t, r, b distances from pixel to box edges)
- Centerness scores (suppresses low-quality detections at edges)
"""

import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d
import math


class DeformableConvBlock(nn.Module):
    """
    Modulated Deformable Convolution (DCNv2) block.
    
    Dynamically predicts offsets and modulation masks to adapt
    the receptive field to irregular and varied-scale object shapes.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # 3x3 kernel: 18 offset channels (2*3*3) + 9 mask channels (1*3*3) = 27
        self.offset_conv = nn.Conv2d(in_channels, 27, kernel_size=3, padding=1)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        self.dcn = DeformConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(32, out_channels)
        self.act = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.offset_conv(x)
        offset = out[:, :18, :, :]
        mask = torch.sigmoid(out[:, 18:, :, :])
        return self.act(self.norm(self.dcn(x, offset, mask)))


class FCOSHead(nn.Module):
    """
    Anchor-free detection head inspired by FCOS.
    
    Architecture per FPN level:
        Shared conv tower (4 × 3×3 conv + GroupNorm + ReLU)
        ├── Classification branch → (B, num_classes, H, W)
        ├── Regression branch    → (B, 4, H, W)  [l, t, r, b]
        └── Centerness branch    → (B, 1, H, W)
    
    Args:
        in_channels: Number of input channels from FPN (default: 256)
        num_classes: Number of object classes (default: 20 for VOC)
        num_convs: Number of convolutions in shared tower (default: 4)
        num_levels: Number of FPN levels (default: 5)
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 20,
        num_convs: int = 4,
        num_levels: int = 5,
        strides: tuple = (8, 16, 32, 64, 128),
        use_deformable: bool = False,
        use_task_aligned: bool = False,
        use_geom_centerness: bool = False,
        use_residual_tower: bool = False,
    ):
        super().__init__()
        self.strides = strides
        self.use_deformable = use_deformable
        self.use_task_aligned = use_task_aligned
        self.use_geom_centerness = use_geom_centerness
        self.use_residual_tower = use_residual_tower
        
        self.num_classes = num_classes
        self.num_levels = num_levels
        
        # Classification conv tower
        cls_tower = []
        for i in range(num_convs):
            if use_deformable and i == num_convs - 1:
                cls_tower.append(DeformableConvBlock(in_channels, in_channels))
            else:
                cls_tower.append(
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
                )
                cls_tower.append(nn.GroupNorm(32, in_channels))
                cls_tower.append(nn.ReLU(inplace=True))
        self.cls_tower = nn.Sequential(*cls_tower)
        
        # Regression conv tower (separate from cls for better gradient flow)
        reg_tower = []
        for i in range(num_convs):
            if use_deformable and i == num_convs - 1:
                reg_tower.append(DeformableConvBlock(in_channels, in_channels))
            else:
                reg_tower.append(
                    nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
                )
                reg_tower.append(nn.GroupNorm(32, in_channels))
                reg_tower.append(nn.ReLU(inplace=True))
        self.reg_tower = nn.Sequential(*reg_tower)
        
        # Cross-task interaction gates (TOOD / TAL style)
        if use_task_aligned:
            self.gate_cls = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=1),
                nn.Sigmoid(),
            )
            self.gate_reg = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=1),
                nn.Sigmoid(),
            )
            # Zero-initialized residual scales for seamless checkpoint transfer
            self.alpha_cls = nn.Parameter(torch.zeros(1))
            self.alpha_reg = nn.Parameter(torch.zeros(1))
        
        # Prediction heads
        self.cls_logits = nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=1)
        self.bbox_pred = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)
        self.centerness = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)
        
        # Dual-Tower geometric centerness fusion scale
        if use_geom_centerness:
            self.alpha_ctr = nn.Parameter(torch.zeros(1))
            
        # Residual tower highway connections
        if use_residual_tower:
            self.res_scale_cls = nn.Parameter(torch.zeros(1))
            self.res_scale_reg = nn.Parameter(torch.zeros(1))
        
        # Learnable scale for bbox regression at each FPN level
        self.scales = nn.ModuleList([
            ScaleLayer(init_value=1.0) for _ in range(num_levels)
        ])
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with proper priors."""
        for modules in [self.cls_tower, self.reg_tower]:
            for module in modules.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.normal_(module.weight, std=0.01)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
        
        # Classification bias initialization (focal loss prior)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_value)
        nn.init.normal_(self.cls_logits.weight, std=0.01)
        
        # Regression and centerness
        nn.init.normal_(self.bbox_pred.weight, std=0.01)
        nn.init.zeros_(self.bbox_pred.bias)
        nn.init.normal_(self.centerness.weight, std=0.01)
        nn.init.zeros_(self.centerness.bias)
    
    def forward(self, features: list[torch.Tensor]) -> dict[str, list[torch.Tensor]]:
        """
        Forward pass producing predictions at each FPN level.
        
        Args:
            features: List of (B, C, Hi, Wi) tensors from FPN [P3, P4, P5, P6, P7]
            
        Returns:
            Dict with keys:
                'cls_logits': List of (B, num_classes, Hi, Wi) per level
                'bbox_pred':  List of (B, 4, Hi, Wi) per level
                'centerness': List of (B, 1, Hi, Wi) per level
        """
        cls_logits = []
        bbox_preds = []
        centerness_preds = []
        
        for level_idx, feature in enumerate(features):
            # Shared towers
            cls_feat = self.cls_tower(feature)
            reg_feat = self.reg_tower(feature)
            
            # Residual tower highway connection
            if self.use_residual_tower:
                cls_feat = cls_feat + self.res_scale_cls * feature
                reg_feat = reg_feat + self.res_scale_reg * feature
            
            # Cross-task feature interaction
            if self.use_task_aligned:
                cls_gate = self.gate_cls(reg_feat)
                reg_gate = self.gate_reg(cls_feat)
                cls_feat = cls_feat + self.alpha_cls * (cls_feat * cls_gate)
                reg_feat = reg_feat + self.alpha_reg * (reg_feat * reg_gate)
            
            # Predictions
            cls_logits.append(self.cls_logits(cls_feat))
            
            # Box regression with per-level scaling and stride normalization
            bbox_reg = self.scales[level_idx](self.bbox_pred(reg_feat))
            stride = self.strides[level_idx] if level_idx < len(self.strides) else 8
            bbox_preds.append(torch.exp(bbox_reg.clamp(-5.0, 5.0)) * stride)
            
            if self.use_geom_centerness:
                ctr_feat = cls_feat + self.alpha_ctr * reg_feat
                centerness_preds.append(self.centerness(ctr_feat))
            else:
                centerness_preds.append(self.centerness(cls_feat))
        
        return {
            'cls_logits': cls_logits,
            'bbox_pred': bbox_preds,
            'centerness': centerness_preds,
        }


class ScaleLayer(nn.Module):
    """
    Learnable scalar multiplier for per-level bbox regression scaling.
    
    Args:
        init_value: Initial scale value (default: 1.0)
    """
    
    def __init__(self, init_value: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale
