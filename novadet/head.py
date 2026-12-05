"""
NovaDet Detection Head - FCOS-style anchor-free detection head.

Produces per-pixel predictions at each FPN level:
- Classification scores for each class
- Bounding box regression (l, t, r, b distances from pixel to box edges)
- Centerness scores (suppresses low-quality detections at edges)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d
import math


class IntegralDFL(nn.Module):
    """
    Integral projection module for Distribution Focal Loss (DFL).
    Converts (B, 4 * reg_max, H, W) logits to (B, 4, H, W) continuous distances.
    """
    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = reg_max
        self.register_buffer(
            'project',
            torch.arange(reg_max, dtype=torch.float32).view(1, 1, reg_max, 1, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x = x.view(b, 4, self.reg_max, h, w)
        prob = F.softmax(x, dim=2)
        dist = (prob * self.project).sum(dim=2)
        return dist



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


class ReceptiveFieldBlock(nn.Module):
    """
    Receptive Field Block (RFB) inspired by human visual cortex.
    
    Combines multi-branch convolutions with dilated rates (d=1, d=2, d=3)
    to simultaneously capture fine detail, intermediate context, and global context.
    Zero-initialized residual connection ensures seamless checkpoint transfer.
    """
    def __init__(self, in_channels: int = 256, out_channels: int = 256):
        super().__init__()
        inter_channels = in_channels // 4
        self.b0 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, inter_channels),
            nn.ReLU(inplace=True),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, inter_channels, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.GroupNorm(8, inter_channels),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, inter_channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, inter_channels),
            nn.ReLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, inter_channels, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.GroupNorm(8, inter_channels),
            nn.ReLU(inplace=True),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(inter_channels * 4, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(min(32, out_channels), out_channels),
            nn.ReLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out0 = self.b0(x)
        out1 = self.b1(x)
        out2 = self.b2(x)
        out3 = self.b3(x)
        fused = torch.cat([out0, out1, out2, out3], dim=1)
        out = self.out_conv(fused)
        return x + self.gamma * out


class CenternessGeometricAdapter(nn.Module):
    """
    Cross-Task Geometric Centerness Adapter.
    
    Bridges localization-aware boundary representations from the regression tower
    into the centerness prediction branch via a 1x1 convolution projection:
    ctr_feat = cls_feat + reg_proj(reg_feat)
    
    Zero-initialized projection ensures bit-exact identity to checkpoint at step 0
    while enabling unhindered gradient backprop from the centerness BCE loss.
    """
    def __init__(self, in_channels: int = 256):
        super().__init__()
        self.reg_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.reg_proj.weight)
        nn.init.zeros_(self.reg_proj.bias)
        
    def forward(self, cls_feat: torch.Tensor, reg_feat: torch.Tensor) -> torch.Tensor:
        return cls_feat + self.reg_proj(reg_feat)


class DenseInterTowerHighway(nn.Module):
    """
    Dense Inter-Tower Residual Highway.
    Connects early (receptive field 3x3) and intermediate (receptive field 5x5) stage
    representations to the final tower output (receptive field 9x9) with 1x1 conv projections:
    out = end_feat + proj(mid_feat) [+ proj_early(early_feat)]
    
    Zero-initialized to preserve exact checkpoint representations at step 0 while
    routing multi-scale spatial features and unhindered gradient flow directly to early layers.
    """
    def __init__(self, in_channels: int = 256, use_hierarchical: bool = False):
        super().__init__()
        self.use_hierarchical = use_hierarchical
        self.proj = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        if use_hierarchical:
            self.proj_early = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=True)
            nn.init.zeros_(self.proj_early.weight)
            nn.init.zeros_(self.proj_early.bias)
        
    def forward(self, mid_feat: torch.Tensor, end_feat: torch.Tensor, early_feat: torch.Tensor = None) -> torch.Tensor:
        out = end_feat + self.proj(mid_feat)
        if self.use_hierarchical and early_feat is not None:
            out = out + self.proj_early(early_feat)
        return out


class CenternessLogitModulator(nn.Module):
    """
    Quality-Aware Logit Modulation (QALM).
    Calibrates classification logits using spatial centerness confidence.
    Zero-initialized scalar gate ensures bit-exact reproduction of checkpoint logits at step 0.
    """
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, cls_logits: torch.Tensor, ctr_out: torch.Tensor) -> torch.Tensor:
        ctr_conf = torch.sigmoid(ctr_out)
        return cls_logits + self.gamma * torch.log(ctr_conf.clamp(min=1e-4))


class CrossTaskHighway(nn.Module):
    """
    Bi-directional Cross-Task Interaction Highway (inspired by TOOD / Task-Aligned Head).
    
    Bridges semantic categorization cues into the regression tower,
    and fine-grained spatial boundary cues into the classification tower:
        cls_feat = cls_feat + reg_to_cls(reg_feat)
        reg_feat = reg_feat + cls_to_reg(cls_feat)
        
    Zero-initialized 1x1 convolution projections guarantee:
    1. Bit-exact reproduction of checkpoint state at step 0.
    2. Dense, unhindered gradient flow across tasks from step 1 onward.
    """
    def __init__(self, in_channels: int = 256):
        super().__init__()
        self.reg_to_cls = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=True)
        self.cls_to_reg = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.reg_to_cls.weight)
        nn.init.zeros_(self.reg_to_cls.bias)
        nn.init.zeros_(self.cls_to_reg.weight)
        nn.init.zeros_(self.cls_to_reg.bias)
        
    def forward(self, cls_feat: torch.Tensor, reg_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return cls_feat + self.reg_to_cls(reg_feat), reg_feat + self.cls_to_reg(cls_feat)


class AnisotropicHeadRefinement(nn.Module):
    """
    Anisotropic Multi-Kernel Head Refinement Block.
    
    Decomposes 2D spatial context into complementary 1D horizontal (1x5) and 
    vertical (5x1) depthwise strip convolutions with GroupNorm and ReLU.
    This enables the classification head to explicitly capture extreme aspect-ratio
    geometries (e.g. bottles, buses, trains, boats) without quadratic parameter overhead.
    
    Step-0 Invariant:
    The 1x1 projection is zero-initialized (weight=0, bias=0), ensuring exact identity
    transfer at initialization (feat_out = feat_in + 0 = feat_in).
    """
    def __init__(self, channels: int = 256, kernel_size: int = 5):
        super().__init__()
        padding = kernel_size // 2
        self.h_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, kernel_size), padding=(0, padding), groups=channels, bias=False),
            nn.GroupNorm(32, channels),
            nn.ReLU(inplace=True),
        )
        self.v_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(kernel_size, 1), padding=(padding, 0), groups=channels, bias=False),
            nn.GroupNorm(32, channels),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(self.h_conv(x) + self.v_conv(x))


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
        use_rfb: bool = False,
        use_level_scales: bool = False,
        use_dense_head: bool = False,
        use_ctr_modulation: bool = False,
        use_cross_task_highway: bool = False,
        scale_gated_highway: bool = False,
        use_aniso_refine: bool = False,
        use_hierarchical_dense: bool = False,
        scale_gated_hierarchical: bool = False,
        use_aniso_scale: bool = False,
        use_dfl: bool = False,
        reg_max: int = 16,
    ):
        super().__init__()
        self.strides = strides
        self.use_deformable = use_deformable
        self.use_task_aligned = use_task_aligned
        self.use_geom_centerness = use_geom_centerness
        self.use_residual_tower = use_residual_tower
        self.use_rfb = use_rfb
        self.use_level_scales = use_level_scales
        self.use_dense_head = use_dense_head
        self.use_ctr_modulation = use_ctr_modulation
        self.use_cross_task_highway = use_cross_task_highway
        self.scale_gated_highway = scale_gated_highway
        self.use_aniso_refine = use_aniso_refine
        self.use_hierarchical_dense = use_hierarchical_dense
        self.scale_gated_hierarchical = scale_gated_hierarchical
        self.use_aniso_scale = use_aniso_scale
        self.use_dfl = use_dfl
        self.reg_max = reg_max
        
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
        if use_dfl:
            self.bbox_pred = nn.Conv2d(in_channels, 4 * reg_max, kernel_size=3, padding=1)
            self.dfl_integral = IntegralDFL(reg_max=reg_max)
        else:
            self.bbox_pred = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)
        self.centerness = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)
        
        # Dual-Tower geometric centerness fusion adapter
        if use_geom_centerness:
            self.ctr_adapter = CenternessGeometricAdapter(in_channels)
            
        # Residual tower highway connections
        if use_residual_tower:
            self.res_scale_cls = nn.Parameter(torch.zeros(1))
            self.res_scale_reg = nn.Parameter(torch.zeros(1))
            
        # Dense Inter-Tower Residual Highways
        if use_dense_head:
            self.dense_cls_highway = DenseInterTowerHighway(in_channels, use_hierarchical=use_hierarchical_dense)
            self.dense_reg_highway = DenseInterTowerHighway(in_channels, use_hierarchical=use_hierarchical_dense)
            
        # Cross-Task Interaction Highway
        if use_cross_task_highway:
            self.cross_task_highway = CrossTaskHighway(in_channels)
            
        # Centerness Logit Modulation
        if use_ctr_modulation:
            self.ctr_modulator = CenternessLogitModulator()
            
        # Anisotropic Head Refinement
        if use_aniso_refine:
            self.aniso_refine = AnisotropicHeadRefinement(in_channels)
            
        # Receptive Field Block multi-dilation modules
        if use_rfb:
            self.cls_rfb = ReceptiveFieldBlock(in_channels, in_channels)
            self.reg_rfb = ReceptiveFieldBlock(in_channels, in_channels)
        
        # Learnable scale for bbox regression at each FPN level
        self.scales = nn.ModuleList([
            ScaleLayer(init_value=1.0, use_aniso=use_aniso_scale) for _ in range(num_levels)
        ])
        
        # Learnable scale for classification and centerness at each FPN level
        if use_level_scales:
            self.cls_scales = nn.ModuleList([
                ScaleLayer(init_value=1.0) for _ in range(num_levels)
            ])
            self.ctr_scales = nn.ModuleList([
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
        if self.use_dfl:
            nn.init.normal_(self.bbox_pred.weight, std=0.01)
            init_bias = -((torch.arange(self.reg_max, dtype=torch.float32) - 3.0) ** 2) / 4.0
            self.bbox_pred.bias.data = init_bias.repeat(4)
        else:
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
                'bbox_dist':  List of (B, 4*reg_max, Hi, Wi) per level (if use_dfl)
        """
        cls_logits = []
        bbox_preds = []
        bbox_dist_preds = []
        centerness_preds = []
        
        for level_idx, feature in enumerate(features):
            # Shared towers
            if self.use_dense_head:
                if self.use_hierarchical_dense and (not self.scale_gated_hierarchical or level_idx >= 1):
                    cls_early = self.cls_tower[:3](feature)
                    cls_mid = self.cls_tower[3:6](cls_early)
                    cls_end = self.cls_tower[6:](cls_mid)
                    cls_feat = self.dense_cls_highway(cls_mid, cls_end, cls_early)
                    
                    reg_early = self.reg_tower[:3](feature)
                    reg_mid = self.reg_tower[3:6](reg_early)
                    reg_end = self.reg_tower[6:](reg_mid)
                    reg_feat = self.dense_reg_highway(reg_mid, reg_end, reg_early)
                else:
                    mid_split = max(3, (len(self.cls_tower) // 6) * 3)
                    cls_mid = self.cls_tower[:mid_split](feature)
                    cls_end = self.cls_tower[mid_split:](cls_mid)
                    cls_feat = self.dense_cls_highway(cls_mid, cls_end)
                    
                    reg_mid = self.reg_tower[:mid_split](feature)
                    reg_end = self.reg_tower[mid_split:](reg_mid)
                    reg_feat = self.dense_reg_highway(reg_mid, reg_end)
            else:
                cls_feat = self.cls_tower(feature)
                reg_feat = self.reg_tower(feature)
            
            # Residual tower highway connection
            if self.use_residual_tower:
                cls_feat = cls_feat + self.res_scale_cls * feature
                reg_feat = reg_feat + self.res_scale_reg * feature
            
            # Receptive Field Block multi-dilation context
            if self.use_rfb:
                cls_feat = self.cls_rfb(cls_feat)
                reg_feat = self.reg_rfb(reg_feat)
            
            # Cross-task feature interaction
            if self.use_task_aligned:
                cls_gate = self.gate_cls(reg_feat)
                reg_gate = self.gate_reg(cls_feat)
                cls_feat = cls_feat + self.alpha_cls * (cls_feat * cls_gate)
                reg_feat = reg_feat + self.alpha_reg * (reg_feat * reg_gate)
                
            # Cross-Task Dense Highway (optionally scale-gated for P4-P7 to protect P3 fine features)
            if self.use_cross_task_highway:
                if not self.scale_gated_highway or level_idx >= 1:
                    cls_feat, reg_feat = self.cross_task_highway(cls_feat, reg_feat)
            
            # Box regression with per-level scaling and stride normalization
            stride = self.strides[level_idx] if level_idx < len(self.strides) else 8
            if self.use_dfl:
                dist_logits = self.bbox_pred(reg_feat)
                continuous_reg = self.dfl_integral(dist_logits)
                bbox_preds.append(continuous_reg * stride)
                bbox_dist_preds.append(dist_logits)
            else:
                bbox_reg = self.scales[level_idx](self.bbox_pred(reg_feat))
                bbox_preds.append(torch.exp(bbox_reg.clamp(-5.0, 5.0)) * stride)
            
            if self.use_geom_centerness:
                ctr_feat = self.ctr_adapter(cls_feat, reg_feat)
                ctr_out = self.centerness(ctr_feat)
            else:
                ctr_out = self.centerness(cls_feat)
                
            if self.use_level_scales:
                centerness_preds.append(self.ctr_scales[level_idx](ctr_out))
            else:
                centerness_preds.append(ctr_out)
                
            # Classification predictions with optional anisotropic refinement and centerness logit modulation
            cls_feat_pred = self.aniso_refine(cls_feat) if self.use_aniso_refine else cls_feat
            cls_out = self.cls_logits(cls_feat_pred)
            if self.use_ctr_modulation:
                cls_out = self.ctr_modulator(cls_out, ctr_out)
            if self.use_level_scales:
                cls_logits.append(self.cls_scales[level_idx](cls_out))
            else:
                cls_logits.append(cls_out)
        
        result = {
            'cls_logits': cls_logits,
            'bbox_pred': bbox_preds,
            'centerness': centerness_preds,
        }
        if self.use_dfl:
            result['bbox_dist'] = bbox_dist_preds
        return result


class ScaleLayer(nn.Module):
    """
    Learnable multiplier for per-level bbox regression scaling.
    Supports optional anisotropic 4D coordinate scaling (l, t, r, b).
    
    Args:
        init_value: Initial scale value (default: 1.0)
        use_aniso: If True, adds zero-initialized 4D coordinate offsets (default: False)
    """
    
    def __init__(self, init_value: float = 1.0, use_aniso: bool = False):
        super().__init__()
        self.use_aniso = use_aniso
        self.scale = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))
        if use_aniso:
            self.delta_scale = nn.Parameter(torch.zeros(4, 1, 1, dtype=torch.float32))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_aniso and hasattr(self, 'delta_scale'):
            return x * (self.scale * (1.0 + self.delta_scale))
        return x * self.scale
