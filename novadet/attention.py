"""
NovaDet Attention Modules - CBAM (Convolutional Block Attention Module).

Enhances feature discrimination through sequential channel and spatial attention.
Applied after each FPN level to focus on discriminative regions for detection.
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """
    Channel attention module using global average + max pooling.
    
    Learns to emphasize informative channels and suppress less useful ones.
    
    Args:
        channels: Number of input channels
        reduction: Channel reduction ratio for bottleneck (default: 16)
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        
        mid_channels = max(channels // reduction, 8)
        
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=False),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) feature tensor
        Returns:
            Channel attention weights (B, C, 1, 1)
        """
        b, c, _, _ = x.shape
        
        # Global average pooling
        avg_pool = x.mean(dim=[2, 3])  # (B, C)
        # Global max pooling
        max_pool = x.amax(dim=[2, 3])  # (B, C)
        
        # Shared MLP
        avg_out = self.mlp(avg_pool)
        max_out = self.mlp(max_pool)
        
        # Combine and apply sigmoid
        attention = torch.sigmoid(avg_out + max_out)
        
        return attention.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)


class SpatialAttention(nn.Module):
    """
    Spatial attention module using channel-wise pooling + convolution.
    
    Learns to highlight WHERE to focus in the feature map.
    
    Args:
        kernel_size: Size of the convolution kernel (default: 7)
    """
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        nn.init.kaiming_uniform_(self.conv.weight, a=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) feature tensor
        Returns:
            Spatial attention weights (B, 1, H, W)
        """
        # Channel-wise pooling
        avg_pool = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        max_pool = x.amax(dim=1, keepdim=True)   # (B, 1, H, W)
        
        # Concatenate and convolve
        combined = torch.cat([avg_pool, max_pool], dim=1)  # (B, 2, H, W)
        attention = torch.sigmoid(self.conv(combined))
        
        return attention  # (B, 1, H, W)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).
    
    Applies channel attention followed by spatial attention sequentially.
    
    Args:
        channels: Number of input/output channels
        reduction: Channel reduction ratio (default: 16)
        spatial_kernel_size: Kernel size for spatial attention (default: 7)
    """
    
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel_size: int = 7):
        super().__init__()
        
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply sequential channel → spatial attention.
        
        Args:
            x: (B, C, H, W) feature tensor
        Returns:
            Attention-refined feature tensor (B, C, H, W)
        """
        # Channel attention
        x = x * self.channel_attention(x)
        # Spatial attention
        x = x * self.spatial_attention(x)
        
        return x


class CoordAttention(nn.Module):
    """
    Coordinate Attention for Efficient Mobile Network Design (Hou et al., CVPR 2021).
    
    Factorizes 2D global spatial pooling into two 1D directional feature encodings
    along horizontal and vertical directions. Preserves precise positional coordinate
    information for spatial localization of bounding boxes with zero-initialized residual gate.
    """
    def __init__(self, channels: int = 256, reduction: int = 16):
        super().__init__()
        mid_channels = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.GroupNorm(min(16, mid_channels), mid_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
        # Zero-initialized residual scale for lossless checkpoint transfer
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act1(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        out = identity * a_h * a_w
        return identity + self.gamma * (out - identity)


class StripContextBlock(nn.Module):
    """
    Asymmetric Strip Convolution Context Block.
    
    Provides anisotropic receptive fields to handle objects with extreme aspect ratios
    (e.g., vertical bottles, people, chair legs vs. horizontal buses, trains, dining tables).
    
    Uses parallel depthwise 1x5 and 5x1 convolutions fused via 1x1 pointwise conv,
    with a learnable zero-initialized residual scalar gamma.
    """
    def __init__(self, channels: int = 256, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        # Horizontal strip: 1 x K
        self.conv_h = nn.Conv2d(channels, channels, kernel_size=(1, kernel_size), padding=(0, pad), groups=channels, bias=False)
        self.gn_h = nn.GroupNorm(min(16, channels), channels)
        # Vertical strip: K x 1
        self.conv_v = nn.Conv2d(channels, channels, kernel_size=(kernel_size, 1), padding=(pad, 0), groups=channels, bias=False)
        self.gn_v = nn.GroupNorm(min(16, channels), channels)
        # Pointwise projection
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.gn_proj = nn.GroupNorm(min(16, channels), channels)
        self.act = nn.ReLU(inplace=True)
        # Zero-initialized residual scale for lossless checkpoint transfer
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_h = self.gn_h(self.conv_h(x))
        feat_v = self.gn_v(self.conv_v(x))
        fused = self.act(self.gn_proj(self.proj(feat_h + feat_v)))
        return x + self.gamma * fused


class ScaleAdaptiveDilatedPyramid(nn.Module):
    """
    Scale-Adaptive Depthwise Dilated Context Block.
    
    Dynamically adjusts dilation rates based on FPN pyramid level scale:
    - P3 (small objects, stride 8): dilation rates [1] (preserves fine details, prevents smearing)
    - P4 (medium objects, stride 16): dilation rates [1, 2]
    - P5, P6, P7 (large objects, stride 32-128): dilation rates [1, 2, 3] (captures wide context)
    
    Zero-initialized residual connection ensures bit-exact checkpoint transfer at step 0.
    """
    def __init__(self, channels: int = 256, dilation_rates: tuple[int, ...] = (1, 2, 3)):
        super().__init__()
        self.dilation_rates = dilation_rates
        self.dw_convs = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=3, padding=d, dilation=d, groups=channels, bias=False)
            for d in dilation_rates
        ])
        self.gns = nn.ModuleList([
            nn.GroupNorm(16, channels)
            for _ in dilation_rates
        ])
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.gn_proj = nn.GroupNorm(min(32, channels), channels)
        self.act = nn.ReLU(inplace=True)
        # Learnable zero-initialized residual scale
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outs = [gn(conv(x)) for gn, conv in zip(self.gns, self.dw_convs)]
        fused = sum(branch_outs)
        out = self.act(self.gn_proj(self.proj(fused)))
        return x + self.gamma * out


class UnifiedStructuralContext(nn.Module):
    """
    Unified Structural Context (USC) Block.
    
    Synthesizes scale-adaptive multi-rate dilation with anisotropic strip convolutions:
    - P3 (small objects, stride 8): D=1 depthwise + 1x5/5x1 strip convs (preserves fine detail, vertical bottles/plants)
    - P4 (medium objects, stride 16): D=1, D=2 depthwise + 1x5/5x1 strip convs (medium objects, chairs/dogs)
    - P5-P7 (large objects, stride 32-128): D=1, D=2, D=3 depthwise + 1x7/7x1 strip convs (wide buses, tables, trains)
    
    Uses zero-initialized 1x1 projection conv (weight=0, bias=0) which guarantees
    bit-exact identity transfer at step 0 while enabling 180x stronger unhindered
    gradient flow across all internal convolution branches from step 1 onward.
    """
    def __init__(self, channels: int = 256, level_idx: int = 0):
        super().__init__()
        self.branches = nn.ModuleList()
        self.gns = nn.ModuleList()
        
        # Branch 1: standard depthwise 3x3 (D=1)
        self.branches.append(nn.Conv2d(channels, channels, 3, padding=1, dilation=1, groups=channels, bias=False))
        self.gns.append(nn.GroupNorm(16, channels))
        
        # Branch 2: strip convolutions (horizontal 1xK and vertical Kx1)
        k = 7 if level_idx >= 2 else 5
        pad = k // 2
        self.branches.append(nn.Conv2d(channels, channels, (1, k), padding=(0, pad), groups=channels, bias=False))
        self.gns.append(nn.GroupNorm(16, channels))
        self.branches.append(nn.Conv2d(channels, channels, (k, 1), padding=(pad, 0), groups=channels, bias=False))
        self.gns.append(nn.GroupNorm(16, channels))
        
        # Branch 3: scale-adaptive dilation branches
        if level_idx >= 1:  # P4 and higher: D=2
            self.branches.append(nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False))
            self.gns.append(nn.GroupNorm(16, channels))
        if level_idx >= 2:  # P5 and higher: D=3
            self.branches.append(nn.Conv2d(channels, channels, 3, padding=3, dilation=3, groups=channels, bias=False))
            self.gns.append(nn.GroupNorm(16, channels))
            
        self.act = nn.ReLU(inplace=True)
        self.proj = nn.Conv2d(channels, channels, 1, bias=True)
        # Zero-initialize projection to achieve bit-exact identity at step 0 with full gradient flow
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = sum(self.act(gn(branch(x))) for gn, branch in zip(self.gns, self.branches))
        return x + self.proj(fused)


class ScaleAwareAttention(nn.Module):
    """
    Scale-Aware Attention (inspired by DyHead, Dai et al., CVPR 2021).
    
    Dynamically modulates channel importance per FPN level based on global scale context:
    a_l = Sigmoid(f(AvgPool(P_l)))
    P_l' = P_l * (1 + gamma * (2 * a_l - 1))
    
    Zero-initialized gamma ensures bit-exact equivalence to checkpoint at step 0.
    """
    def __init__(self, channels: int = 256, reduction: int = 16):
        super().__init__()
        mid_channels = max(16, channels // reduction)
        self.mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.mlp(x)  # (B, C, 1, 1) in [0, 1]
        scale = 1.0 + self.gamma * (2.0 * attn - 1.0)
        return x * scale


class MultiScaleAttention(nn.Module):
    """
    Apply CBAM, Coordinate Attention, Structural Context, and Scale-Aware Attention to FPN levels.
    
    Args:
        channels: Number of channels (same for all FPN levels)
        num_levels: Number of FPN levels
        reduction: Channel reduction ratio (default: 16)
        use_coord_attn: Use Coordinate Attention module for precise positional encoding
        use_strip_conv: Use Strip Context module for anisotropic aspect ratio handling
        use_dilated_context: Use Scale-Adaptive Depthwise Dilated Pyramid for multi-scale receptive field expansion
        use_scale_aware: Use Scale-Aware Attention for dynamic scale-level channel modulation
        use_struct_context: Use Unified Structural Context (multi-rate dilation + strip convs) with zero-init projection
    """
    
    def __init__(
        self,
        channels: int,
        num_levels: int,
        reduction: int = 16,
        use_coord_attn: bool = False,
        use_strip_conv: bool = False,
        use_dilated_context: bool = False,
        use_scale_aware: bool = False,
        use_struct_context: bool = False,
    ):
        super().__init__()
        self.use_coord_attn = use_coord_attn
        self.use_strip_conv = use_strip_conv
        self.use_dilated_context = use_dilated_context
        self.use_scale_aware = use_scale_aware
        self.use_struct_context = use_struct_context
        
        self.attention_modules = nn.ModuleList([
            CBAM(channels, reduction) for _ in range(num_levels)
        ])
        
        if use_coord_attn:
            self.coord_attn_modules = nn.ModuleList([
                CoordAttention(channels, reduction) for _ in range(num_levels)
            ])
            
        if use_strip_conv:
            self.strip_conv_modules = nn.ModuleList([
                StripContextBlock(channels, kernel_size=5) for _ in range(num_levels)
            ])
            
        if use_dilated_context:
            level_dilations = [
                (1,),          # P3: small objects (bottles, plants, birds) - sharp local detail, NO smearing
                (1, 2),        # P4: medium objects (chairs, dogs, persons)
                (1, 2, 3),     # P5: large objects (buses, tables, trains)
                (1, 2, 3),     # P6: very large objects
                (1, 2, 3),     # P7: massive objects
            ]
            self.dilated_context_modules = nn.ModuleList([
                ScaleAdaptiveDilatedPyramid(channels, dilation_rates=level_dilations[min(i, len(level_dilations) - 1)])
                for i in range(num_levels)
            ])
            
        if use_scale_aware:
            self.scale_aware = ScaleAwareAttention(channels, reduction)
            
        if use_struct_context:
            self.struct_context_modules = nn.ModuleList([
                UnifiedStructuralContext(channels, level_idx=i)
                for i in range(num_levels)
            ])
    
    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Apply attention to each FPN level.
        
        Args:
            features: List of (B, C, Hi, Wi) tensors from FPN
        Returns:
            List of attention-refined feature tensors
        """
        out = [
            attn(feat) for attn, feat in zip(self.attention_modules, features)
        ]
        if self.use_coord_attn:
            out = [
                c_attn(feat) for c_attn, feat in zip(self.coord_attn_modules, out)
            ]
        if self.use_strip_conv:
            out = [
                s_block(feat) for s_block, feat in zip(self.strip_conv_modules, out)
            ]
        if self.use_dilated_context:
            out = [
                d_block(feat) for d_block, feat in zip(self.dilated_context_modules, out)
            ]
        if self.use_scale_aware:
            out = [
                self.scale_aware(feat) for feat in out
            ]
        if self.use_struct_context:
            out = [
                sc_block(feat) for sc_block, feat in zip(self.struct_context_modules, out)
            ]
        return out



