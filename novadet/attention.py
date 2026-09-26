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


class MultiScaleAttention(nn.Module):
    """
    Apply CBAM and optional Coordinate Attention to each FPN level.
    
    Args:
        channels: Number of channels (same for all FPN levels)
        num_levels: Number of FPN levels
        reduction: Channel reduction ratio (default: 16)
        use_coord_attn: Use Coordinate Attention module for precise positional encoding
    """
    
    def __init__(self, channels: int, num_levels: int, reduction: int = 16, use_coord_attn: bool = False):
        super().__init__()
        self.use_coord_attn = use_coord_attn
        
        self.attention_modules = nn.ModuleList([
            CBAM(channels, reduction) for _ in range(num_levels)
        ])
        
        if use_coord_attn:
            self.coord_attn_modules = nn.ModuleList([
                CoordAttention(channels, reduction) for _ in range(num_levels)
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
        return out
