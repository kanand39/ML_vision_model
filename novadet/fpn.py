"""
NovaDet Feature Pyramid Network (FPN).

Produces multi-scale feature maps P3-P7 from backbone features C3-C5.
Uses top-down pathway with lateral connections for rich semantic features
at all scales.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FPN(nn.Module):
    """
    Feature Pyramid Network producing P3-P7 from C3-C5.
    
    Architecture:
        - Lateral connections: 1x1 conv to reduce channel dims
        - Top-down pathway: upsample + add for semantic enrichment
        - Output convs: 3x3 conv to reduce aliasing
        - P6, P7: extra levels via strided convolution for large objects
    
    Args:
        in_channels_list: Input channels from backbone [C3, C4, C5]
        out_channels: Output channels for all FPN levels (default: 256)
        extra_levels: Number of extra downsampled levels (default: 2 for P6, P7)
    """
    
    def __init__(
        self,
        in_channels_list: list[int],
        out_channels: int = 256,
        extra_levels: int = 2,
    ):
        super().__init__()
        
        self.out_channels = out_channels
        self.extra_levels = extra_levels
        
        # Lateral connections (1x1 convolutions)
        self.lateral_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=1)
            )
        
        # Output convolutions (3x3 to reduce aliasing from upsampling)
        self.output_convs = nn.ModuleList()
        for _ in in_channels_list:
            self.output_convs.append(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            )
        
        # Extra levels (P6, P7) via strided convolution
        self.extra_convs = nn.ModuleList()
        for i in range(extra_levels):
            if i == 0:
                # P6 from C5 (or P5)
                in_ch = in_channels_list[-1]
            else:
                # P7 from P6, etc.
                in_ch = out_channels
            self.extra_convs.append(
                nn.Conv2d(in_ch, out_channels, kernel_size=3, stride=2, padding=1)
            )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize FPN weights with Kaiming initialization."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, a=1)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, features: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """
        Forward pass producing P3-P7 feature maps.
        
        Args:
            features: Dict with 'C3', 'C4', 'C5' from backbone
            
        Returns:
            List of feature tensors [P3, P4, P5, P6, P7]
        """
        # Extract features in order
        feature_list = [features['C3'], features['C4'], features['C5']]
        
        # Apply lateral connections
        laterals = [
            lateral_conv(feat)
            for lateral_conv, feat in zip(self.lateral_convs, feature_list)
        ]
        
        # Top-down pathway (from P5 to P3)
        for i in range(len(laterals) - 1, 0, -1):
            # Upsample higher level and add to lower level
            upsampled = F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[2:],
                mode='nearest',
            )
            laterals[i - 1] = laterals[i - 1] + upsampled
        
        # Apply output convolutions
        outputs = [
            output_conv(lateral)
            for output_conv, lateral in zip(self.output_convs, laterals)
        ]
        
        # Generate extra levels (P6, P7)
        last_feat = feature_list[-1]  # C5 for P6
        for i, extra_conv in enumerate(self.extra_convs):
            if i == 0:
                extra_out = extra_conv(last_feat)
            else:
                extra_out = extra_conv(F.relu(outputs[-1]))
            outputs.append(extra_out)
        
        return outputs  # [P3, P4, P5, P6, P7]
    
    def get_out_channels(self) -> int:
        """Return output channels (same for all levels)."""
        return self.out_channels
    
    def get_num_levels(self) -> int:
        """Return total number of FPN levels."""
        return len(self.lateral_convs) + self.extra_levels
