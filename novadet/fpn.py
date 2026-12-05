"""
NovaDet Feature Pyramid Network (FPN).

Produces multi-scale feature maps P3-P7 from backbone features C3-C5.
Uses top-down pathway with lateral connections for rich semantic features
at all scales.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SPPF(nn.Module):
    """
    Spatial Pyramid Pooling - Fast (SPPF) module.
    
    Expands receptive field at C5 via cascaded max pooling layers
    (equivalent to 5x5, 9x9, 13x13 pooling) with zero-initialized residual connection.
    Captures multi-scale contextual information for large and composite objects
    without sacrificing spatial resolution or disrupting pretrained representations.
    """
    def __init__(self, in_channels: int, out_channels: int, pool_size: int = 5):
        super().__init__()
        mid_channels = in_channels // 2
        self.cv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.gn1 = nn.GroupNorm(math.gcd(32, mid_channels), mid_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=pool_size, stride=1, padding=pool_size // 2)
        self.cv2 = nn.Conv2d(mid_channels * 4, out_channels, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(math.gcd(32, out_channels), out_channels)
        self.act2 = nn.ReLU(inplace=True)
        # Zero-initialized residual scale for seamless transfer
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = self.act1(self.gn1(self.cv1(x)))
        y1 = self.pool(x_proj)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        fused = torch.cat([x_proj, y1, y2, y3], dim=1)
        out = self.act2(self.gn2(self.cv2(fused)))
        return x + self.gamma * out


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
        use_pafpn: Use PANet bottom-up path aggregation network
        use_sppf: Use Spatial Pyramid Pooling - Fast on C5
    """
    
    def __init__(
        self,
        in_channels_list: list[int],
        out_channels: int = 256,
        extra_levels: int = 2,
        use_pafpn: bool = False,
        use_sppf: bool = False,
        use_bifpn_skips: bool = False,
        use_res_upsample: bool = False,
        use_c2_bridge: bool = False,
        c2_in_channels: int = 256,
    ):
        super().__init__()
        
        self.out_channels = out_channels
        self.extra_levels = extra_levels
        self.use_pafpn = use_pafpn
        self.use_sppf = use_sppf
        self.use_bifpn_skips = use_bifpn_skips
        self.use_res_upsample = use_res_upsample
        self.use_c2_bridge = use_c2_bridge
        
        if use_sppf:
            self.sppf = SPPF(out_channels, out_channels)
            
        if use_res_upsample:
            self.upsample_alphas = nn.ParameterList([
                nn.Parameter(torch.zeros(1))
                for _ in range(len(in_channels_list) - 1)
            ])

        if use_c2_bridge:
            self.c2_bridge = nn.Sequential(
                nn.Conv2d(c2_in_channels, out_channels, kernel_size=1, bias=False),
                nn.GroupNorm(min(32, out_channels), out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(min(32, out_channels), out_channels),
                nn.ReLU(inplace=True),
            )
            # Semantic Spatial Gate: filters high-frequency background noise using P3 semantics
            self.c2_gate = nn.Sequential(
                nn.Conv2d(out_channels, 1, kernel_size=1),
                nn.Sigmoid(),
            )
            # Zero-initialized residual scale for seamless warm-start from trained checkpoints
            self.gamma_c2 = nn.Parameter(torch.zeros(1))
        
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
        
        # Bottom-up PANet pathway (P3 -> P4 -> P5 -> P6 -> P7)
        num_total_levels = len(in_channels_list) + extra_levels
        if use_pafpn:
            self.downsample_convs = nn.ModuleList([
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
                for _ in range(num_total_levels - 1)
            ])
            self.pafpn_convs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(32, out_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(num_total_levels - 1)
            ])
            # Learnable residual scale initialized to 0.0 for seamless transfer
            self.gammas = nn.ParameterList([
                nn.Parameter(torch.zeros(1))
                for _ in range(num_total_levels - 1)
            ])
            # BiFPN lateral skip residual scales (for P4, P5 nodes)
            if use_bifpn_skips:
                self.bifpn_betas = nn.ParameterList([
                    nn.Parameter(torch.zeros(1))
                    for _ in range(len(in_channels_list) - 1)
                ])
        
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
            List of feature tensors [P3, P4, P5, P6, P7] (or [N3, N4, N5, N6, N7] if use_pafpn=True)
        """
        # Extract features in order
        feature_list = [features['C3'], features['C4'], features['C5']]
        
        # Apply lateral connections
        laterals = [
            lateral_conv(feat)
            for lateral_conv, feat in zip(self.lateral_convs, feature_list)
        ]
        if self.use_sppf:
            laterals[-1] = self.sppf(laterals[-1])
        laterals_orig = list(laterals)
        
        # Top-down pathway (from P5 to P3)
        for i in range(len(laterals) - 1, 0, -1):
            # Upsample higher level and add to lower level
            tgt_size = laterals[i - 1].shape[2:]
            upsampled = F.interpolate(
                laterals[i],
                size=tgt_size,
                mode='nearest',
            )
            if self.use_res_upsample:
                upsampled_bi = F.interpolate(
                    laterals[i],
                    size=tgt_size,
                    mode='bilinear',
                    align_corners=False,
                )
                upsampled = upsampled + self.upsample_alphas[i - 1] * (upsampled_bi - upsampled)
            laterals[i - 1] = laterals[i - 1] + upsampled
        
        # Apply output convolutions
        outputs = [
            output_conv(lateral)
            for output_conv, lateral in zip(self.output_convs, laterals)
        ]

        # C2 -> P3 Gated Feature Bridge (selective spatial detail injection into P3)
        if self.use_c2_bridge and 'C2' in features:
            c2_down = self.c2_bridge(features['C2'])
            spatial_gate = self.c2_gate(outputs[0])
            outputs[0] = outputs[0] + self.gamma_c2 * (spatial_gate * c2_down)
        
        # Generate extra levels (P6, P7)
        last_feat = feature_list[-1]  # C5 for P6
        for i, extra_conv in enumerate(self.extra_convs):
            if i == 0:
                extra_out = extra_conv(last_feat)
            else:
                extra_out = extra_conv(F.relu(outputs[-1]))
            outputs.append(extra_out)
        
        if not self.use_pafpn:
            return outputs  # [P3, P4, P5, P6, P7]
        
        # Bottom-up PANet/BiFPN pathway: propagate fine localization features up
        pafpn_outputs = [outputs[0]]
        for i in range(1, len(outputs)):
            downsampled = self.downsample_convs[i - 1](pafpn_outputs[-1])
            if self.use_bifpn_skips and (i - 1) < len(self.bifpn_betas):
                in_feat = outputs[i] + downsampled + self.bifpn_betas[i - 1] * laterals_orig[i]
            else:
                in_feat = outputs[i] + downsampled
            fused = self.pafpn_convs[i - 1](in_feat)
            n_i = outputs[i] + self.gammas[i - 1] * fused
            pafpn_outputs.append(n_i)
        
        return pafpn_outputs
    
    def get_out_channels(self) -> int:
        """Return output channels (same for all levels)."""
        return self.out_channels
    
    def get_num_levels(self) -> int:
        """Return total number of FPN levels."""
        return len(self.lateral_convs) + self.extra_levels
