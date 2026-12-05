"""
NovaDet Multi-Tier Backbones:
- ResNet-50 (with ImageNet-1K V2 or COCO-detection V2 pretraining)
- ResNet-101 (deep 23-block Stage 4 for NovaDet-Pro)
- ConvNeXt-Tiny (modern depthwise inverted bottleneck ConvNet)

Role in architecture: Provides multi-scale C2 (stride 4), C3 (stride 8),
C4 (stride 16), and C5 (stride 32) feature hierarchies with Conv+BN fusion support.
"""

import torch
import torch.nn as nn
from torchvision.models import (
    resnet50,
    ResNet50_Weights,
    resnet101,
    ResNet101_Weights,
)


def _load_coco_resnet50_weights(target_backbone: nn.Module, source: str = "coco_v2"):
    """
    Load FasterRCNN-ResNet50-FPN-V2 or MaskRCNN-ResNet50-FPN-V2 COCO pre-trained weights into ResNetBackbone.
    Remaps conv1 and bn1 into the stem container and loads layers 1-4 with strict parity.
    """
    import torchvision.models.detection as det

    if source in ("maskrcnn_coco_v2", "maskrcnn_v2"):
        v2 = det.maskrcnn_resnet50_fpn_v2(weights=det.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1)
    else:
        v2 = det.fasterrcnn_resnet50_fpn_v2(weights=det.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1)
    body_sd = v2.backbone.body.state_dict()

    mapped = {}
    for k, v in body_sd.items():
        if k.startswith("conv1."):
            mapped["stem.0." + k[6:]] = v
        elif k.startswith("bn1."):
            mapped["stem.1." + k[4:]] = v
        else:
            mapped[k] = v

    target_backbone.load_state_dict(mapped, strict=True)


class BaseResNetBackbone(nn.Module):
    """Base class for ResNet feature extractors (ResNet-50 and ResNet-101)."""

    OUT_CHANNELS = {
        "C2": 256,
        "C3": 512,
        "C4": 1024,
        "C5": 2048,
    }

    def __init__(self, resnet_model: nn.Module, freeze_bn: bool = True, freeze_stages: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            resnet_model.conv1,
            resnet_model.bn1,
            resnet_model.relu,
            resnet_model.maxpool,
        )
        self.layer1 = resnet_model.layer1  # C2: stride 4, 256 channels
        self.layer2 = resnet_model.layer2  # C3: stride 8, 512 channels
        self.layer3 = resnet_model.layer3  # C4: stride 16, 1024 channels
        self.layer4 = resnet_model.layer4  # C5: stride 32, 2048 channels

        self.freeze_bn = freeze_bn
        self.freeze_stages = freeze_stages
        self._freeze_layers()

    def _freeze_layers(self):
        if self.freeze_stages >= 0:
            for param in self.stem.parameters():
                param.requires_grad = False

        freeze_map = {1: [self.layer1], 2: [self.layer1, self.layer2]}
        for stage_idx in range(1, self.freeze_stages + 1):
            if stage_idx in freeze_map:
                for layer in freeze_map[stage_idx]:
                    for param in layer.parameters():
                        param.requires_grad = False

        if self.freeze_bn:
            self._freeze_batch_norm()

    def _freeze_batch_norm(self):
        for module in self.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            self._freeze_batch_norm()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"C2": c2, "C3": c3, "C4": c4, "C5": c5}

    def get_out_channels(self) -> list[int]:
        return [self.OUT_CHANNELS["C3"], self.OUT_CHANNELS["C4"], self.OUT_CHANNELS["C5"]]

    def fuse(self):
        from torchvision.models.resnet import Bottleneck
        from torch.nn.utils.fusion import fuse_conv_bn_eval

        self.eval()
        if isinstance(self.stem[0], nn.Conv2d) and isinstance(self.stem[1], (nn.BatchNorm2d, nn.SyncBatchNorm)):
            self.stem[0] = fuse_conv_bn_eval(self.stem[0], self.stem[1])
            self.stem[1] = nn.Identity()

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


class ResNetBackbone(BaseResNetBackbone):
    """
    ResNet-50 backbone for multi-scale feature extraction (NovaDet-Slim).

    Args:
        pretrained: Whether to load pretrained weights
        pretrained_source: 'imagenet' (ImageNet-1K V2), 'coco_v2' (FasterRCNN-ResNet50-V2 COCO detection),
                           or 'maskrcnn_coco_v2' (MaskRCNN-ResNet50-V2 COCO instance segmentation)
        freeze_bn: Freeze batch normalization layers (default: True)
        freeze_stages: Number of early stages to freeze (0-2, default: 1)
    """

    def __init__(
        self,
        pretrained: bool = True,
        pretrained_source: str = "imagenet",
        freeze_bn: bool = True,
        freeze_stages: int = 1,
    ):
        if pretrained and pretrained_source == "imagenet":
            weights = ResNet50_Weights.IMAGENET1K_V2
            model = resnet50(weights=weights)
        else:
            model = resnet50(weights=None)

        super().__init__(resnet_model=model, freeze_bn=freeze_bn, freeze_stages=freeze_stages)

        if pretrained and pretrained_source in ("coco_v2", "maskrcnn_coco_v2", "maskrcnn_v2"):
            _load_coco_resnet50_weights(self, source=pretrained_source)


class ResNet101Backbone(BaseResNetBackbone):
    """
    ResNet-101 deep backbone for NovaDet-Pro (3.8x deeper Stage 4, 23 bottleneck blocks).

    Args:
        pretrained: Whether to load ImageNet-1K V2 weights
        freeze_bn: Freeze batch normalization layers (default: True)
        freeze_stages: Number of early stages to freeze (0-2, default: 1)
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_bn: bool = True,
        freeze_stages: int = 1,
    ):
        weights = ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet101(weights=weights)
        super().__init__(resnet_model=model, freeze_bn=freeze_bn, freeze_stages=freeze_stages)


class ConvNeXtBackbone(nn.Module):
    """
    ConvNeXt-Tiny modern ConvNet backbone for multi-scale feature extraction.
    """

    OUT_CHANNELS = {
        "C2": 96,
        "C3": 192,
        "C4": 384,
        "C5": 768,
    }

    def __init__(self, pretrained: bool = True, freeze_stages: int = 1):
        super().__init__()
        from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = convnext_tiny(weights=weights)

        self.stage0_1 = nn.Sequential(model.features[0], model.features[1])
        self.stage2_3 = nn.Sequential(model.features[2], model.features[3])
        self.stage4_5 = nn.Sequential(model.features[4], model.features[5])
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
        return {"C2": c2, "C3": c3, "C4": c4, "C5": c5}

    def get_out_channels(self) -> list[int]:
        return [self.OUT_CHANNELS["C3"], self.OUT_CHANNELS["C4"], self.OUT_CHANNELS["C5"]]


class MobileNetV3LargeBackbone(nn.Module):
    """
    MobileNetV3-Large ultra-lightweight edge backbone for NovaDet-Nano (Raspberry Pi 5 / ARM tier).

    Extracts multi-scale inverted-residual + Squeeze-and-Excitation hierarchies:
      - C2: stride 4,   24 channels (features[0..3])
      - C3: stride 8,   40 channels (features[4..6])
      - C4: stride 16, 112 channels (features[7..12])
      - C5: stride 32, 960 channels (features[13..16])

    Supports COCO-detection pretraining from FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
    and recursive Conv2d+BatchNorm2d fusion across all Conv2dNormActivation blocks.
    """

    OUT_CHANNELS = {
        "C2": 24,
        "C3": 40,
        "C4": 112,
        "C5": 960,
    }

    def __init__(
        self,
        pretrained: bool = True,
        pretrained_source: str = "coco_v2",
        freeze_bn: bool = True,
        freeze_stages: int = 1,
    ):
        super().__init__()
        from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

        if pretrained and pretrained_source == "imagenet":
            base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        else:
            base = mobilenet_v3_large(weights=None)
            if pretrained and pretrained_source in ("coco_v2", "maskrcnn_coco_v2", "coco"):
                import torchvision.models.detection as det
                det_m = det.fasterrcnn_mobilenet_v3_large_fpn(
                    weights=det.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
                )
                # FrozenBatchNorm2d omits num_batches_tracked; load all learned weights/stats cleanly
                missing, unexpected = base.features.load_state_dict(
                    det_m.backbone.body.state_dict(), strict=False
                )
                non_tracker_missing = [k for k in missing if not k.endswith("num_batches_tracked")]
                if non_tracker_missing or unexpected:
                    raise RuntimeError(
                        f"MobileNetV3 COCO transfer mismatch: missing={non_tracker_missing}, unexpected={unexpected}"
                    )

        feats = base.features
        self.stage_c2 = nn.Sequential(*[feats[i] for i in range(0, 4)])
        self.stage_c3 = nn.Sequential(*[feats[i] for i in range(4, 7)])
        self.stage_c4 = nn.Sequential(*[feats[i] for i in range(7, 13)])
        self.stage_c5 = nn.Sequential(*[feats[i] for i in range(13, 17)])

        self.freeze_bn = freeze_bn
        self.freeze_stages = freeze_stages
        if freeze_stages >= 1:
            for p in self.stage_c2.parameters():
                p.requires_grad = False
        if freeze_stages >= 2:
            for p in self.stage_c3.parameters():
                p.requires_grad = False
        if self.freeze_bn:
            self._freeze_batch_norm()

    def _freeze_batch_norm(self):
        for module in self.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            self._freeze_batch_norm()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c2 = self.stage_c2(x)
        c3 = self.stage_c3(c2)
        c4 = self.stage_c4(c3)
        c5 = self.stage_c5(c4)
        return {"C2": c2, "C3": c3, "C4": c4, "C5": c5}

    def get_out_channels(self) -> list[int]:
        return [self.OUT_CHANNELS["C3"], self.OUT_CHANNELS["C4"], self.OUT_CHANNELS["C5"]]

    def fuse(self):
        """Recursively fuse all sequential (Conv2d, BatchNorm2d) pairs across MobileNetV3 blocks."""
        from torch.nn.utils.fusion import fuse_conv_bn_eval

        self.eval()

        def _fuse_seq(mod: nn.Module):
            for child in mod.children():
                if isinstance(child, nn.Sequential) and len(child) >= 2:
                    if isinstance(child[0], nn.Conv2d) and isinstance(child[1], (nn.BatchNorm2d, nn.SyncBatchNorm)):
                        child[0] = fuse_conv_bn_eval(child[0], child[1])
                        child[1] = nn.Identity()
                _fuse_seq(child)

        _fuse_seq(self)
        return self


def build_backbone(
    backbone_type: str = "resnet50",
    pretrained: bool = True,
    pretrained_source: str = "imagenet",
    freeze_stages: int = 1,
) -> nn.Module:
    """Factory function to build detection backbones across all tiers."""
    backbone_type = backbone_type.lower()
    if backbone_type == "resnet50":
        return ResNetBackbone(
            pretrained=pretrained,
            pretrained_source=pretrained_source,
            freeze_bn=True,
            freeze_stages=freeze_stages,
        )
    elif backbone_type in ("resnet101", "resnet-101"):
        return ResNet101Backbone(
            pretrained=pretrained,
            freeze_bn=True,
            freeze_stages=freeze_stages,
        )
    elif backbone_type in ("convnext_tiny", "convnext"):
        return ConvNeXtBackbone(pretrained=pretrained, freeze_stages=freeze_stages)
    elif backbone_type in ("mobilenet_v3_large", "mobilenetv3", "nano"):
        return MobileNetV3LargeBackbone(
            pretrained=pretrained,
            pretrained_source=pretrained_source,
            freeze_bn=True,
            freeze_stages=freeze_stages,
        )
    else:
        raise ValueError(
            f"Unknown backbone_type '{backbone_type}'. Supported: 'resnet50', 'resnet101', 'convnext_tiny', 'mobilenet_v3_large'"
        )
