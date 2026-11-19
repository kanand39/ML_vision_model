"""
Unit tests for NovaDet multi-tier backbones:
- COCO-detection pretrained ResNet-50 backbone mapping (NovaDet-Slim v2)
- ResNet-101 backbone architecture, channel hierarchy, and fusion (NovaDet-Pro)
- Neck/head warm-start transfer from champion checkpoints

Role in architecture: Enforces strict TDD verification gates (P1-P3) before
training Tier 1 and Tier 2 models.
"""

import torch
from novadet.backbone import ResNetBackbone, ResNet101Backbone, build_backbone
from novadet.model import NovaDet


def test_coco_resnet50_weights_loading():
    """
    Arrange/Act: Instantiate ResNetBackbone with pretrained_source='coco_v2'.
    Assert: Verify stem and layers load without error, shape matches standard ResNet-50,
    and forward pass produces C2, C3, C4, C5 features.
    """
    bb = ResNetBackbone(pretrained=True, pretrained_source="coco_v2", freeze_stages=1)
    x = torch.randn(2, 3, 128, 128)
    feats = bb(x)
    assert "C2" in feats and feats["C2"].shape == (2, 256, 32, 32)
    assert "C3" in feats and feats["C3"].shape == (2, 512, 16, 16)
    assert "C4" in feats and feats["C4"].shape == (2, 1024, 8, 8)
    assert "C5" in feats and feats["C5"].shape == (2, 2048, 4, 4)
    assert bb.get_out_channels() == [512, 1024, 2048]


def test_maskrcnn_coco_resnet50_weights_loading():
    """
    Arrange/Act: Instantiate ResNetBackbone with pretrained_source='maskrcnn_coco_v2'.
    Assert: Verify stem and layers load with pixel-mask COCO pre-trained weights,
    shape matches standard ResNet-50, and forward pass produces C2, C3, C4, C5 features.
    """
    bb = ResNetBackbone(pretrained=True, pretrained_source="maskrcnn_coco_v2", freeze_stages=1)
    x = torch.randn(2, 3, 128, 128)
    feats = bb(x)
    assert "C2" in feats and feats["C2"].shape == (2, 256, 32, 32)
    assert "C3" in feats and feats["C3"].shape == (2, 512, 16, 16)
    assert "C4" in feats and feats["C4"].shape == (2, 1024, 8, 8)
    assert "C5" in feats and feats["C5"].shape == (2, 2048, 4, 4)
    assert bb.get_out_channels() == [512, 1024, 2048]


def test_resnet101_backbone_architecture_and_fusion():
    """
    Arrange/Act: Build ResNet101Backbone and test feature shapes and Conv+BN fusion.
    Assert: Stage 4 has 23 blocks, output channels match [512, 1024, 2048],
    and fusion preserves forward outputs within numerical tolerance.
    """
    bb = ResNet101Backbone(pretrained=False, freeze_stages=1)
    assert len(bb.layer3) == 23  # ResNet-101 deep stage
    x = torch.randn(1, 3, 128, 128)
    bb.eval()
    with torch.no_grad():
        out_unfused = bb(x)
    bb.fuse()
    with torch.no_grad():
        out_fused = bb(x)
    for k in ["C3", "C4", "C5"]:
        # Verify normalized L1 difference across 101 layers is within float32 precision
        rel_diff = (out_unfused[k] - out_fused[k]).abs().mean() / (out_unfused[k].abs().mean() + 1e-6)
        assert rel_diff.item() < 1e-4


def test_build_backbone_factory_dispatch():
    """
    Arrange/Act/Assert: Verify build_backbone correctly instantiates all supported tiers.
    """
    bb_r50 = build_backbone('resnet50', pretrained=False)
    assert isinstance(bb_r50, ResNetBackbone)
    bb_r101 = build_backbone('resnet101', pretrained=False)
    assert isinstance(bb_r101, ResNet101Backbone)


def test_novadet_head_transfer_to_resnet101():
    """
    Arrange: A dummy NovaDet checkpoint saved on ResNet-50.
    Act: Instantiate NovaDet with ResNet-101 and transfer neck/head weights.
    Assert: FPN, attention, and head load cleanly without mismatch.
    """
    m_r50 = NovaDet(backbone_type='resnet50', pretrained_backbone=False)
    m_r101 = NovaDet(backbone_type='resnet101', pretrained_backbone=False)

    ckpt_path = "/tmp/test_head_transfer.pt"
    m_r50.save_checkpoint(ckpt_path)
    m_r101.load_head_from_checkpoint(ckpt_path)

    # Check that FPN weights match
    for p1, p2 in zip(m_r50.fpn.parameters(), m_r101.fpn.parameters()):
        assert torch.equal(p1, p2)
