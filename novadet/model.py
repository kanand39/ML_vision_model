"""
NovaDet - Full Model Assembly.

Combines backbone, FPN, attention, and detection head into a single module.
Supports training and inference modes, model save/load, and .pt export.
"""

import torch
import torch.nn as nn
from pathlib import Path

from novadet.backbone import ResNetBackbone, ResNet101Backbone, ConvNeXtBackbone, build_backbone
from novadet.fpn import FPN
from novadet.attention import MultiScaleAttention
from novadet.head import FCOSHead
from novadet.postprocess import postprocess_detections


# FPN strides for P3, P4, P5, P6, P7
FPN_STRIDES = [8, 16, 32, 64, 128]


class NovaDet(nn.Module):
    """
    NovaDet: Anchor-Free Vision Object Detector.
    
    Complete detection pipeline:
        Backbone (ResNet-50 / ConvNeXt-Tiny) → FPN (P3-P7) → Attention → FCOS Head → Decoded Boxes
    
    Args:
        num_classes: Number of detection classes (default: 20 for VOC)
        backbone_type: Backbone architecture ('resnet50' or 'convnext_tiny')
        pretrained_backbone: Use ImageNet pretrained backbone
        fpn_channels: Number of channels in FPN feature maps (default: 256)
        freeze_backbone_stages: Number of early backbone stages to freeze (0-2)
        use_deformable: Use deformable convs in detection head
        use_pafpn: Use PANet bottom-up path aggregation network
        use_task_aligned: Use task-aligned feature interaction in head
    """
    
    def __init__(
        self,
        num_classes: int = 20,
        backbone_type: str = 'resnet50',
        pretrained_backbone: bool = True,
        pretrained_source: str = 'imagenet',
        fpn_channels: int = 256,
        head_convs: int = 4,
        freeze_backbone_stages: int = 1,
        use_deformable: bool = False,
        use_pafpn: bool = False,
        use_task_aligned: bool = False,
        use_sppf: bool = False,
        use_bifpn_skips: bool = False,
        use_geom_centerness: bool = False,
        use_coord_attn: bool = False,
        use_residual_tower: bool = False,
        use_strip_conv: bool = False,
        use_rfb: bool = False,
        use_dilated_context: bool = False,
        use_scale_aware: bool = False,
        use_level_scales: bool = False,
        use_struct_context: bool = False,
        use_dense_head: bool = False,
        use_ctr_modulation: bool = False,
        use_cross_task_highway: bool = False,
        scale_gated_highway: bool = False,
        use_aniso_refine: bool = False,
        use_hierarchical_dense: bool = False,
        scale_gated_hierarchical: bool = False,
        use_aniso_scale: bool = False,
        use_res_upsample: bool = False,
        use_dfl: bool = False,
        reg_max: int = 16,
        use_c2_bridge: bool = False,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.backbone_type = backbone_type
        self.fpn_channels = fpn_channels
        self.head_convs = head_convs
        self.strides = FPN_STRIDES
        self.use_deformable = use_deformable
        self.use_pafpn = use_pafpn
        self.use_task_aligned = use_task_aligned
        self.use_sppf = use_sppf
        self.use_bifpn_skips = use_bifpn_skips
        self.use_geom_centerness = use_geom_centerness
        self.use_coord_attn = use_coord_attn
        self.use_residual_tower = use_residual_tower
        self.use_strip_conv = use_strip_conv
        self.use_rfb = use_rfb
        self.use_dilated_context = use_dilated_context
        self.use_scale_aware = use_scale_aware
        self.use_level_scales = use_level_scales
        self.use_struct_context = use_struct_context
        self.use_dense_head = use_dense_head
        self.use_ctr_modulation = use_ctr_modulation
        self.use_cross_task_highway = use_cross_task_highway
        self.scale_gated_highway = scale_gated_highway
        self.use_aniso_refine = use_aniso_refine
        self.use_hierarchical_dense = use_hierarchical_dense
        self.scale_gated_hierarchical = scale_gated_hierarchical
        self.use_aniso_scale = use_aniso_scale
        self.use_res_upsample = use_res_upsample
        self.use_dfl = use_dfl
        self.reg_max = reg_max
        self.use_c2_bridge = use_c2_bridge
        
        # Backbone
        self.backbone = build_backbone(
            backbone_type=backbone_type,
            pretrained=pretrained_backbone,
            pretrained_source=pretrained_source,
            freeze_stages=freeze_backbone_stages,
        )
        
        # FPN: C3-C5 → P3-P7 (with optional bottom-up PANet pathway and C2 bridge)
        backbone_channels = self.backbone.get_out_channels()
        c2_channels = getattr(self.backbone, 'OUT_CHANNELS', {}).get('C2', 256)
        self.fpn = FPN(
            in_channels_list=backbone_channels,
            out_channels=fpn_channels,
            extra_levels=2,
            use_pafpn=use_pafpn,
            use_sppf=use_sppf,
            use_bifpn_skips=use_bifpn_skips,
            use_res_upsample=use_res_upsample,
            use_c2_bridge=use_c2_bridge,
            c2_in_channels=c2_channels,
        )
        
        num_levels = self.fpn.get_num_levels()
        
        # Attention: CBAM, Coordinate Attention, Structural Context, etc.
        self.attention = MultiScaleAttention(
            channels=fpn_channels,
            num_levels=num_levels,
            use_coord_attn=use_coord_attn,
            use_strip_conv=use_strip_conv,
            use_dilated_context=use_dilated_context,
            use_scale_aware=use_scale_aware,
            use_struct_context=use_struct_context,
        )
        
        # Detection Head: FCOS-style
        self.head = FCOSHead(
            in_channels=fpn_channels,
            num_classes=num_classes,
            num_convs=head_convs,
            num_levels=num_levels,
            use_deformable=use_deformable,
            use_task_aligned=use_task_aligned,
            use_geom_centerness=use_geom_centerness,
            use_residual_tower=use_residual_tower,
            use_rfb=use_rfb,
            use_level_scales=use_level_scales,
            use_dense_head=use_dense_head,
            use_ctr_modulation=use_ctr_modulation,
            use_cross_task_highway=use_cross_task_highway,
            scale_gated_highway=scale_gated_highway,
            use_aniso_refine=use_aniso_refine,
            use_hierarchical_dense=use_hierarchical_dense,
            scale_gated_hierarchical=scale_gated_hierarchical,
            use_aniso_scale=use_aniso_scale,
            use_dfl=use_dfl,
            reg_max=reg_max,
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
        centerness_power: float = None,
        nms_mode: str = "hard",
        soft_nms_sigma: float = 0.5,
        soft_nms_min_score: float = 0.001,
    ) -> list[dict[str, torch.Tensor]]:
        """
        Run inference and return post-processed detections.
        
        Args:
            images: (B, 3, H, W) normalized input images
            image_sizes: Original (H, W) per image for box clamping
            score_threshold: Minimum detection confidence
            nms_threshold: NMS IoU threshold
            max_detections: Maximum detections per image
            centerness_power: Exponent for centerness weighting (default: 0.0 for TAL, 0.25 for baseline)
            nms_mode: "hard", "soft_gaussian", or "soft_linear"
            soft_nms_sigma: Variance parameter for gaussian soft-NMS
            soft_nms_min_score: Minimum post-decay score cutoff for soft-NMS
        
        Returns:
            List of dicts per image with 'boxes', 'scores', 'labels'
        """
        self.eval()
        
        if centerness_power is None:
            centerness_power = 0.0 if getattr(self, 'use_task_aligned', False) else 0.25

        if image_sizes is None:
            image_sizes = [(images.shape[2], images.shape[3])] * images.shape[0]
        
        predictions = self.forward(images)
        
        results = postprocess_detections(
            cls_logits_list=predictions['cls_logits'],
            bbox_pred_list=predictions['bbox_pred'],
            centerness_list=predictions.get('centerness', None),
            image_sizes=image_sizes,
            strides=self.strides,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            max_detections=max_detections,
            centerness_power=centerness_power,
            nms_mode=nms_mode,
            soft_nms_sigma=soft_nms_sigma,
            soft_nms_min_score=soft_nms_min_score,
        )
        
        return results

    def fuse(self):
        """
        Fuse Conv2d and BatchNorm2d layers across the model for ultra-low latency inference.
        Eliminates 53 BatchNorm operations in the backbone with mathematically identical output.
        """
        self.eval()
        if hasattr(self.backbone, 'fuse'):
            self.backbone.fuse()
        return self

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
            'backbone_type': getattr(self, 'backbone_type', 'resnet50'),
            'fpn_channels': getattr(self, 'fpn_channels', 256),
            'head_convs': getattr(self, 'head_convs', 4),
            'use_deformable': getattr(self, 'use_deformable', False),
            'use_pafpn': getattr(self, 'use_pafpn', False),
            'use_task_aligned': getattr(self, 'use_task_aligned', False),
            'use_sppf': getattr(self, 'use_sppf', False),
            'use_bifpn_skips': getattr(self, 'use_bifpn_skips', False),
            'use_geom_centerness': getattr(self, 'use_geom_centerness', False),
            'use_coord_attn': getattr(self, 'use_coord_attn', False),
            'use_residual_tower': getattr(self, 'use_residual_tower', False),
            'use_strip_conv': getattr(self, 'use_strip_conv', False),
            'use_rfb': getattr(self, 'use_rfb', False),
            'use_dilated_context': getattr(self, 'use_dilated_context', False),
            'use_scale_aware': getattr(self, 'use_scale_aware', False),
            'use_level_scales': getattr(self, 'use_level_scales', False),
            'use_struct_context': getattr(self, 'use_struct_context', False),
            'use_dense_head': getattr(self, 'use_dense_head', False),
            'use_ctr_modulation': getattr(self, 'use_ctr_modulation', False),
            'use_aniso_refine': getattr(self, 'use_aniso_refine', False),
            'use_hierarchical_dense': getattr(self, 'use_hierarchical_dense', False),
            'scale_gated_hierarchical': getattr(self, 'scale_gated_hierarchical', False),
            'use_aniso_scale': getattr(self, 'use_aniso_scale', False),
            'use_res_upsample': getattr(self, 'use_res_upsample', False),
            'use_dfl': getattr(self, 'use_dfl', False),
            'reg_max': getattr(self, 'reg_max', 16),
            'use_c2_bridge': getattr(self, 'use_c2_bridge', False),
            'epoch': epoch,
            'metrics': metrics or {},
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
    
    @classmethod
    def load_checkpoint(cls, path: str, device: str = 'cpu', num_classes: int = 20, backbone_type: str = None):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        
        nc = checkpoint.get('num_classes', num_classes)
        has_convnext = any('stage0_1' in k for k in checkpoint['model_state_dict'].keys())
        default_bb = 'convnext_tiny' if has_convnext else 'resnet50'
        bb_type = backbone_type or checkpoint.get('backbone_type', default_bb)
        has_deform = any('offset' in k for k in checkpoint['model_state_dict'].keys())
        use_deform = checkpoint.get('use_deformable', has_deform)
        has_pafpn = any('pafpn' in k or 'downsample_convs' in k for k in checkpoint['model_state_dict'].keys())
        use_pafpn = checkpoint.get('use_pafpn', has_pafpn)
        has_tal = any('gate_cls' in k for k in checkpoint['model_state_dict'].keys())
        use_tal = checkpoint.get('use_task_aligned', has_tal)
        has_sppf = any('sppf' in k for k in checkpoint['model_state_dict'].keys())
        use_sppf = checkpoint.get('use_sppf', has_sppf)
        has_bifpn_skips = any('bifpn_betas' in k for k in checkpoint['model_state_dict'].keys())
        use_bifpn_skips = checkpoint.get('use_bifpn_skips', has_bifpn_skips)
        has_geom_ctr = any('ctr_adapter' in k or 'alpha_ctr' in k for k in checkpoint['model_state_dict'].keys())
        use_geom_ctr = checkpoint.get('use_geom_centerness', has_geom_ctr)
        has_coord_attn = any('coord_attn_modules' in k for k in checkpoint['model_state_dict'].keys())
        use_coord_attn = checkpoint.get('use_coord_attn', has_coord_attn)
        has_res_tower = any('res_scale_cls' in k for k in checkpoint['model_state_dict'].keys())
        use_res_tower = checkpoint.get('use_residual_tower', has_res_tower)
        has_strip_conv = any('strip_conv_modules' in k for k in checkpoint['model_state_dict'].keys())
        use_strip_conv = checkpoint.get('use_strip_conv', has_strip_conv)
        has_rfb = any('rfb' in k for k in checkpoint['model_state_dict'].keys())
        use_rfb = checkpoint.get('use_rfb', has_rfb)
        has_dilated = any('dilated_context_modules' in k for k in checkpoint['model_state_dict'].keys())
        use_dilated = checkpoint.get('use_dilated_context', has_dilated)
        has_scale_aware = any('scale_aware' in k for k in checkpoint['model_state_dict'].keys())
        use_scale_aware = checkpoint.get('use_scale_aware', has_scale_aware)
        has_level_scales = any('cls_scales' in k for k in checkpoint['model_state_dict'].keys())
        use_level_scales = checkpoint.get('use_level_scales', has_level_scales)
        has_struct_context = any('struct_context_modules' in k for k in checkpoint['model_state_dict'].keys())
        use_struct_context = checkpoint.get('use_struct_context', has_struct_context)
        has_dense_head = any('dense_cls_highway' in k for k in checkpoint['model_state_dict'].keys())
        use_dense_head = checkpoint.get('use_dense_head', has_dense_head)
        has_ctr_mod = any('ctr_modulator' in k for k in checkpoint['model_state_dict'].keys())
        use_ctr_modulation = checkpoint.get('use_ctr_modulation', has_ctr_mod)
        has_cross_task = any('cross_task_highway' in k for k in checkpoint['model_state_dict'].keys())
        use_cross_task_highway = checkpoint.get('use_cross_task_highway', has_cross_task)
        scale_gated_highway = checkpoint.get('scale_gated_highway', False)
        has_aniso = any('aniso_refine' in k for k in checkpoint['model_state_dict'].keys())
        use_aniso_refine = checkpoint.get('use_aniso_refine', has_aniso)
        has_hier = any('proj_early' in k for k in checkpoint['model_state_dict'].keys())
        use_hierarchical_dense = checkpoint.get('use_hierarchical_dense', has_hier)
        scale_gated_hierarchical = checkpoint.get('scale_gated_hierarchical', False)
        has_aniso_scale = any('delta_scale' in k for k in checkpoint['model_state_dict'].keys())
        use_aniso_scale = checkpoint.get('use_aniso_scale', has_aniso_scale)
        has_res_up = any('upsample_alphas' in k for k in checkpoint['model_state_dict'].keys())
        use_res_upsample = checkpoint.get('use_res_upsample', has_res_up)
        has_dfl = any('dfl_integral' in k for k in checkpoint['model_state_dict'].keys())
        use_dfl = checkpoint.get('use_dfl', has_dfl)
        reg_max = checkpoint.get('reg_max', 16)
        has_c2_bridge = any('c2_bridge' in k for k in checkpoint['model_state_dict'].keys())
        use_c2_bridge = checkpoint.get('use_c2_bridge', has_c2_bridge)
        fpn_ch = checkpoint.get('fpn_channels', int(checkpoint['model_state_dict']['fpn.lateral_convs.0.weight'].shape[0]))
        head_convs = checkpoint.get('head_convs', 4)
        model = cls(num_classes=nc, backbone_type=bb_type, pretrained_backbone=False, fpn_channels=fpn_ch, head_convs=head_convs, use_deformable=use_deform, use_pafpn=use_pafpn, use_task_aligned=use_tal, use_sppf=use_sppf, use_bifpn_skips=use_bifpn_skips, use_geom_centerness=use_geom_ctr, use_coord_attn=use_coord_attn, use_residual_tower=use_res_tower, use_strip_conv=use_strip_conv, use_rfb=use_rfb, use_dilated_context=use_dilated, use_scale_aware=use_scale_aware, use_level_scales=use_level_scales, use_struct_context=use_struct_context, use_dense_head=use_dense_head, use_ctr_modulation=use_ctr_modulation, use_cross_task_highway=use_cross_task_highway, scale_gated_highway=scale_gated_highway, use_aniso_refine=use_aniso_refine, use_hierarchical_dense=use_hierarchical_dense, scale_gated_hierarchical=scale_gated_hierarchical, use_aniso_scale=use_aniso_scale, use_res_upsample=use_res_upsample, use_dfl=use_dfl, reg_max=reg_max, use_c2_bridge=use_c2_bridge)
        try:
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        except Exception:
            src_state = checkpoint['model_state_dict']
            dst_state = model.state_dict()
            for k, v in src_state.items():
                if k in dst_state and dst_state[k].shape == v.shape:
                    dst_state[k].copy_(v)
                elif 'cls_tower.9.' in k:
                    new_k = k.replace('cls_tower.9.', 'cls_tower.9.dcn.')
                    if new_k in dst_state and dst_state[new_k].shape == v.shape:
                        dst_state[new_k].copy_(v)
                elif 'reg_tower.9.' in k:
                    new_k = k.replace('reg_tower.9.', 'reg_tower.9.dcn.')
                    if new_k in dst_state and dst_state[new_k].shape == v.shape:
                        dst_state[new_k].copy_(v)
        model.to(device)
        
        return model, checkpoint
    
    def _prepare_for_export(self, image_size: int, fuse: bool, fp16: bool):
        """Prepare a flat-output export wrapper with optional Conv+BN fusion and FP16 cast."""
        self.eval()
        if fuse:
            self.fuse()

        class _ExportWrapper(nn.Module):
            """Flattens dict predictions into a static 15-tensor tuple (cls, bbox, centerness across P3-P7)."""
            def __init__(self, core: nn.Module):
                super().__init__()
                self.core = core

            def forward(self, images: torch.Tensor):
                preds = self.core(images)
                return (
                    tuple(preds['cls_logits'])
                    + tuple(preds['bbox_pred'])
                    + tuple(preds['centerness'])
                )

        wrapper = _ExportWrapper(self).eval()
        device = next(self.parameters()).device
        dtype = torch.float16 if fp16 else torch.float32
        if fp16:
            wrapper = wrapper.half()
        dummy = torch.randn(1, 3, image_size, image_size, device=device, dtype=dtype)
        return wrapper, dummy

    def export_torchscript(
        self,
        path: str,
        image_size: int = 576,
        fuse: bool = True,
        fp16: bool = False,
    ) -> str:
        """
        Export model as TorchScript (.pt) with optional Conv+BN fusion and FP16 precision.

        Args:
            path: Output .pt file path.
            image_size: Input square resolution (default: 576).
            fuse: Fuse Conv2d+BatchNorm2d layers before tracing (default: True).
            fp16: Cast weights and inputs to float16 for 2x smaller artifacts (default: False).
        """
        wrapper, dummy = self._prepare_for_export(image_size=image_size, fuse=fuse, fp16=fp16)
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, dummy)
        traced.save(path)
        print(f"Exported TorchScript model to {path} (fuse={fuse}, fp16={fp16})")
        return path

    def export_onnx(
        self,
        path: str,
        image_size: int = 576,
        fuse: bool = True,
        fp16: bool = False,
        opset_version: int = 17,
    ) -> str:
        """
        Export model to ONNX (.onnx) with dynamic batch axis, Conv+BN fusion, and optional FP16.

        Args:
            path: Output .onnx file path.
            image_size: Input square resolution (default: 576).
            fuse: Fuse Conv2d+BatchNorm2d layers before export (default: True).
            fp16: Cast weights and inputs to float16 (default: False).
            opset_version: ONNX opset version (default: 17).
        """
        import importlib.util
        if importlib.util.find_spec("onnx") is None:
            raise ImportError(
                "ONNX export requires the 'onnx' package. Install with: pip install onnx onnxruntime"
            )

        wrapper, dummy = self._prepare_for_export(image_size=image_size, fuse=fuse, fp16=fp16)
        levels = [f"p{i}" for i in range(3, 3 + len(self.strides))]
        output_names = (
            [f"cls_{lv}" for lv in levels]
            + [f"bbox_{lv}" for lv in levels]
            + [f"ctr_{lv}" for lv in levels]
        )
        dynamic_axes = {"images": {0: "batch"}}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}

        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy,
                path,
                input_names=["images"],
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                do_constant_folding=True,
                dynamo=False,
            )
        print(f"Exported ONNX model to {path} (opset={opset_version}, fuse={fuse}, fp16={fp16})")
        return path

    def export_onnx_int8(
        self,
        path: str,
        image_size: int = 416,
        fuse: bool = True,
        opset_version: int = 17,
    ) -> str:
        """
        Export model to dynamically quantized INT8 ONNX (.onnx) for Raspberry Pi 5 / ARM CPU deployment.
        """
        import importlib.util
        import tempfile
        if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
            raise ImportError(
                "INT8 ONNX export requires 'onnx' and 'onnxruntime'. Install with: pip install onnx onnxruntime"
            )
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization.shape_inference import quant_pre_process

        with tempfile.TemporaryDirectory() as tmpdir:
            fp32_tmp = str(Path(tmpdir) / "fp32.onnx")
            prep_tmp = str(Path(tmpdir) / "prepped.onnx")
            self.export_onnx(fp32_tmp, image_size=image_size, fuse=fuse, fp16=False, opset_version=opset_version)
            try:
                quant_pre_process(fp32_tmp, prep_tmp, skip_symbolic_shape=True)
                src_onnx = prep_tmp
            except Exception:
                src_onnx = fp32_tmp
            quantize_dynamic(
                model_input=src_onnx,
                model_output=path,
                weight_type=QuantType.QUInt8,
            )
        print(f"Exported INT8 quantized ONNX model to {path}")
        return path

    def export_coreml(
        self,
        path: str,
        image_size: int = 576,
        fuse: bool = True,
        fp16: bool = True,
    ) -> str:
        """
        Export model to Apple Neural Engine CoreML (.mlpackage) via coremltools.
        """
        import importlib.util
        import sys
        if importlib.util.find_spec("coremltools") is None:
            raise ImportError(
                "CoreML export requires 'coremltools'. Install with: pip install coremltools"
            )
        # Guard against optional broken TensorFlow/protobuf C-extension probe inside coremltools._deps
        had_tf = "tensorflow" in sys.modules
        if not had_tf:
            sys.modules["tensorflow"] = None
        try:
            import coremltools as ct
        finally:
            if not had_tf and sys.modules.get("tensorflow") is None:
                sys.modules.pop("tensorflow", None)

        # Trace in FP32 on CPU, then let coremltools lower cleanly to FP16 mlprogram for ANE
        cpu_self = self.to("cpu")
        wrapper, dummy = cpu_self._prepare_for_export(image_size=image_size, fuse=fuse, fp16=False)
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, dummy)

        precision = ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="images", shape=dummy.shape)],
            convert_to="mlprogram",
            compute_precision=precision,
            minimum_deployment_target=ct.target.macOS13,
        )
        mlmodel.save(path)
        print(f"Exported CoreML .mlpackage to {path} (fp16={fp16}, fuse={fuse})")
        return path
    
    def load_head_from_checkpoint(self, checkpoint_path: str):
        """Transfer trained neck, attention, and detection head weights from an existing checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        src_state = ckpt['model_state_dict']
        dst_state = self.state_dict()
        loaded = 0
        for k, v in src_state.items():
            if k in dst_state and dst_state[k].shape == v.shape:
                if not k.startswith('backbone.'):
                    dst_state[k].copy_(v)
                    loaded += 1
        print(f"Loaded {loaded} neck/head parameter tensors from {checkpoint_path}")

    def load_coco_pretrained_weights(self):
        """
        Transfer pre-trained detection weights from torchvision FCOS ResNet-50 FPN.
        
        Loads:
        - ResNet-50 backbone detection weights
        - FPN multi-scale feature pyramid weights
        - Regression and centerness heads
        - 20 VOC class logits mapped from matching COCO classes
        """
        import torchvision.models.detection as detection
        from config import VOC_CLASSES
        
        print("Loading torchvision COCO-pretrained FCOS ResNet-50 weights...")
        coco_fcos = detection.fcos_resnet50_fpn(weights=detection.FCOS_ResNet50_FPN_Weights.DEFAULT)
        coco_state = coco_fcos.state_dict()
        coco_cats = detection.FCOS_ResNet50_FPN_Weights.DEFAULT.meta['categories']
        
        voc_to_coco = {
            'aeroplane': 'airplane', 'bicycle': 'bicycle', 'bird': 'bird', 'boat': 'boat',
            'bottle': 'bottle', 'bus': 'bus', 'car': 'car', 'cat': 'cat',
            'chair': 'chair', 'cow': 'cow', 'diningtable': 'dining table', 'dog': 'dog',
            'horse': 'horse', 'motorbike': 'motorcycle', 'person': 'person',
            'pottedplant': 'potted plant', 'sheep': 'sheep', 'sofa': 'couch',
            'train': 'train', 'tvmonitor': 'tv',
        }
        coco_indices = [coco_cats.index(voc_to_coco[cls]) for cls in VOC_CLASSES]
        
        mstate = self.state_dict()
        loaded = 0
        
        for mk in list(mstate.keys()):
            fk = None
            if mk.startswith('backbone.stem.0.'):
                fk = mk.replace('backbone.stem.0.', 'backbone.body.conv1.')
            elif mk.startswith('backbone.stem.1.'):
                fk = mk.replace('backbone.stem.1.', 'backbone.body.bn1.')
            elif mk.startswith('backbone.layer'):
                fk = mk.replace('backbone.', 'backbone.body.')
            elif mk == 'fpn.lateral_convs.0.weight': fk = 'backbone.fpn.inner_blocks.0.0.weight'
            elif mk == 'fpn.lateral_convs.0.bias': fk = 'backbone.fpn.inner_blocks.0.0.bias'
            elif mk == 'fpn.lateral_convs.1.weight': fk = 'backbone.fpn.inner_blocks.1.0.weight'
            elif mk == 'fpn.lateral_convs.1.bias': fk = 'backbone.fpn.inner_blocks.1.0.bias'
            elif mk == 'fpn.lateral_convs.2.weight': fk = 'backbone.fpn.inner_blocks.2.0.weight'
            elif mk == 'fpn.lateral_convs.2.bias': fk = 'backbone.fpn.inner_blocks.2.0.bias'
            elif mk == 'fpn.output_convs.0.weight': fk = 'backbone.fpn.layer_blocks.0.0.weight'
            elif mk == 'fpn.output_convs.0.bias': fk = 'backbone.fpn.layer_blocks.0.0.bias'
            elif mk == 'fpn.output_convs.1.weight': fk = 'backbone.fpn.layer_blocks.1.0.weight'
            elif mk == 'fpn.output_convs.1.bias': fk = 'backbone.fpn.layer_blocks.1.0.bias'
            elif mk == 'fpn.output_convs.2.weight': fk = 'backbone.fpn.layer_blocks.2.0.weight'
            elif mk == 'fpn.output_convs.2.bias': fk = 'backbone.fpn.layer_blocks.2.0.bias'
            elif mk == 'fpn.extra_convs.1.weight': fk = 'backbone.fpn.extra_blocks.p7.weight'
            elif mk == 'fpn.extra_convs.1.bias': fk = 'backbone.fpn.extra_blocks.p7.bias'
            elif mk.startswith('head.cls_tower.'):
                fk = mk.replace('head.cls_tower.', 'head.classification_head.conv.')
            elif mk.startswith('head.reg_tower.'):
                fk = mk.replace('head.reg_tower.', 'head.regression_head.conv.')
            elif mk == 'head.bbox_pred.weight': fk = 'head.regression_head.bbox_reg.weight'
            elif mk == 'head.bbox_pred.bias': fk = 'head.regression_head.bbox_reg.bias'
            elif mk == 'head.centerness.weight': fk = 'head.regression_head.bbox_ctrness.weight'
            elif mk == 'head.centerness.bias': fk = 'head.regression_head.bbox_ctrness.bias'
            elif mk == 'head.cls_logits.weight':
                if not self.use_deformable:
                    mstate[mk] = coco_state['head.classification_head.cls_logits.weight'][coco_indices].clone()
                    loaded += 1
                continue
            elif mk == 'head.cls_logits.bias':
                if not self.use_deformable:
                    mstate[mk] = coco_state['head.classification_head.cls_logits.bias'][coco_indices].clone()
                    loaded += 1
                continue

            if fk and fk in coco_state and mstate[mk].shape == coco_state[fk].shape:
                mstate[mk] = coco_state[fk].clone()
                loaded += 1

        self.load_state_dict(mstate)
        print(f" Transferred {loaded}/{len(mstate)} tensors from COCO detection checkpoint into NovaDet.")
