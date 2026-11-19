"""
NovaDet Configuration.

Central configuration file for all hyperparameters, paths, and settings.
"""

from dataclasses import dataclass, field
from pathlib import Path


# ─── Paths ────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / ".data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
PLOTS_DIR = PROJECT_ROOT / "docs" / "plots"
BENCHMARK_FILE = PROJECT_ROOT / "benchmarks.json"
TRAINING_LOG_FILE = PROJECT_ROOT / "docs" / "training_log.md"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ─── VOC Dataset ──────────────────────────────────────────────────────────────

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
NUM_CLASSES = len(VOC_CLASSES)  # 20


# ─── Model Architecture ──────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    num_classes: int = NUM_CLASSES
    pretrained_backbone: bool = True
    fpn_channels: int = 256
    freeze_backbone_stages: int = 1
    head_num_convs: int = 4
    # FPN strides for P3-P7
    strides: list[int] = field(default_factory=lambda: [8, 16, 32, 64, 128])
    use_deformable: bool = False
    use_pafpn: bool = False
    use_task_aligned: bool = False
    use_strip_conv: bool = False
    use_rfb: bool = False
    use_dilated_context: bool = False
    use_scale_aware: bool = False
    use_level_scales: bool = False
    use_struct_context: bool = False
    use_c2_bridge: bool = False


# ─── Training ────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    # Image
    image_size: int = 512
    batch_size: int = 4
    num_workers: int = 2
    
    # Optimizer
    learning_rate: float = 1e-4
    backbone_lr_factor: float = 1.0  # Multiplier for backbone LR (e.g. 0.2 for differential LR)
    weight_decay: float = 1e-4
    momentum: float = 0.9
    
    # Scheduler
    warmup_epochs: int = 1
    max_epochs: int = 50
    cosine_min_lr: float = 1e-6
    scale_lr_factor: float = 25.0
    
    # Loss weights
    cls_weight: float = 1.0
    reg_weight: float = 2.0
    ctr_weight: float = 1.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    reg_loss_type: str = 'ciou'
    use_quality_focal: bool = False
    use_ctr_reg_weight: bool = False
    class_weights: object = None
    
    # EMA (Exponential Moving Average)
    use_ema: bool = False
    ema_decay: float = 0.995
    
    # FCOS Center Sampling radius (0.0 = full box, 1.5 = center region)
    center_sampling_radius: float = 0.0
    
    # ATSS (Adaptive Training Sample Selection)
    use_atss: bool = False
    atss_topk: int = 9
    
    # TAL (Task-Aligned Learning / TOOD sample selection)
    use_tal: bool = False
    tal_topk: int = 13
    tal_alpha: float = 1.0
    tal_beta: float = 6.0
    tal_scale_aware: bool = False
    tal_beta_small: float = 3.5
    
    # Overlap Contention Resolution ('area' or 'centerness')
    overlap_criterion: str = 'area'
    centerness_target_power: float = 0.5  # Exponent for centerness target computation (default 0.5 = sqrt)
    
    # Close-Mosaic training schedule
    close_mosaic: bool = False
    close_mosaic_ratio: float = 0.15
    
    # Multi-scale training jitter
    multiscale_training: bool = False
    
    # Training control
    time_limit_seconds: int = 300  # 5 minutes default
    gradient_clip_norm: float = 10.0
    log_interval: int = 10  # Log every N batches
    
    # Checkpointing
    checkpoint_dir: str = str(CHECKPOINT_DIR)
    save_best: bool = True
    
    # FCOS target assignment
    # Size ranges for assigning objects to FPN levels (in pixels)
    object_sizes_of_interest: list[list[int]] = field(default_factory=lambda: [
        [-1, 64],     # P3: small objects
        [64, 128],    # P4
        [128, 256],   # P5
        [256, 512],   # P6
        [512, 100000], # P7: large objects
    ])


# ─── Evaluation ──────────────────────────────────────────────────────────────

@dataclass
class EvalConfig:
    score_threshold: float = 0.05
    nms_threshold: float = 0.5
    max_detections: int = 100
    iou_thresholds: list[float] = field(default_factory=lambda: [0.5])
    batch_size: int = 8


# ─── Device ──────────────────────────────────────────────────────────────────

def get_device() -> str:
    """Get the best available device."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"
