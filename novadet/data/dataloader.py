"""
NovaDet DataLoader factory.

Creates optimized DataLoaders for training and evaluation
with custom collate function for variable-size targets.
"""

import torch
from torch.utils.data import DataLoader, ConcatDataset

from .voc_dataset import VOCDataset, MosaicDataset
from .transforms import get_train_transform, get_val_transform


def detection_collate(batch: list) -> tuple:
    """
    Custom collate function for detection.
    
    Images are stacked into a batch tensor.
    Targets remain as a list of dicts (variable number of objects per image).
    
    Args:
        batch: List of (image, target) tuples
    
    Returns:
        (images_batch, targets_list)
    """
    images = []
    targets = []
    
    for image, target in batch:
        images.append(image)
        targets.append(target)
    
    images = torch.stack(images, dim=0)
    
    return images, targets


def create_train_dataloader(
    image_size: int = 512,
    batch_size: int = 4,
    num_workers: int = 2,
    data_dir: str = None,
    use_mosaic: bool = False,
    mosaic_prob: float = 0.5,
    use_copy_paste: bool = False,
    copy_paste_prob: float = 0.4,
    use_repeat_factor_sampler: bool = False,
    rfs_threshold: float = 0.10,
    seed: int = 42,
    dataset_split: str = "2007_train",
    teacher_cache_path: str = None,
) -> DataLoader:
    """
    Create training DataLoader.
    
    Args:
        image_size: Target image size
        batch_size: Batch size
        num_workers: Number of data loading workers
        data_dir: Override data directory
        use_mosaic: Whether to use YOLO-style 4-image Mosaic augmentation
        mosaic_prob: Probability of applying Mosaic (default: 0.5)
        use_copy_paste: Whether to inject targeted copy-paste crops of rare/lagging classes
        copy_paste_prob: Probability of applying copy-paste (default: 0.4)
        use_repeat_factor_sampler: Whether to oversample rare classes via LVIS RepeatFactorSampler
        rfs_threshold: Category frequency threshold t for RepeatFactorSampler (default: 0.10)
        seed: Random seed for sampler reproducibility
        dataset_split: '2007_train', '2007_trainval', or '0712_trainval' (standard benchmark)
    """
    transform = get_train_transform(image_size)
    
    kwargs = {'transform': transform}
    if data_dir:
        kwargs['root'] = data_dir
    if teacher_cache_path is not None:
        kwargs['teacher_cache_path'] = teacher_cache_path
        
    if dataset_split in ("07train_12trainval", "clean_0712"):
        # Clean benchmark protocol: 2007 train (2,501) + 2012 trainval (11,540) = 14,041 images
        # Leaving VOC2007 val (2,510 images) completely untouched as a clean, uncontaminated dev set
        ds07 = VOCDataset(year='2007', image_set='train', download=True, **kwargs)
        ds12 = VOCDataset(year='2012', image_set='trainval', download=True, **kwargs)
        dataset = ConcatDataset([ds07, ds12])
    elif dataset_split == "0712_trainval":
        ds07 = VOCDataset(year='2007', image_set='trainval', download=True, **kwargs)
        ds12 = VOCDataset(year='2012', image_set='trainval', download=True, **kwargs)
        dataset = ConcatDataset([ds07, ds12])
    elif dataset_split == "2007_trainval":
        dataset = VOCDataset(year='2007', image_set='trainval', download=True, **kwargs)
    else:
        dataset = VOCDataset(year='2007', image_set='train', download=True, **kwargs)

    sampler = None
    if use_repeat_factor_sampler:
        from .samplers import RepeatFactorSampler
        sampler = RepeatFactorSampler(dataset=dataset, threshold=rfs_threshold, seed=seed)
    
    if use_copy_paste:
        from .copy_paste import CopyPasteDataset
        dataset = CopyPasteDataset(
            dataset=dataset,
            paste_prob=copy_paste_prob,
            image_size=image_size,
        )

    if use_mosaic:
        dataset = MosaicDataset(
            dataset=dataset,
            image_size=image_size,
            mosaic_prob=mosaic_prob,
        )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=detection_collate,
        drop_last=True,
        pin_memory=False,
        persistent_workers=num_workers > 0,
    )


def create_val_dataloader(
    image_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 2,
    data_dir: str = None,
    year: str = "2007",
    image_set: str = "val",
    keep_difficult: bool = True,
) -> DataLoader:
    """
    Create validation DataLoader.
    
    Args:
        image_size: Target image size
        batch_size: Batch size (can be larger since no augmentation)
        num_workers: Number of data loading workers
        data_dir: Override data directory
        year: VOC year ('2007' or '2012')
        image_set: 'val' or 'test'
        keep_difficult: Whether to keep difficult annotations for standard evaluation
    """
    transform = get_val_transform(image_size)
    
    kwargs = {'transform': transform}
    if data_dir:
        kwargs['root'] = data_dir
    
    dataset = VOCDataset(
        year=year,
        image_set=image_set,
        download=True,
        keep_difficult=keep_difficult,
        **kwargs,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate,
        drop_last=False,
        pin_memory=False,
        persistent_workers=num_workers > 0,
    )


def create_test_dataloader(
    image_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 2,
    data_dir: str = None,
    keep_difficult: bool = True,
) -> DataLoader:
    """
    Create official VOC2007 test set DataLoader (4,952 images).
    """
    return create_val_dataloader(
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        data_dir=data_dir,
        year="2007",
        image_set="test",
        keep_difficult=keep_difficult,
    )

