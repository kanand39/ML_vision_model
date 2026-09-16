"""
NovaDet DataLoader factory.

Creates optimized DataLoaders for training and evaluation
with custom collate function for variable-size targets.
"""

import torch
from torch.utils.data import DataLoader

from .voc_dataset import VOCDataset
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
) -> DataLoader:
    """
    Create training DataLoader.
    
    Args:
        image_size: Target image size
        batch_size: Batch size
        num_workers: Number of data loading workers
        data_dir: Override data directory
    """
    transform = get_train_transform(image_size)
    
    kwargs = {'transform': transform}
    if data_dir:
        kwargs['root'] = data_dir
    
    dataset = VOCDataset(
        image_set='train',
        download=True,
        **kwargs,
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate,
        drop_last=True,
        pin_memory=False,  # MPS doesn't benefit from pin_memory
        persistent_workers=num_workers > 0,
    )


def create_val_dataloader(
    image_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 2,
    data_dir: str = None,
) -> DataLoader:
    """
    Create validation DataLoader.
    
    Args:
        image_size: Target image size
        batch_size: Batch size (can be larger since no augmentation)
        num_workers: Number of data loading workers
        data_dir: Override data directory
    """
    transform = get_val_transform(image_size)
    
    kwargs = {'transform': transform}
    if data_dir:
        kwargs['root'] = data_dir
    
    dataset = VOCDataset(
        image_set='val',
        download=True,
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
