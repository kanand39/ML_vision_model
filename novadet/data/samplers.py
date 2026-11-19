"""
NovaDet Category-Frequency Samplers.

Role in architecture: Implements LVIS-style Repeat-Factor Sampling (Gupta et al., CVPR 2019)
to oversample whole images containing rare categories without introducing synthetic box
seams or overwriting ground-truth objects.
"""

import math
from collections import defaultdict
from typing import Iterator
import torch
from torch.utils.data import Dataset, Sampler

from .voc_dataset import _get_sample_labels


class RepeatFactorSampler(Sampler[int]):
    """
    LVIS-style Repeat-Factor Sampler (RFS).

    For each category c, computes the fraction of training images f_c containing c:
        r_c = max(1.0, sqrt(threshold / f_c))
    For each image i containing categories C_i, the image-level repeat factor is:
        r_i = max_{c in C_i} r_c  (or 1.0 if image has no annotations)

    In each epoch, image i is repeated floor(r_i) times plus an additional Bernoulli
    draw with probability (r_i - floor(r_i)), then shuffled.
    """

    def __init__(
        self,
        dataset: Dataset,
        threshold: float = 0.10,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.epoch = 0

        num_images = len(self.dataset)
        if num_images == 0:
            raise ValueError("Cannot initialize RepeatFactorSampler on an empty dataset.")

        cat_image_counts: dict[int, int] = defaultdict(int)
        image_cats: list[set[int]] = []

        for idx in range(num_images):
            cats = set(_get_sample_labels(self.dataset, idx))
            image_cats.append(cats)
            for c in cats:
                cat_image_counts[c] += 1

        # Category-level repeat factors r_c
        self.category_repeat_factors: dict[int, float] = {}
        for c, count in cat_image_counts.items():
            f_c = count / float(num_images)
            self.category_repeat_factors[c] = max(1.0, math.sqrt(self.threshold / f_c))

        # Image-level repeat factors r_i
        repeat_factors = []
        for cats in image_cats:
            if not cats:
                repeat_factors.append(1.0)
            else:
                repeat_factors.append(max(self.category_repeat_factors[c] for c in cats))

        self.repeat_factors = torch.tensor(repeat_factors, dtype=torch.float32)
        self._int_part = torch.trunc(self.repeat_factors).to(torch.long)
        self._frac_part = self.repeat_factors - self._int_part.to(torch.float32)

    def _generate_epoch_indices(self) -> list[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        rand_draws = torch.rand(len(self.repeat_factors), generator=g)
        repeats = self._int_part + (rand_draws < self._frac_part).to(torch.long)

        indices = torch.repeat_interleave(
            torch.arange(len(self.repeat_factors), dtype=torch.long),
            repeats,
        )
        perm = torch.randperm(len(indices), generator=g)
        return indices[perm].tolist()

    def __iter__(self) -> Iterator[int]:
        indices = self._generate_epoch_indices()
        self.epoch += 1
        return iter(indices)

    def __len__(self) -> int:
        # Expected epoch length rounded to nearest integer
        return int(torch.sum(self._int_part).item() + round(torch.sum(self._frac_part).item()))

