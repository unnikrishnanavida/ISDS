"""Shared stratified split helpers for Stage 1 and Stage 2."""

import numpy as np
from sklearn.model_selection import train_test_split


def make_stage1_split(labels, seed: int, test_size: float = 0.15,
                      validation_fraction: float = 0.15) -> dict[str, list[int]]:
    """Create the frozen 1,250/221/260-style split: train, validation, test."""
    labels_array = np.asarray(labels)
    indices = np.arange(len(labels_array))
    development_indices, test_indices = train_test_split(
        indices, test_size=test_size, random_state=seed,
        stratify=labels_array)
    train_indices, validation_indices = train_test_split(
        development_indices, test_size=validation_fraction,
        random_state=seed, stratify=labels_array[development_indices])
    return {
        "train": train_indices.tolist(),
        "validation": validation_indices.tolist(),
        "test": test_indices.tolist(),
    }
