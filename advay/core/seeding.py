"""Deterministic seeding utilities."""

import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Set Python and NumPy RNG seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
