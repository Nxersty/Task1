from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from simple_nn.core import Array


def ensure_2d(name: str, values: object) -> Array:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, but got shape {array.shape}.")
    return array


def ensure_same_shape(name: str, left: Array, right: Array) -> None:
    if left.shape != right.shape:
        raise ValueError(f"{name} requires matching shapes, but got {left.shape} and {right.shape}.")


def glorot_uniform(
    in_features: int,
    out_features: int,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    generator = rng or np.random.default_rng()
    limit = math.sqrt(6.0 / (in_features + out_features))
    return generator.uniform(-limit, limit, size=(in_features, out_features)).astype(np.float64)
