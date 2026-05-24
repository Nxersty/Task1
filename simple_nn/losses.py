from __future__ import annotations

import numpy as np

from simple_nn.core import Array
from simple_nn.ops import ensure_2d, ensure_same_shape


class MSELoss:
    def __init__(self) -> None:
        self._prediction: Array | None = None
        self._target: Array | None = None

    def forward(self, prediction: Array, target: Array) -> float:
        prediction_2d = ensure_2d("prediction", prediction)
        target_2d = ensure_2d("target", target)
        ensure_same_shape("MSELoss", prediction_2d, target_2d)
        self._prediction = prediction_2d
        self._target = target_2d
        return float(np.mean((prediction_2d - target_2d) ** 2))

    def backward(self) -> Array:
        if self._prediction is None or self._target is None:
            raise RuntimeError("Forward must be called before backward.")
        return 2.0 * (self._prediction - self._target) / self._prediction.size


class BinaryCrossEntropyLoss:
    def __init__(self, epsilon: float = 1e-7) -> None:
        self.epsilon = epsilon
        self._prediction: Array | None = None
        self._target: Array | None = None

    def forward(self, prediction: Array, target: Array) -> float:
        prediction_2d = ensure_2d("prediction", prediction)
        target_2d = ensure_2d("target", target)
        ensure_same_shape("BinaryCrossEntropyLoss", prediction_2d, target_2d)
        self._prediction = np.clip(prediction_2d, self.epsilon, 1.0 - self.epsilon)
        self._target = target_2d
        loss = -(
            self._target * np.log(self._prediction)
            + (1.0 - self._target) * np.log(1.0 - self._prediction)
        )
        return float(np.mean(loss))

    def backward(self) -> Array:
        if self._prediction is None or self._target is None:
            raise RuntimeError("Forward must be called before backward.")
        return (
            (self._prediction - self._target)
            / (self._prediction * (1.0 - self._prediction) * self._prediction.size)
        )
