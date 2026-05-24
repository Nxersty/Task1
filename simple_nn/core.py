from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]


def as_float_array(values: object) -> Array:
    return np.asarray(values, dtype=np.float64).copy()


@dataclass
class Parameter:
    data: Array
    grad: Array = field(init=False)

    def __post_init__(self) -> None:
        self.data = as_float_array(self.data)
        self.grad = np.zeros_like(self.data)

    def zero_grad(self) -> None:
        self.grad.fill(0.0)


class Module:
    def __init__(self) -> None:
        self.training = True

    def __call__(self, inputs: Array) -> Array:
        return self.forward(inputs)

    def forward(self, inputs: Array) -> Array:
        raise NotImplementedError

    def backward(self, grad_output: Array) -> Array:
        raise NotImplementedError

    def parameters(self) -> list[Parameter]:
        return []

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.zero_grad()

    def train(self) -> "Module":
        self.training = True
        return self

    def eval(self) -> "Module":
        self.training = False
        return self
