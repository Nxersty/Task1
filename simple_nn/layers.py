from __future__ import annotations

import numpy as np

from simple_nn.core import Array, Module, Parameter
from simple_nn.ops import ensure_2d, glorot_uniform


class Linear(Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Linear layer dimensions must be positive.")

        self.weights = Parameter(glorot_uniform(in_features, out_features, rng=rng))
        self.bias = Parameter(np.zeros(out_features, dtype=np.float64))
        self._last_input: Array | None = None

    def forward(self, inputs: Array) -> Array:
        inputs_2d = ensure_2d("inputs", inputs)
        self._last_input = inputs_2d
        return inputs_2d @ self.weights.data + self.bias.data

    def backward(self, grad_output: Array) -> Array:
        if self._last_input is None:
            raise RuntimeError("Forward must be called before backward.")

        grad_output_2d = ensure_2d("grad_output", grad_output)
        self.weights.grad = self._last_input.T @ grad_output_2d
        self.bias.grad = grad_output_2d.sum(axis=0)
        return grad_output_2d @ self.weights.data.T

    def parameters(self) -> list[Parameter]:
        return [self.weights, self.bias]


class ReLU(Module):
    def __init__(self) -> None:
        super().__init__()
        self._mask: Array | None = None

    def forward(self, inputs: Array) -> Array:
        inputs_2d = ensure_2d("inputs", inputs)
        self._mask = (inputs_2d > 0.0).astype(np.float64)
        return np.maximum(inputs_2d, 0.0)

    def backward(self, grad_output: Array) -> Array:
        if self._mask is None:
            raise RuntimeError("Forward must be called before backward.")
        grad_output_2d = ensure_2d("grad_output", grad_output)
        return grad_output_2d * self._mask


class Sigmoid(Module):
    def __init__(self) -> None:
        super().__init__()
        self._last_output: Array | None = None

    def forward(self, inputs: Array) -> Array:
        inputs_2d = ensure_2d("inputs", inputs)
        output = 1.0 / (1.0 + np.exp(-np.clip(inputs_2d, -500.0, 500.0)))
        self._last_output = output
        return output

    def backward(self, grad_output: Array) -> Array:
        if self._last_output is None:
            raise RuntimeError("Forward must be called before backward.")
        grad_output_2d = ensure_2d("grad_output", grad_output)
        return grad_output_2d * self._last_output * (1.0 - self._last_output)


class Tanh(Module):
    def __init__(self) -> None:
        super().__init__()
        self._last_output: Array | None = None

    def forward(self, inputs: Array) -> Array:
        inputs_2d = ensure_2d("inputs", inputs)
        output = np.tanh(inputs_2d)
        self._last_output = output
        return output

    def backward(self, grad_output: Array) -> Array:
        if self._last_output is None:
            raise RuntimeError("Forward must be called before backward.")
        grad_output_2d = ensure_2d("grad_output", grad_output)
        return grad_output_2d * (1.0 - self._last_output**2)


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        super().__init__()
        self.layers = list(layers)

    def forward(self, inputs: Array) -> Array:
        output = ensure_2d("inputs", inputs)
        for layer in self.layers:
            output = layer(output)
        return output

    def backward(self, grad_output: Array) -> Array:
        grad = ensure_2d("grad_output", grad_output)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self) -> list[Parameter]:
        params: list[Parameter] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def train(self) -> "Sequential":
        self.training = True
        for layer in self.layers:
            layer.train()
        return self

    def eval(self) -> "Sequential":
        self.training = False
        for layer in self.layers:
            layer.eval()
        return self
