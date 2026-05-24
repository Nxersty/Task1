from __future__ import annotations

from simple_nn.core import Parameter


class SGD:
    def __init__(self, parameters: list[Parameter], learning_rate: float) -> None:
        if learning_rate <= 0.0:
            raise ValueError("Learning rate must be positive.")
        self.parameters = parameters
        self.learning_rate = learning_rate

    def step(self) -> None:
        for parameter in self.parameters:
            parameter.data -= self.learning_rate * parameter.grad

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.zero_grad()
