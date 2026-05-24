from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simple_nn import BinaryCrossEntropyLoss, Linear, SGD, Sequential, Sigmoid, Tanh


def build_dataset() -> tuple[np.ndarray, np.ndarray]:
    features = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )
    targets = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)
    return features, targets


def train_xor(
    epochs: int = 6000,
    learning_rate: float = 1.0,
    verbose: bool = True,
) -> tuple[Sequential, float, np.ndarray]:
    features, targets = build_dataset()
    generator = np.random.default_rng(21)
    model = Sequential(
        Linear(2, 4, rng=generator),
        Tanh(),
        Linear(4, 1, rng=generator),
        Sigmoid(),
    )
    criterion = BinaryCrossEntropyLoss()
    optimizer = SGD(model.parameters(), learning_rate=learning_rate)

    last_loss = 0.0
    predictions = np.empty_like(targets)

    for epoch in range(1, epochs + 1):
        predictions = model.forward(features)
        last_loss = criterion.forward(predictions, targets)

        model.zero_grad()
        gradients = criterion.backward()
        model.backward(gradients)
        optimizer.step()

        if verbose and (epoch == 1 or epoch % 600 == 0 or epoch == epochs):
            print(f"[XOR] epoch={epoch:4d}, loss={last_loss:.6f}")

    predictions = model.forward(features)
    last_loss = criterion.forward(predictions, targets)
    return model, last_loss, predictions


if __name__ == "__main__":
    _, loss, predictions = train_xor()
    print("\nFinal predictions:")
    for row in np.round(predictions, 4):
        print(row.tolist())
    print(f"Final loss: {loss:.8f}")
