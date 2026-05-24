from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simple_nn import Linear, MSELoss, SGD, Sequential


def build_dataset() -> tuple[np.ndarray, np.ndarray]:
    features = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [3.0, 1.0],
            [2.0, 2.0],
            [4.0, 1.0],
        ],
        dtype=np.float64,
    )
    targets = (3.0 * features[:, [0]] - 2.0 * features[:, [1]] + 1.0).astype(np.float64)
    return features, targets


def train_linear_regression(
    epochs: int = 1500,
    learning_rate: float = 0.05,
    verbose: bool = True,
) -> tuple[Sequential, float, np.ndarray]:
    features, targets = build_dataset()
    model = Sequential(Linear(2, 1, rng=np.random.default_rng(7)))
    criterion = MSELoss()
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

        if verbose and (epoch == 1 or epoch % 150 == 0 or epoch == epochs):
            print(f"[Linear Regression] epoch={epoch:4d}, loss={last_loss:.6f}")

    predictions = model.forward(features)
    last_loss = criterion.forward(predictions, targets)
    return model, last_loss, predictions


if __name__ == "__main__":
    _, loss, predictions = train_linear_regression()
    print("\nFinal predictions:")
    for row in np.round(predictions, 4):
        print(row.tolist())
    print(f"Final loss: {loss:.8f}")
