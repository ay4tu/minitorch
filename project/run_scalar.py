"""
Scalar training run on the simple dataset.
Trains a 2-layer MLP using Scalar autodiff to >85% accuracy.
Run with: python project/run_scalar.py
"""

import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from minitorch import Scalar, Module, Parameter
from minitorch.optim import SGD
from minitorch.datasets import simple
from minitorch.scalar import Scalar as S


class Linear(Module):
    def __init__(self, in_size: int, out_size: int):
        super().__init__()
        self.weights = []
        self.biases = []
        for i in range(in_size):
            row = []
            for j in range(out_size):
                s = S(random.uniform(-0.5, 0.5))
                s.requires_grad_(True)
                w = self.add_parameter(f"w_{i}_{j}", s)
                row.append(w)
            self.weights.append(row)
        for j in range(out_size):
            s = S(0.0)
            s.requires_grad_(True)
            b = self.add_parameter(f"b_{j}", s)
            self.biases.append(b)
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x):
        out = []
        for j in range(self.out_size):
            val = self.biases[j].value
            for i in range(self.in_size):
                val = val + x[i] * self.weights[i][j].value
            out.append(val)
        return out


class ScalarNet(Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.layer1 = Linear(2, hidden)
        self._modules["layer1"] = self.layer1
        self.layer2 = Linear(hidden, 1)
        self._modules["layer2"] = self.layer2

    def forward(self, x):
        h = self.layer1.forward(x)
        h = [v.relu() for v in h]
        out = self.layer2.forward(h)
        return out[0].sigmoid()


def binary_cross_entropy(pred: Scalar, label: int) -> Scalar:
    eps = 1e-7
    if label == 1:
        return -(pred + S(eps)).log()
    else:
        return -(S(1.0 + eps) + pred.__neg__()).log()


def run(epochs: int = 500, lr: float = 0.1, n_points: int = 100, hidden: int = 8):
    random.seed(42)
    X, y = simple(n_points)

    model = ScalarNet(hidden=hidden)
    opt = SGD(model.parameters(), lr=lr)

    losses = []
    print(f"{'Epoch':>6}  {'Loss':>8}  {'Accuracy':>8}")
    print("-" * 30)

    for epoch in range(1, epochs + 1):
        random.seed(epoch)
        indices = list(range(n_points))
        random.shuffle(indices)

        total_loss = S(0.0)
        correct = 0

        for idx in indices:
            x_val, y_val = X[idx], y[idx]
            x_inp = [S(x_val[0]), S(x_val[1])]

            pred = model.forward(x_inp)
            loss = binary_cross_entropy(pred, y_val)
            total_loss = total_loss + loss

            predicted = 1 if pred.data >= 0.5 else 0
            if predicted == y_val:
                correct += 1

        # Average loss for stable gradients
        avg_loss_scalar = total_loss * S(1.0 / n_points)
        opt.zero_grad()
        avg_loss_scalar.backward()
        opt.step()

        avg_loss = total_loss.data / n_points
        acc = correct / n_points
        losses.append(avg_loss)

        if epoch % 50 == 0 or epoch == 1:
            print(f"{epoch:>6}  {avg_loss:>8.4f}  {acc:>7.1%}")

    final_correct = 0
    for x_val, label in zip(X, y):
        pred = model.forward([S(x_val[0]), S(x_val[1])])
        if (pred.data >= 0.5) == (label == 1):
            final_correct += 1
    final_acc = final_correct / n_points
    print(f"\nFinal accuracy: {final_acc:.1%}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4))
        plt.plot(losses)
        plt.xlabel("Epoch")
        plt.ylabel("Avg Loss")
        plt.title(f"Scalar Training — Simple Dataset (final acc {final_acc:.1%})")
        plt.tight_layout()
        out_path = os.path.join(os.path.dirname(__file__), "scalar_loss_curve.png")
        plt.savefig(out_path)
        print(f"Loss curve saved to {out_path}")
    except ImportError:
        print("matplotlib not available — skipping loss curve plot")

    return final_acc, losses


if __name__ == "__main__":
    acc, _ = run(epochs=500, lr=0.1, n_points=100, hidden=8)
    if acc < 0.85:
        print(f"WARNING: accuracy {acc:.1%} below 85% threshold")
    else:
        print("PASS: >85% accuracy achieved")
