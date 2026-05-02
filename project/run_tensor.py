"""
Tensor training run on the simple dataset.
Trains a 2-layer MLP using Tensor autodiff to >85% accuracy.
Run with: python project/run_tensor.py
"""

import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from minitorch import tensor, SimpleBackend
from minitorch.optim import SGD
from minitorch.datasets import simple
from minitorch import Module, Parameter


class TensorNet(Module):
    """2-layer MLP: input(2) → hidden → output(1), trained with Tensor autodiff."""

    def __init__(self, hidden: int = 8):
        super().__init__()
        self.hidden = hidden

        # Layer 1 weights: (2 * hidden) flat, bias: (hidden,)
        self.w1 = self.add_parameter(
            "w1", tensor([random.uniform(-0.5, 0.5) for _ in range(2 * hidden)], requires_grad=True)
        )
        self.b1 = self.add_parameter(
            "b1", tensor([0.0] * hidden, requires_grad=True)
        )
        # Layer 2 weights: (hidden,), bias: (1,)
        self.w2 = self.add_parameter(
            "w2", tensor([random.uniform(-0.5, 0.5) for _ in range(hidden)], requires_grad=True)
        )
        self.b2 = self.add_parameter(
            "b2", tensor([0.0], requires_grad=True)
        )

    def forward(self, x: "Tensor") -> "Tensor":
        """
        x: shape (2,) — one data point
        Returns: shape (1,) prediction (sigmoid output)
        """
        h = self.hidden
        w1 = self.w1.value   # (2*h,)
        b1 = self.b1.value   # (h,)
        w2 = self.w2.value   # (h,)
        b2 = self.b2.value   # (1,)

        # Vectorised: treat x as (2,1), w1 as (2,h) via reshape
        # x: (2,) → (2, 1)
        x2 = x.view(2, 1)                                   # (2, 1)
        w1_mat = w1.view(2, h)                              # (2, h)
        # (2,1)*(2,h) → (2,h), sum(0) → (1,h), view(h) → (h,)
        z1 = (x2 * w1_mat).sum(0).view(h) + b1             # (h,)
        a1 = z1.relu()                                      # (h,)

        # dot(w2, a1): (h,) * (h,) → (h,), sum(0) → (1,), + b2 → (1,)
        z2 = (w2 * a1).sum(0).view(1) + b2                 # (1,)
        return z2.sigmoid()                                 # (1,)


def bce_loss(pred, label: int):
    """Binary cross-entropy for a (1,) tensor pred."""
    eps = tensor([1e-7], requires_grad=False)
    one = tensor([1.0], requires_grad=False)
    if label == 1:
        return -(pred + eps).log()
    else:
        return -(one + pred.__neg__() + eps).log()


def run(epochs: int = 500, lr: float = 0.5, n_points: int = 100, hidden: int = 8):
    random.seed(42)
    X, y = simple(n_points)

    model = TensorNet(hidden=hidden)
    opt = SGD(model.parameters(), lr=lr)

    losses = []
    print(f"{'Epoch':>6}  {'Loss':>8}  {'Accuracy':>8}")
    print("-" * 30)

    for epoch in range(1, epochs + 1):
        random.seed(epoch)
        indices = list(range(n_points))
        random.shuffle(indices)

        total_loss = None
        correct = 0

        for idx in indices:
            x0, x1 = X[idx]
            label = y[idx]

            x_t = tensor([x0, x1])
            pred = model.forward(x_t)           # (1,)
            loss = bce_loss(pred, label)         # (1,)

            total_loss = loss if total_loss is None else total_loss + loss
            if float(pred._tensor._storage[0]) >= 0.5:
                predicted = 1
            else:
                predicted = 0
            if predicted == label:
                correct += 1

        # Average loss and step
        avg_loss = total_loss * tensor([1.0 / n_points])
        opt.zero_grad()
        avg_loss.sum().backward()
        opt.step()

        loss_val = float(total_loss._tensor._storage[0]) / n_points
        acc = correct / n_points
        losses.append(loss_val)

        if epoch % 50 == 0 or epoch == 1:
            print(f"{epoch:>6}  {loss_val:>8.4f}  {acc:>7.1%}")

    # Final evaluation
    final_correct = 0
    for (x0, x1), label in zip(X, y):
        pred = model.forward(tensor([x0, x1]))
        predicted = 1 if float(pred._tensor._storage[0]) >= 0.5 else 0
        if predicted == label:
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
        plt.title(f"Tensor Training — Simple Dataset (final acc {final_acc:.1%})")
        plt.tight_layout()
        out_path = os.path.join(os.path.dirname(__file__), "tensor_loss_curve.png")
        plt.savefig(out_path)
        print(f"Loss curve saved to {out_path}")
    except ImportError:
        print("matplotlib not available — skipping plot")

    return final_acc, losses


if __name__ == "__main__":
    acc, _ = run(epochs=500, lr=0.5, n_points=100, hidden=8)
    if acc < 0.85:
        print(f"WARNING: accuracy {acc:.1%} below 85% threshold")
    else:
        print("PASS: >85% accuracy achieved")
