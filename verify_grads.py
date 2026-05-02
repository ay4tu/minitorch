"""
verify_grads.py — Compare MiniTorch gradients against PyTorch for 3 expressions.
Each expression must match within 1e-4 absolute tolerance.

Run with: python verify_grads.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

# ── MiniTorch imports ────────────────────────────────────────────────────────
from minitorch import tensor as mt_tensor

# ── PyTorch imports ──────────────────────────────────────────────────────────
try:
    import torch
except ImportError:
    print("ERROR: PyTorch not installed. Run: pip install torch")
    sys.exit(1)

TOLERANCE = 1e-4
passed = 0
failed = 0


def check(name: str, mt_grad, pt_grad):
    """Assert MiniTorch and PyTorch gradients match within TOLERANCE."""
    global passed, failed
    mt_arr = np.array(mt_grad).flatten()
    pt_arr = pt_grad.detach().numpy().flatten()
    max_diff = np.max(np.abs(mt_arr - pt_arr))
    status = "PASS" if max_diff <= TOLERANCE else "FAIL"
    if status == "PASS":
        passed += 1
    else:
        failed += 1
    print(f"  [{status}] {name}  max_diff={max_diff:.2e}")
    if status == "FAIL":
        print(f"         MiniTorch: {mt_arr}")
        print(f"         PyTorch:   {pt_arr}")
    assert max_diff <= TOLERANCE, f"{name}: max gradient diff {max_diff:.2e} > {TOLERANCE}"


print("=" * 60)
print("Gradient Verification: MiniTorch vs PyTorch")
print("=" * 60)

# ────────────────────────────────────────────────────────────────────────────
# Expression 1: f(x) = sigmoid(x) summed — gradient of sigmoid
# ────────────────────────────────────────────────────────────────────────────
print("\nExpression 1: f(x) = sum(sigmoid(x))  [x shape (3,)]")
data = [0.5, -1.0, 2.0]

# MiniTorch
mt_x = mt_tensor(data, requires_grad=True)
mt_out = mt_x.sigmoid().sum()
mt_out.backward()
mt_g1 = list(mt_x.grad._tensor._storage)

# PyTorch
pt_x = torch.tensor(data, dtype=torch.float64, requires_grad=True)
pt_out = pt_x.sigmoid().sum()
pt_out.backward()
pt_g1 = pt_x.grad

check("d/dx sum(sigmoid(x))", mt_g1, pt_g1)

# ────────────────────────────────────────────────────────────────────────────
# Expression 2: f(x, y) = sum(x * y + relu(x - y)) — gradient wrt x and y
# ────────────────────────────────────────────────────────────────────────────
print("\nExpression 2: f(x,y) = sum(x*y + relu(x-y))  [x,y shape (4,)]")
xdata = [1.0, -0.5, 2.0, 0.3]
ydata = [0.5,  1.0, 1.5, 0.8]

# MiniTorch
mt_x2 = mt_tensor(xdata, requires_grad=True)
mt_y2 = mt_tensor(ydata, requires_grad=True)
mt_diff = mt_x2 + mt_y2.__neg__()
mt_out2 = (mt_x2 * mt_y2 + mt_diff.relu()).sum()
mt_out2.backward()
mt_gx2 = list(mt_x2.grad._tensor._storage)
mt_gy2 = list(mt_y2.grad._tensor._storage)

# PyTorch
pt_x2 = torch.tensor(xdata, dtype=torch.float64, requires_grad=True)
pt_y2 = torch.tensor(ydata, dtype=torch.float64, requires_grad=True)
pt_out2 = (pt_x2 * pt_y2 + torch.relu(pt_x2 - pt_y2)).sum()
pt_out2.backward()

check("d/dx sum(x*y + relu(x-y))", mt_gx2, pt_x2.grad)
check("d/dy sum(x*y + relu(x-y))", mt_gy2, pt_y2.grad)

# ────────────────────────────────────────────────────────────────────────────
# Expression 3: f(x) = sum(log(exp(x) + 1)) — softplus, gradient check
# ────────────────────────────────────────────────────────────────────────────
print("\nExpression 3: f(x) = sum(log(exp(x) + 1))  [softplus, x shape (3,)]")
data3 = [-1.0, 0.0, 1.5]

# MiniTorch: log(exp(x) + 1) = log(1 + exp(x))
#   implemented as -log(sigmoid(-x)) which avoids overflow, but let's be direct:
#   exp(x-200 + 200)... use small values to avoid overflow
mt_x3 = mt_tensor(data3, requires_grad=True)
one_t = mt_tensor([1.0, 1.0, 1.0])
mt_out3 = (mt_x3.exp() + one_t).log().sum()
mt_out3.backward()
mt_g3 = list(mt_x3.grad._tensor._storage)

# PyTorch
pt_x3 = torch.tensor(data3, dtype=torch.float64, requires_grad=True)
pt_out3 = torch.log(torch.exp(pt_x3) + 1.0).sum()
pt_out3.backward()

check("d/dx sum(log(exp(x)+1))", mt_g3, pt_x3.grad)

# ────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"Results: {passed} passed, {failed} failed")
print("=" * 60)
if failed == 0:
    print("All gradients match within 1e-4 — PASS")
else:
    print("SOME GRADIENTS FAILED")
    sys.exit(1)
