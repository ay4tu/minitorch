import math
from minitorch.autodiff import central_difference

def exp_func(x):
    return math.exp(x)

# True derivative of e^x at x=1 is e^1 ≈ 2.718
true_derivative = math.e

for eps in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
    approx = central_difference(exp_func, 1.0, epsilon=eps)
    error = abs(approx - true_derivative)
    print(f"epsilon={eps:.0e}: approx={approx:.10f}, error={error:.2e}")
