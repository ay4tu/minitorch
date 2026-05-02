"""
Scratch file for tensor experiments — safe to modify freely.
Run with: python experiments/tensor_experiment.py
"""

from minitorch.tensor_data import TensorData, index_to_position, to_index
import numpy as np

# Experiment 1: Verify strides
storage = [1, 2, 3, 4, 5, 6]
td = TensorData(storage, (2, 3))
print(f"Shape: {td.shape}, Strides: {td.strides}")
# Expected: Shape: (2, 3), Strides: (3, 1)

# Experiment 2: Access element [1, 2]
pos = index_to_position(np.array([1, 2]), np.array([3, 1]))
print(f"Position of [1, 2]: {pos}")
print(f"Value: {storage[pos]}")
# Expected: Position 5, Value 6

# Experiment 3: Transpose without copying
td_transposed = td.permute(1, 0)
print(f"Transposed shape: {td_transposed.shape}")
print(f"Transposed strides: {td_transposed.strides}")
# Expected: Shape (3, 2), Strides (1, 3)
