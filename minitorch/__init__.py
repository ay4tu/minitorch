"""
MiniTorch: A minimal deep learning library for educational purposes.
"""

__version__ = "0.1.0"

from .autodiff import central_difference, topological_sort, backpropagate, History
from .scalar import Scalar
from .tensor_data import TensorData, IndexingError, broadcast_index, shape_broadcast
from .operators import prod
from .tensor import Tensor
from .tensor_functions import tensor, rand
from .testing import MathTestVariable, grad_check
from .tensor_ops import SimpleBackend
from .module import Module, Parameter

from .optim import SGD
