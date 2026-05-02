from __future__ import annotations
import random
from typing import Iterable, Optional, Sequence, Tuple, Union
import numpy as np
import numpy.typing as npt
from numpy import array, float64
from typing_extensions import TypeAlias
from .operators import prod

MAX_DIMS = 32


class IndexingError(RuntimeError):
    "Exception raised for indexing errors."
    pass


Storage: TypeAlias = npt.NDArray[np.float64]
OutIndex: TypeAlias = npt.NDArray[np.int32]
Index: TypeAlias = npt.NDArray[np.int32]
Shape: TypeAlias = npt.NDArray[np.int32]
Strides: TypeAlias = npt.NDArray[np.int32]

UserIndex: TypeAlias = Sequence[int]
UserShape: TypeAlias = Sequence[int]
UserStrides: TypeAlias = Sequence[int]


def shape_broadcast(shape_a: UserShape, shape_b: UserShape) -> UserShape:
    """
    Compute the broadcast output shape for two shapes.

    Rules (same as NumPy):
    1. Right-align both shapes, padding the shorter one with leading 1s.
    2. For each aligned pair of dimensions:
       - If equal → keep that value.
       - If one is 1 → use the other.
       - Otherwise → raise IndexingError (incompatible dimensions).

    Examples:
        shape_broadcast((1,), (5, 5))              -> (5, 5)
        shape_broadcast((5, 1, 5, 1), (1, 5, 1, 5)) -> (5, 5, 5, 5)
    """
    len_a, len_b = len(shape_a), len(shape_b)
    max_len = max(len_a, len_b)
    padded_a = (1,) * (max_len - len_a) + tuple(shape_a)
    padded_b = (1,) * (max_len - len_b) + tuple(shape_b)

    result = []
    for a, b in zip(padded_a, padded_b):
        if a == b:
            result.append(a)
        elif a == 1:
            result.append(b)
        elif b == 1:
            result.append(a)
        else:
            raise IndexingError(f"Broadcast failure: dimension {a} vs {b}")
    return tuple(result)


def strides_from_shape(shape: UserShape) -> UserStrides:
    """Compute row-major (C-contiguous) strides from a shape.

    For shape (d0, d1, d2): strides = (d1*d2, d2, 1)
    """
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def index_to_position(index: Index, strides: Strides) -> int:
    """
    Convert a multidimensional tensor index into a single-dimensional
    position in storage based on strides.

    Args:
        index: index tuple of ints (as numpy array)
        strides: tensor strides (as numpy array)

    Returns:
        Position in storage
    """
    # TODO: Implement for Task 2.1
    # Hint: The position is the dot product of index and strides
    # Example: index=[1, 2], strides=[4, 1] -> position = 1*4 + 2*1 = 6
    position = np.dot(index[:len(strides)], strides)
    return int(position)


def to_index(ordinal: int, shape: Shape, out_index: OutIndex) -> None:
    """
    Convert an ordinal (flat position 0...size-1) to a multi-dimensional
    index in the given shape.

    This is the inverse mapping: given position in enumeration order,
    produce the corresponding index.

    Args:
        ordinal: ordinal position to convert
        shape: tensor shape
        out_index: output array to fill with index values

    Returns:
        None (modifies out_index in place)
    """
    # TODO: Implement for Task 2.1
    # Hint: Work from the last dimension to the first
    # Use modulo and integer division
    # Example: ordinal=5, shape=(2,3) -> out_index=[1, 2]
    #   5 % 3 = 2 (last index)
    #   5 // 3 = 1 (remaining ordinal for next dimension)

    cur_ord = ordinal
    for i in range(len(shape) - 1, -1, -1):
        out_index[i] = cur_ord % shape[i]  # Q3: What operation gives the index for dimension i?
        cur_ord = cur_ord // shape[i]       # Q4: How do you get the remaining ordinal?


class TensorData:
    _storage: Storage
    _strides: Strides
    _shape: Shape
    strides: UserStrides
    shape: UserShape
    dims: int

    def __init__(
        self,
        storage: Union[Sequence[float], Storage],
        shape: UserShape,
        strides: Optional[UserStrides] = None,
    ):
        if isinstance(storage, np.ndarray):
            self._storage = storage
        else:
            self._storage = array(storage, dtype=float64)

        if strides is None:
            strides = strides_from_shape(shape)

        assert isinstance(strides, tuple), "Strides must be tuple"
        assert isinstance(shape, tuple), "Shape must be tuple"
        if len(strides) != len(shape):
            raise IndexingError(f"Len of strides {strides} must match {shape}.")

        self._strides = array(strides)
        self._shape = array(shape)
        self.strides = strides
        self.dims = len(strides)
        self.size = int(prod(shape))
        self.shape = shape
        assert len(self._storage) == self.size

    def to_cuda_(self) -> None:  # pragma: no cover
        if not numba.cuda.is_cuda_array(self._storage):
            self._storage = numba.cuda.to_device(self._storage)

    def is_contiguous(self) -> bool:
        """
        Check that the layout is contiguous, i.e. outer dimensions have bigger strides than inner dimensions.

        Returns:
            bool : True if contiguous
        """
        last = 1e9
        for stride in self._strides:
            if stride > last:
                return False
            last = stride
        return True

    @staticmethod
    def shape_broadcast(shape_a: UserShape, shape_b: UserShape) -> UserShape:
        return shape_broadcast(shape_a, shape_b)

    def index(self, index: Union[int, UserIndex]) -> int:
        if isinstance(index, int):
            aindex: Index = array([index])
        if isinstance(index, tuple):
            aindex = array(index)

        # Pretend 0-dim shape is 1-dim shape of singleton
        shape = self.shape
        if len(shape) == 0 and len(aindex) != 0:
            shape = (1,)

        # Check for errors
        if aindex.shape[0] != len(self.shape):
            raise IndexingError(f"Index {aindex} must be size of {self.shape}.")
        for i, ind in enumerate(aindex):
            if ind >= self.shape[i]:
                raise IndexingError(f"Index {aindex} out of range {self.shape}.")
            if ind < 0:
                raise IndexingError(f"Negative indexing for {aindex} not supported.")

        # Call fast indexing.
        return index_to_position(array(index), self._strides)

    def indices(self) -> Iterable[UserIndex]:
        lshape: Shape = array(self.shape)
        out_index: Index = array(self.shape)
        for i in range(self.size):
            to_index(i, lshape, out_index)
            yield tuple(out_index)

    def sample(self) -> UserIndex:
        return tuple((random.randint(0, s - 1) for s in self.shape))

    def get(self, key: UserIndex) -> float:
        x: float = self._storage[self.index(key)]
        return x

    def set(self, key: UserIndex, val: float) -> None:
        self._storage[self.index(key)] = val

    def tuple(self) -> Tuple[Storage, Shape, Strides]:
        return (self._storage, self._shape, self._strides)

    def permute(self, *order: int) -> TensorData:
        """
        Permute the dimensions of the tensor.

        Args:
            *order: a permutation of the dimensions

        Returns:
            New TensorData with the same storage and a new dimension order.
        """
        assert list(sorted(order)) == list(range(len(self.shape))), \
            f"Must give a position to each dimension. Shape: {self.shape} Order: {order}"

        # TODO: Implement for Task 2.1
        # Hint: Reorder both shape and strides according to order
        # The storage stays the same - only the view changes

        new_shape = tuple(self.shape[o] for o in order)   # Q5: Reorder shape by order
        new_strides = tuple(self.strides[o] for o in order) # Q6: Reorder strides by order

        return TensorData(self._storage, new_shape, new_strides)
    
    def to_string(self) -> str:
        s = ""
        for index in self.indices():
            l = ""
            for i in range(len(index) - 1, -1, -1):
                if index[i] == 0:
                    l = "\n%s[" % ("\t" * i) + l
                else:
                    break
            s += l
            v = self.get(index)
            s += f"{v:3.2f}"
            l = ""
            for i in range(len(index) - 1, -1, -1):
                if index[i] == self.shape[i] - 1:
                    l += "]"
                else:
                    break
            if l:
                s += l
            else:
                s += " "
        return s


def shape_broadcast(shape1: UserShape, shape2: UserShape) -> UserShape:
    """
    Broadcast two shapes to create a new union shape.

    Args:
        shape1: first shape
        shape2: second shape

    Returns:
        broadcasted shape

    Raises:
        IndexingError: if shapes cannot broadcast
    """
    # TODO: Implement for Task 2.2
    # Hint: Work from the right side of both shapes
    # At each position, take the max of the two dimensions
    # But raise an error if neither is 1 and they differ

    result = []
    len1, len2 = len(shape1), len(shape2)
    max_len = max(len1, len2)

    for i in range(max_len):
        # Get dimension from each shape (or 1 if beyond the shape)
        d1 = shape1[len1 - 1 - i] if i < len1 else 1  # Q1: Default value?
        d2 = shape2[len2 - 1 - i] if i < len2 else 1  # Q2: Default value?

        if d1 == d2:
            result.append(d1)  # Q3: Both equal
        elif d1 == 1:
            result.append(d2)  # Q4: d1 is 1, so stretch to d2
        elif d2 == 1:
            result.append(d1)  # Q5: d2 is 1, so stretch to d1
        else:
            raise IndexingError(f"Cannot broadcast shapes {shape1} and {shape2}")

    return tuple(reversed(result))


def broadcast_index(
    big_index: Index,
    big_shape: Shape,
    shape: Shape,
    out_index: OutIndex
) -> None:
    """
    Convert a big_index into big_shape to a smaller out_index into shape
    following broadcasting rules.

    If the shape dimension is 1, the index for that dimension should be 0.
    If the shape has fewer dimensions, ignore leading dimensions of big_index.

    Args:
        big_index: multidimensional index of bigger tensor
        big_shape: shape of bigger tensor
        shape: shape of smaller tensor
        out_index: output array to fill

    Returns:
        None (modifies out_index in place)
    """
    # TODO: Implement for Task 2.2
    # Hint: Align dimensions from the right
    # For each dimension in shape:
    #   - If shape[i] == 1, out_index[i] = 0 (broadcast dimension)
    #   - Otherwise, out_index[i] = big_index[corresponding position]

    offset = len(big_shape) - len(shape)

    for i in range(len(shape)):
        if shape[i] == 1:
            out_index[i] =  0  # Q6: Broadcast dimension
        else:
            out_index[i] = big_index[i + offset]  # Q7: Copy from big_index

def strides_from_shape(shape: UserShape) -> UserStrides:
    layout = [1]
    offset = 1
    for s in reversed(shape):
        layout.append(s * offset)
        offset = s * offset
    return tuple(reversed(layout[:-1]))

