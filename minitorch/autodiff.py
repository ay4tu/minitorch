"""
Automatic differentiation utilities for MiniTorch.
"""

from typing import Callable, List, Tuple, Any, Set
from dataclasses import dataclass
from typing import Optional, Sequence



def central_difference(f: Callable[..., float], *vals: float, arg: int = 0, epsilon: float = 1e-6) -> float:
    """
    Compute numerical derivative of f with respect to argument `arg`.

    Uses central difference: (f(x+h) - f(x-h)) / (2h)

    Args:
        f: Function to differentiate
        *vals: Input values to f
        arg: Which argument to differentiate with respect to (0-indexed)
        epsilon: Step size for numerical differentiation

    Returns:
        Approximate derivative

    Example:
        >>> def mul(x, y): return x * y
        >>> central_difference(mul, 3, 4, arg=0)  # df/dx at (3,4)
        4.0
        >>> central_difference(mul, 3, 4, arg=1)  # df/dy at (3,4)
        3.0
    """
    vals_list = list(vals)

    # Create vals with arg incremented by epsilon
    vals_plus = vals_list.copy()
    vals_plus[arg] = vals_plus[arg] + epsilon  # Q1: Add what?

    # Create vals with arg decremented by epsilon
    vals_minus = vals_list.copy()
    vals_minus[arg] = vals_minus[arg] - epsilon  # Q2: Subtract what?

    # Compute central difference
    f_plus = f(*vals_plus)
    f_minus = f(*vals_minus)

    return (f_plus - f_minus) / (2 * epsilon)  # Q3: Divide by what?


@dataclass
class Context:
    """
    Context class is used by `Function` to store information during the forward pass.
    """

    no_grad: bool = False
    saved_values: Tuple[Any, ...] = ()

    def save_for_backward(self, *values: Any) -> None:
        "Store the given `values` if they need to be used during backpropagation."
        if self.no_grad:
            return
        self.saved_values = values

    @property
    def saved_tensors(self) -> Tuple[Any, ...]:
        return self.saved_values


@dataclass
class Variable:
    """
    A node in the computation graph.

    Attributes:
        history: Record of the operation that created this variable
        derivative: Accumulated gradient (set during backward pass)
        name: Optional name for debugging
    """
    history: Optional["History"] = None
    derivative: Optional[float] = None
    name: Optional[str] = None

    def is_leaf(self) -> bool:
        """A leaf variable has no history (was not created by an operation)."""
        return self.history is None

    def is_constant(self) -> bool:
        """A constant has no history and will not receive gradients."""
        return self.history is None

    def requires_grad_(self, requires_grad: bool = True) -> "Variable":
        """Set whether this variable should track gradients."""
        if requires_grad:
            self.history = History()
        else:
            self.history = None
        return self


@dataclass
class History:
    """
    Records the operation that created a variable.

    Attributes:
        last_fn: The function class that created this variable
        ctx: Context object storing values needed for backward
        inputs: The input variables to the operation
    """
    last_fn: Optional[type] = None
    ctx: Optional["Context"] = None
    inputs: Sequence["Variable"] = ()



def topological_sort(variable: Variable) -> List[Variable]:
    """
    Return variables in topological order (children before parents).

    For backpropagation, a variable must be processed AFTER all
    variables that depend on it have been processed.

    Args:
        variable: The output variable (e.g., loss)

    Returns:
        List of variables in topological order
    """
    order: List[Variable] = []
    visited: Set[int] = set()

    def visit(var: Variable) -> None:
        # Use id() to handle variables that might compare equal
        var_id = id(var)

        if var_id in visited:
            return
        visited.add(var_id)

        # Visit children first (variables this one depends on)
        if var.history is not None and var.history.inputs:
            for input_var in var.history.inputs:  # Q1: Access what?
                visit(input_var)

        # Add this variable AFTER its children
        order.append(var)  # Q2: Append what?

    visit(variable)
    return order


def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    Run backpropagation starting from variable.

    Computes gradients for all leaf variables in the computation graph.

    Args:
        variable: Output variable to differentiate (e.g., loss)
        deriv: Gradient of variable
    """
    sorted_vars = topological_sort(variable)
    sorted_vars = list(reversed(sorted_vars))

    # Track gradients by variable id to avoid attribute pollution
    grad_map: dict = {id(variable): deriv}

    for var in sorted_vars:
        var_grad = grad_map.get(id(var))
        if var_grad is None:
            continue

        if var.is_leaf():
            var.accumulate_derivative(var_grad)
            continue

        history = var.history
        if history is None or history.last_fn is None:
            continue

        if hasattr(var, 'chain_rule'):
            # Tensor path: chain_rule handles broadcasting via expand
            pairs = var.chain_rule(var_grad)
        else:
            # Scalar path: call backward directly
            input_grads = history.last_fn.backward(history.ctx, var_grad)
            pairs = zip(history.inputs, input_grads)

        for input_var, grad in pairs:
            if grad is None or input_var.is_constant():
                continue
            vid = id(input_var)
            if vid in grad_map:
                grad_map[vid] = grad_map[vid] + grad
            else:
                grad_map[vid] = grad
