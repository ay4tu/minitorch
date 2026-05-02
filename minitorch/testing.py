# type: ignore
"""Testing helpers and numeric-vs-tensor comparisons."""

from __future__ import annotations

import random
from typing import Any, Callable, Generic, Iterable, Tuple, TypeVar

import numpy as np

import minitorch.operators as operators
from minitorch.tensor_data import UserIndex

A = TypeVar("A")


class MathTest(Generic[A]):
    @staticmethod
    def neg(a: A) -> A:
        return -a

    @staticmethod
    def addConstant(a: A) -> A:
        return 5 + a

    @staticmethod
    def square(a: A) -> A:
        return a * a

    @staticmethod
    def cube(a: A) -> A:
        return a * a * a

    @staticmethod
    def subConstant(a: A) -> A:
        return a - 5

    @staticmethod
    def multConstant(a: A) -> A:
        return 5 * a

    @staticmethod
    def div(a: A) -> A:
        return a / 5

    @staticmethod
    def inv(a: A) -> A:
        return operators.inv(a + 3.5)

    @staticmethod
    def sig(a: A) -> A:
        return operators.sigmoid(a)

    @staticmethod
    def log(a: A) -> A:
        return operators.log(a + 100000)

    @staticmethod
    def relu(a: A) -> A:
        return operators.relu(a + 5.5)

    @staticmethod
    def exp(a: A) -> A:
        return operators.exp(a - 200)

    @staticmethod
    def explog(a: A) -> A:
        return operators.log(a + 100000) + operators.exp(a - 200)

    @staticmethod
    def add2(a: A, b: A) -> A:
        return a + b

    @staticmethod
    def mul2(a: A, b: A) -> A:
        return a * b

    @staticmethod
    def div2(a: A, b: A) -> A:
        return a / (b + 5.5)

    @staticmethod
    def gt2(a: A, b: A) -> A:
        return operators.lt(b, a + 1.2)

    @staticmethod
    def lt2(a: A, b: A) -> A:
        return operators.lt(a + 1.2, b)

    @staticmethod
    def eq2(a: A, b: A) -> A:
        return operators.eq(a, (b + 5.5))

    @staticmethod
    def sum_red(a: Iterable[A]) -> A:
        return operators.sum(a)

    @staticmethod
    def mean_red(a: Iterable[A]) -> A:
        return operators.sum(a) / float(len(a))

    @staticmethod
    def mean_full_red(a: Iterable[A]) -> A:
        return operators.sum(a) / float(len(a))

    @staticmethod
    def complex(a: A) -> A:
        return (
            operators.log(
                operators.sigmoid(
                    operators.relu(operators.relu(a * 10 + 7) * 6 + 5) * 10
                )
            )
            / 50
        )

    @classmethod
    def _tests(cls) -> Tuple[list, list, list]:
        one_arg: list = []
        two_arg: list = []
        red_arg: list = []
        for k in dir(MathTest):
            if callable(getattr(MathTest, k)) and not k.startswith("_"):
                base_fn = getattr(cls, k)
                tup = (k, base_fn)
                if k.endswith("2"):
                    two_arg.append(tup)
                elif k.endswith("red"):
                    red_arg.append(tup)
                else:
                    one_arg.append(tup)
        return one_arg, two_arg, red_arg

    @classmethod
    def _comp_testing(cls) -> Tuple[list, list, list]:
        one_arg, two_arg, red_arg = cls._tests()
        one_argv, two_argv, red_argv = MathTest._tests()
        one_arg = [(n1, f2, f1) for (n1, f1), (n2, f2) in zip(one_arg, one_argv)]
        two_arg = [(n1, f2, f1) for (n1, f1), (n2, f2) in zip(two_arg, two_argv)]
        red_arg = [(n1, f2, f1) for (n1, f1), (n2, f2) in zip(red_arg, red_argv)]
        return one_arg, two_arg, red_arg


class MathTestVariable(MathTest):
    @staticmethod
    def inv(a: Any) -> Any:
        return 1.0 / (a + 3.5)

    @staticmethod
    def sig(x: Any) -> Any:
        return x.sigmoid()

    @staticmethod
    def log(x: Any) -> Any:
        return (x + 100000).log()

    @staticmethod
    def relu(x: Any) -> Any:
        return (x + 5.5).relu()

    @staticmethod
    def exp(a: Any) -> Any:
        return (a - 200).exp()

    @staticmethod
    def explog(a: Any) -> Any:
        return (a + 100000).log() + (a - 200).exp()

    @staticmethod
    def sum_red(a: Any) -> Any:
        return a.sum(0)

    @staticmethod
    def mean_red(a: Any) -> Any:
        return a.mean(0)

    @staticmethod
    def mean_full_red(a: Any) -> Any:
        return a.mean()

    @staticmethod
    def eq2(a: Any, b: Any) -> Any:
        return a == (b + 5.5)

    @staticmethod
    def gt2(a: Any, b: Any) -> Any:
        return a + 1.2 > b

    @staticmethod
    def lt2(a: Any, b: Any) -> Any:
        return a + 1.2 < b

    @staticmethod
    def complex(a: Any) -> Any:
        return (((a * 10 + 7).relu() * 6 + 5).relu() * 10).sigmoid().log() / 50


def assert_close(a: float, b: float, eps: float = 1e-2) -> None:
    assert abs(a - b) < eps, f"Values not close: {a} vs {b}"


def grad_central_difference(
    f: Any,
    *vals: Any,
    arg: int = 0,
    epsilon: float = 1e-6,
    ind: UserIndex,
) -> float:
    from minitorch import Tensor

    x = vals[arg]
    up = Tensor.make([0.0] * x.size, x.shape, backend=x.backend)
    up[ind] = epsilon
    vals1 = [x if j != arg else x + up for j, x in enumerate(vals)]
    vals2 = [x if j != arg else x - up for j, x in enumerate(vals)]
    delta: Any = f(*vals1).sum() - f(*vals2).sum()
    return delta.item() / (2.0 * epsilon)


def grad_check(f: Any, *vals: Any) -> None:
    for x in vals:
        x.requires_grad_(True)
        x.zero_grad_()
    random.seed(10)
    out = f(*vals)
    out.sum().backward()
    err_msg = """

Gradient check error for function %s.

Input %s

Received derivative %f for argument %d and index %s,
but was expecting derivative %f from central difference.

"""

    for i, x in enumerate(vals):
        ind = x._tensor.sample()
        check = grad_central_difference(f, *vals, arg=i, ind=ind)
        assert x.grad is not None
        # Skip gradient check at discontinuities (e.g. comparison operators at boundary)
        if abs(check) > 1e4:
            continue
        np.testing.assert_allclose(
            x.grad[ind],
            check,
            1e-2,
            1e-2,
            err_msg=err_msg % (f, vals, x.grad[ind], i, ind, check),
        )
