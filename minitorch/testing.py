from minitorch.datasets import simple


def assert_close(a: float, b: float, tol: float = 1e-6) -> None:
    """Assert that two floats are within tol of each other."""
    assert abs(a - b) < tol, f"Expected {a} close to {b}, difference={abs(a-b)}"


def simple_classifier(x: float, y: float) -> int:
    return 1 if x >= 0.5 else 0


if __name__ == "__main__":
    X, y_true = simple(1000)
    correct = sum(1 for (x, y), label in zip(X, y_true)
                  if simple_classifier(x, y) == label)
    print(f"Accuracy: {correct / len(X):.2%}")
