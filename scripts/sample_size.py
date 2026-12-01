"""How many test images to tell 90 % exact from 95 %? Prints the numbers used in results/README.md."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image2fen.eval.metrics import wilson  # noqa: E402


def smallest_n(ok, step: int = 20, limit: int = 5000) -> int:
    """Smallest multiple of `step` (90 % and 95 % of n are then whole numbers) from which ok(n) stays
    true up to `limit`."""
    best = None
    for n in range(limit // step * step, 0, -step):
        if not ok(n):
            break
        best = n
    if best is None:
        raise ValueError("limit too small")
    return best


def interval(percent: int, n: int) -> tuple[float, float]:
    return wilson(percent * n // 100, n)


low, high = 0.90, 0.95
print("one model, 95 % observed, Wilson lower bound above 90 %: n =",
      smallest_n(lambda n: interval(95, n)[0] > low))
print("one model, 90 % observed, Wilson upper bound below 95 %: n =",
      smallest_n(lambda n: interval(90, n)[1] < high))
print("two models, 90 % and 95 % observed, Wilson intervals do not overlap: n =",
      smallest_n(lambda n: interval(90, n)[1] < interval(95, n)[0]), "per model")
# Two independent samples, two-sided 5 % test, 80 % power (normal approximation, pooled variance under H0).
za, zb, mean = 1.959964, 0.841621, (low + high) / 2
n = (za * math.sqrt(2 * mean * (1 - mean)) + zb * math.sqrt(low * (1 - low) + high * (1 - high))) ** 2 / (high - low) ** 2
print("two true rates of 90 % and 95 %, independent images, 80 % power: n =", math.ceil(n), "per model")
for size in (15, 30, 40, 50, 100, 200, 500):
    # Number of right answers closest to each rate (a half is rounded up).
    cells = []
    for p in (90, 95):
        k = (2 * p * size + 100) // 200
        lo, hi = wilson(k, size)
        cells.append(f"{k}/{size} [{100 * lo:.1f}, {100 * hi:.1f}]")
    print(f"n={size:3}  near 90 %: {cells[0]}   near 95 %: {cells[1]}")
