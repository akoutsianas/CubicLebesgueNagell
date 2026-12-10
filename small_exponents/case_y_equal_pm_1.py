r"""
The case y = +/-1 of the equation (1.1)  x^3 +/- d^k = y^n  (Section 3.3,
Lemma 3.4), for 2 <= d <= D_BOUND, d not a perfect power, k >= 1.

For y = +/-1 we have y^n = +/-1, and (1.1) becomes, after replacing x by -x
in the plus case x^3 + d^k = y^n,

    d^k = x^3 - 1      and      d^k = x^3 + 1 .

The solutions are printed as triples (x, d, k), sorted by x, as in Lemma 3.4.

1. d^k = x^3 - 1.  Algorithm 1 of [10]
   (:func:`utils.polynomial_not_perfect_powers_values`) proves that there is
   no solution for every d except a few (14 values for D_BOUND = 100); only
   these d are treated in step 2.  The algorithm never applies to
   d^k = x^3 + 1: its last step needs a modulus l with x^3 + 1 != 1 (mod l)
   for every x, and x = 0 gives 1.  So all the d are treated in step 2.

2. Write k = 2*lambda + k0 with k0 = 0, 1.  Multiplying d^k = x^3 +/- 1 by
   d^{3 k0} gives

       (d^{2 k0 + lambda})^2 = (d^{k0} x)^3 +/- d^{3 k0} ,

   so (X, Y) = (d^{k0} x, d^{2 k0 + lambda}) is an integral point of the
   Mordell curve  (3.8)  Y^2 = X^3 +/- d^{3 k0}.  For k0 = 0 the curves
   Y^2 = X^3 +/- 1 do not depend on d: since d is not a perfect power,
   |Y| = d^lambda (lambda >= 1, as k >= 1) determines d and lambda.  For
   k0 = 1 we keep the points with d | X and |Y| = d^{lambda + 2},
   lambda >= 0.

The Mordell-Weil bases are computed with :func:`utils.mordell_weil_basis`;
Sage's default (mwrank) fails for Y^2 = X^3 + 61^3.  The curves whose
integral points cannot be computed are listed at the end.

Usage (from any directory):

    sage -python small_exponents/case_y_equal_pm_1.py
"""

import os
import sys
import time

from sage.all import EllipticCurve, ZZ, polygen

# The root of the repository, for ``config`` and the package ``small_exponents``
# when this file is run as a script.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import D_BOUND
from small_exponents.utils import mordell_weil_basis, polynomial_not_perfect_powers_values

# Algorithm 1 of [10] uses as moduli s the primes below ALGORITHM_1_S_BOUND
# that do not divide d (and the default bound 1000 for the moduli l).
ALGORITHM_1_S_BOUND = 100


def _equation(sign):
    r"""The equation  d^k = x^3 + sign  as a string."""
    return f"d^k = x^3 {'+' if sign == 1 else '-'} 1"


def algorithm_1_exceptions(ds):
    r"""
    The values d in ``ds`` for which Algorithm 1 of [10] does not prove that
    d^k = x^3 - 1 has no solution with k >= 1.
    """
    x = polygen(ZZ, "x")
    return [d for d in ds
            if not polynomial_not_perfect_powers_values(x**3 - 1, d, S_bound=ALGORITHM_1_S_BOUND)]


def _integral_points(E, failures):
    r"""
    The integral points of ``E`` (up to sign), or ``None`` if they cannot be
    computed; a failure is added to the list ``failures``.
    """
    try:
        basis, _ = mordell_weil_basis(E)
        return E.integral_points(mw_base=basis)
    except Exception as exc:
        failures.append(f"{E}: {str(exc).splitlines()[0]}")
        return None


def solve(sign, ds, failures):
    r"""
    The solutions (x, d, k) of d^k = x^3 + sign (``sign = +1`` or ``-1``) with
    d in ``ds`` and k >= 1, from the integral points of (3.8)
    Y^2 = X^3 + sign*d^{3 k0}, k = 2*lambda + k0 (see the module docstring).
    The curves whose integral points cannot be computed are added to
    ``failures``.
    """
    ds = set(ds)
    sols = []

    # k0 = 0: (X, Y) = (x, d^lambda) on Y^2 = X^3 + sign, lambda >= 1.
    for P in _integral_points(EllipticCurve([0, sign]), failures) or []:
        X, Y = ZZ(P[0]), ZZ(P[1]).abs()
        if Y > 1:
            d, lam = Y.perfect_power()      # d is not a perfect power
            if d in ds:
                sols.append((X, d, 2 * lam))

    # k0 = 1: (X, Y) = (d*x, d^(lambda + 2)) on Y^2 = X^3 + sign*d^3, lambda >= 0.
    for d in sorted(ds):
        for P in _integral_points(EllipticCurve([0, sign * d**3]), failures) or []:
            X, Y = ZZ(P[0]), ZZ(P[1]).abs()
            if Y == 0 or X % d != 0:
                continue
            lam = Y.exact_log(d) - 2
            if lam >= 0 and d ** (lam + 2) == Y:
                sols.append((X // d, d, 2 * lam + 1))

    for x, d, k in sols:
        assert d**k == x**3 + sign, (x, d, k)
    return sorted(set(sols))


def main():
    r"""
    Solve d^k = x^3 - 1 and d^k = x^3 + 1 for 2 <= d <= D_BOUND, d not a
    perfect power, k >= 1, and print the solutions (x, d, k) of Lemma 3.4.
    Return a dictionary ``sign -> solutions`` for d^k = x^3 + sign.
    """
    t0 = time.perf_counter()
    ds = [d for d in range(2, D_BOUND + 1) if not ZZ(d).is_perfect_power()]
    failures = []
    results = {}

    exceptions = algorithm_1_exceptions(ds)
    print(f"{_equation(-1)}: Algorithm 1 of [10] proves that there is no solution for "
          f"{len(ds) - len(exceptions)} of the {len(ds)} values of d; it fails for d = {exceptions}")
    for sign, candidates in ((-1, exceptions), (+1, ds)):
        results[sign] = solve(sign, candidates, failures)
        print(f"{_equation(sign)}: solutions (x, d, k) = {results[sign]}")

    if failures:
        print(f"Integral points not computed for {len(failures)} curve(s); "
              f"the solutions above may be incomplete:")
        for f in failures:
            print(f"    {f}")
    else:
        print("Integral points computed for all curves.")
    print(f"Real time: {time.perf_counter() - t0:.2f} s")
    return results


if __name__ == "__main__":
    main()

