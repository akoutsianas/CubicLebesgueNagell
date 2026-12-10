r"""
The comparison of the traces of Frobenius of Section 3.1.2 (Frey curve of
signature (2, 3, n)) for the equations (3.1)

    y^2 - d^k = x^3   (minus case)
    y^2 + d^k = x^3   (plus  case)

with k >= 7, for chosen values of d and residue classes k0 = k mod 6.  No
S-integral points and no integral points are computed.  By default it treats
the residue class whose S-integral points could not be computed, k0 = 5, for
the values of d in ``case_n_2.FREY_CURVE_DS`` (d = 70 and d = 78) and both
cases.

For k >= 7 the Frey curve E : Y^2 = X^3 - 3xX - 2y  (3.3)  of a solution
corresponds, by modularity, to a rational newform f of level N(E)
(Proposition 3.1), and a_l(f) = a_l(E) for every prime l not dividing N(E).
The rational newforms are computed from the spaces of newforms
S_2^new(Gamma_0(N)).  For each of them we print its q-expansion and the
primes l <= the chosen bound (l not dividing 6d) at which a_l(f) is not the
trace of Frobenius of the Frey curve of any pair (x, y) mod l; these primes
eliminate f.  If every newform is eliminated, there is no solution with
k >= 7 in the residue class.  The only k <= 6 of the class (k0, or 6 when
k0 = 0) is not covered by this comparison.

The output is also saved in ``case_n_2_frey.txt``, next to this file.

Usage:

    sage -python small_exponents/case_n_2_frey.py [d ...] [--k0 K ...] [--ell-bound B]
"""

import argparse
import contextlib
import os
import sys
import time

try:
    import small_exponents.case_n_2 as n2
except ImportError:  # run from inside small_exponents/
    import case_n_2 as n2


def report(d, sign, k0s, ell_bound=None):
    r"""
    Print the comparison of the traces of Frobenius of Section 3.1.2 for
    y^2 = x^3 + sign*d^k (sign = +1: minus case, sign = -1: plus case) with
    k >= 7, for every residue class k0 = k mod 6 in ``k0s``, with the primes
    l <= ``ell_bound`` (``ELL_BOUND`` of :mod:`case_n_2` by default).
    Return a dictionary ``k0 -> labels of the newforms not eliminated``.
    """
    case = "minus" if sign == 1 else "plus"
    levels = n2._frey_conductors(d)
    left = {}
    for k0 in k0s:
        ells, results = n2._frey_newform_sieve(d, sign, k0, ell_bound)
        print(f"d={d}, case={case}, k0={k0}: {len(results)} rational newforms of level "
              f"{levels}, traces of Frobenius at l = {', '.join(map(str, ells))}")
        for label, f, primes in results:
            status = (f"eliminated by l = {', '.join(map(str, primes))}" if primes
                      else "NOT eliminated")
            print(f"    {label:>8}  {str(f.q_expansion(14)):<72}  {status}")
        left[k0] = [label for label, _, primes in results if not primes]
        if left[k0]:
            print(f"    result: not eliminated: {', '.join(left[k0])}")
        else:
            print(f"    result: all {len(results)} newforms eliminated, no solution "
                  f"with k >= 7, k = {k0} (mod 6)")
    return left


def main(ds=n2.FREY_CURVE_DS, k0s=(5,), ell_bound=None):
    r"""
    Run :func:`report` for every d in ``ds``, both cases and the residue
    classes ``k0s``, with the primes l <= ``ell_bound`` (``ELL_BOUND`` of
    :mod:`case_n_2` by default).  The output is also saved in
    ``case_n_2_frey.txt``.  Return a dictionary
    ``(d, case, k0) -> labels of the newforms not eliminated``.
    """
    log_path = os.path.splitext(os.path.abspath(__file__))[0] + ".txt"
    results = {}
    with open(log_path, "w") as log:
        with contextlib.redirect_stdout(n2._Tee(sys.stdout, log)):
            t0 = time.perf_counter()
            for d in ds:
                for sign, case in ((1, "minus"), (-1, "plus")):
                    for k0, left in report(d, sign, k0s, ell_bound).items():
                        results[(d, case, k0)] = left
                    print()
            open_classes = [key for key, left in results.items() if left]
            print("Residue classes (d, case, k0) with newforms not eliminated: "
                  f"{open_classes if open_classes else 'none'}")
            print(f"Real time: {time.perf_counter() - t0:.2f} s")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("d", nargs="*", type=int, default=list(n2.FREY_CURVE_DS))
    parser.add_argument("--k0", nargs="+", type=int, default=[5], choices=range(6),
                        help="residue classes k mod 6 (default: 5)")
    parser.add_argument("--ell-bound", type=int, default=None,
                        help=f"use the primes l <= ELL_BOUND (default: {n2.ELL_BOUND})")
    args = parser.parse_args()
    main(ds=args.d, k0s=args.k0, ell_bound=args.ell_bound)
