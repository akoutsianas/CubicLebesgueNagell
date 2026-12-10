r"""
The Frey curve of signature (2, 3, n) (Section 3.1.2) for the equations (3.1)

    x^3 - d^k = y^2   (minus case)
    x^3 + d^k = y^2   (plus  case)

with gcd(x, d) = 1, for the residue classes k0 = k mod 6 whose S-integral
points cannot be computed in ``case_n_2_S_integral_pts.py`` (Section 3.1.1).
By default it treats k0 = 5 for d = 70 and d = 78 (``FREY_CURVE_DS``) and both
cases.

For k >= 7 the Frey curve E : Y^2 = X^3 - 3xX - 2y  (3.3)  of a solution has
its conductor N(E) in a finite list (Proposition 3.1), and by modularity
a_l(E) = a_l(f) for a rational newform f of level N(E) and every prime l not
dividing N(E).  The rational newforms of these levels are computed from the
spaces of newforms S_2^new(Gamma_0(N)).  A newform f is eliminated if, for
some prime l <= ELL_BOUND, a_l(f) is not the trace of Frobenius of the Frey
curve of any pair (x, y) mod l.  For each newform we print its q-expansion
and the primes l that eliminate it.  If every newform is eliminated, there is
no solution with k >= 7 in the residue class.

The exponents k <= 6 are not covered by Proposition 3.1.  With
``--integral-points`` the solutions with 1 <= k <= 6 (``SMALL_KS``) are also
computed, for each of these k whatever the classes k0, from the integral
points of the Mordell curve  Y^2 = X^3 +/- d^k;  by default no S-integral or
integral points are computed.

The output is also saved in ``case_n_2_Frey.txt``, next to this file.

Usage:

    sage -python small_exponents/case_n_2_Frey.py [d ...] [--k0 K ...] [--ell-bound B] [--integral-points]
"""

import argparse
import contextlib
import functools
import os
import sys
import time

from sage.all import EllipticCurve, GF, Gamma0, Newforms, ZZ, QQ, gcd, prime_range

try:
    import small_exponents.case_n_2_S_integral_pts as sip
    from small_exponents.utils import (mordell_weil_basis, time_limit,
                                       TimeLimitExceeded, format_duration)
except ImportError:  # run from inside small_exponents/
    import case_n_2_S_integral_pts as sip
    from utils import mordell_weil_basis, time_limit, TimeLimitExceeded, format_duration

# The values of d whose S-integral points cannot be computed for k0 = 5
# (Section 3.1.1); they are treated by default.
FREY_CURVE_DS = (70, 78)

# The rational newforms of the levels of Proposition 3.1 are sieved with the
# traces of Frobenius at the primes l <= ELL_BOUND not dividing 6d.
ELL_BOUND = 100

# The exponents not covered by Proposition 3.1; with --integral-points their
# solutions are computed from the integral points of Y^2 = X^3 +/- d^k.
SMALL_KS = range(1, 7)


def _frey_conductors(d):
    r"""
    The possible conductors of the Frey curve  E : Y^2 = X^3 - 3xX - 2y
    (3.3)  of a solution of x^3 +/- d^k = y^2 with gcd(x, d) = 1 and k >= 7
    (Proposition 3.1):

        N(E) = 2^e2 * 3^e3 * prod_{p | d, p != 2, 3} p,

    with  e2 = 1 if 2 | d (taking y = 1 mod 4), e2 = 5 or 6 otherwise,  and
    e3 = 2 if 3 | d, e3 = 2 or 3 otherwise.  When d is even, taking
    y = 1 (mod 4) is no restriction, since (x, -y) is also a solution.
    """
    rad = ZZ(d).radical().prime_to_m_part(6)
    e2s = (1,) if d % 2 == 0 else (5, 6)
    e3s = (2,) if d % 3 == 0 else (2, 3)
    return sorted(2 ** e2 * 3 ** e3 * rad for e2 in e2s for e3 in e3s)


def _frey_traces(d, sign, k0, ell):
    r"""
    The possible traces of Frobenius a_ell(E) of the Frey curve
    E : Y^2 = X^3 - 3xX - 2y  (3.3)  of a solution of x^3 + sign*d^k = y^2
    (sign = +1: plus case, sign = -1: minus case) with k = k0 (mod 6), for
    a prime ell >= 5 not dividing d.

    E has good reduction at ell, since Delta(E) = 1728 (x^3 - y^2) =
    -1728 sign d^k, and its reduction only depends on (x mod ell, y mod ell),
    which satisfies y^2 - x^3 = sign*d^k (mod ell); as k runs over the class
    k0 mod 6, d^k (mod ell) runs over the coset d^{k0} <d^6>.  We return the
    set of the traces a_ell(E) = ell + 1 - #E(F_ell) of the curves
    Y^2 = X^3 - 3xX - 2y over F_ell, computed by Sage, for all the pairs
    (x, y) mod ell with y^2 - x^3 = sign*d^k (mod ell) for some k = k0 (mod 6).
    """
    d, ell = int(d), int(ell)
    F = GF(ell)
    order = int(F(d).multiplicative_order())
    values = {sign * pow(d, k0 + 6 * t, ell) % ell for t in range(order)}
    return {int(EllipticCurve(F, [-3 * x, -2 * y]).trace_of_frobenius())
            for x in range(ell) for y in range(ell)
            if (y * y - x ** 3) % ell in values}


@functools.lru_cache(maxsize=None)
def _rational_newforms(N):
    r"""
    The rational newforms of weight 2, trivial character and level ``N``:
    the newforms of the space S_2^new(Gamma_0(N)) (computed with modular
    symbols) whose Hecke eigenvalue field is Q.  A tuple of pairs
    ``(label, f)``, where the label ``"N#i"`` says that f is the i-th of
    them.  The result is cached, since the computation is slow for large N
    (about 45 s for N = 1890).
    """
    forms = [f for f in Newforms(Gamma0(N), 2, names="a")
             if f.hecke_eigenvalue_field() == QQ]
    return tuple((f"{N}#{i}", f) for i, f in enumerate(forms, 1))


def _frey_newform_sieve(d, sign, k0, ell_bound=None):
    r"""
    The sieve of Section 3.1.2 for the solutions of x^3 + sign*d^k = y^2
    with k = k0 (mod 6) and k >= 7.

    The Frey curve E (3.3) of such a solution has its conductor N(E) in the
    list of :func:`_frey_conductors` (Proposition 3.1).  By modularity, the
    p-adic representations of E and of a rational newform f of level N(E)
    are isomorphic, so a_l(f) = a_l(E) for every prime l not dividing N(E),
    i.e. not dividing 6d.  For such l, a_l(E) is one of the traces of
    :func:`_frey_traces`; hence f is eliminated as soon as a_l(f) is not one
    of them, for some prime 5 <= l <= ``ell_bound`` (``ELL_BOUND`` by
    default) not dividing d.

    OUTPUT:

    A pair ``(ells, results)``: the primes l used, and a list with an entry
    ``(label, f, primes)`` for each rational newform f of these levels
    (:func:`_rational_newforms`), where ``primes`` are the primes l at which
    a_l(f) is not the trace of a Frey curve.  The newform f is eliminated if
    and only if ``primes`` is not empty.
    """
    if ell_bound is None:
        ell_bound = ELL_BOUND
    ells = [ell for ell in prime_range(5, ell_bound + 1) if d % ell != 0]
    traces = {ell: _frey_traces(d, sign, k0, ell) for ell in ells}
    results = []
    for N in _frey_conductors(d):
        for label, f in _rational_newforms(N):
            results.append((label, f, [ell for ell in ells if int(f[ell]) not in traces[ell]]))
    return ells, results


def _integral_solutions(d, sign, k):
    r"""
    The solutions (x, y, d, k) of x^3 + sign*d^k = y^2 with gcd(x, d) = 1,
    for a single exponent ``k``, from the integral points of the Mordell
    curve  Y^2 = X^3 + sign*d^k.  The Mordell-Weil basis is computed with
    :func:`utils.mordell_weil_basis` and the integral points run for at most
    ``S_INTEGRAL_TIMEOUT`` seconds (of :mod:`case_n_2_S_integral_pts`); a
    failure raises an exception.
    """
    E = EllipticCurve([0, sign * d ** k])
    basis, _ = mordell_weil_basis(E)
    try:
        with time_limit(sip.S_INTEGRAL_TIMEOUT):
            pts = E.integral_points(mw_base=basis)
    except TimeLimitExceeded:
        raise RuntimeError(f"integral points of {E}: timeout after "
                           f"{format_duration(sip.S_INTEGRAL_TIMEOUT)}") from None
    sols = []
    for P in pts:
        x, y = ZZ(P[0]), ZZ(P[1])
        if y != 0 and gcd(x, d) == 1:
            sols += [(x, y, d, k), (x, -y, d, k)]
    return sip._dedup(sols)


def report(d, sign, k0s, ell_bound=None):
    r"""
    Print the comparison of the traces of Frobenius of Section 3.1.2 for
    x^3 + sign*d^k = y^2 (sign = +1: plus case, sign = -1: minus case) with
    k >= 7, for every residue class k0 = k mod 6 in ``k0s``, with the primes
    l <= ``ell_bound`` (``ELL_BOUND`` by default).

    Return a dictionary ``k0 -> left``, where ``left`` are the labels of the
    newforms not eliminated.
    """
    case = sip._case(sign)
    levels = _frey_conductors(d)
    out = {}
    for k0 in k0s:
        ells, results = _frey_newform_sieve(d, sign, k0, ell_bound)
        print(f"d={d}, case={case}, k0={k0}: {len(results)} rational newforms of level "
              f"{levels}, traces of Frobenius at l = {', '.join(map(str, ells))}")
        for label, f, primes in results:
            status = (f"eliminated by l = {', '.join(map(str, primes))}" if primes
                      else "NOT eliminated")
            print(f"    {label:>8}  {str(f.q_expansion(14)):<72}  {status}")
        left = [label for label, _, primes in results if not primes]
        if left:
            print(f"    result: not eliminated: {', '.join(left)}")
        else:
            print(f"    result: all {len(results)} newforms eliminated, no solution "
                  f"with k >= 7, k = {k0} (mod 6)")
        out[k0] = left
    return out


def small_k_report(d, sign, ks=None):
    r"""
    Print the solutions of x^3 + sign*d^k = y^2 (sign = +1: plus case,
    sign = -1: minus case) for every exponent k in ``ks`` (``SMALL_KS``,
    i.e. 1 <= k <= 6, by default), from the integral points of
    Y^2 = X^3 + sign*d^k (:func:`_integral_solutions`).  A failure for one k
    is printed and does not stop the others.

    Return a dictionary ``k -> sols`` (``None`` if the computation failed).
    """
    if ks is None:
        ks = SMALL_KS
    print(f"d={d}, case={sip._case(sign)}, k = {', '.join(map(str, ks))}: integral points "
          f"of Y^2 = X^3 {'+' if sign == 1 else '-'} {d}^k")
    out = {}
    for k in ks:
        try:
            out[k] = _integral_solutions(d, sign, k)
            print(f"    k = {k}: {out[k]}")
        except Exception as exc:
            out[k] = None
            print(f"    k = {k}: FAILED ({exc})")
    return out


def main(ds=FREY_CURVE_DS, k0s=(5,), ell_bound=None, integral_points=False):
    r"""
    For every d in ``ds`` and both cases, run :func:`report` for the residue
    classes ``k0s``, with the primes l <= ``ell_bound`` (``ELL_BOUND`` by
    default), and, if ``integral_points``, :func:`small_k_report` for every
    1 <= k <= 6, whatever ``k0s``.  At the end it prints the classes with
    newforms not eliminated and the list of all the solutions (x, y, d, k)
    found from the integral points; the list is ``[]`` if
    ``integral_points`` is false or there are none.  A solution is in the
    minus case if x^3 - y^2 = d^k and in the plus case if x^3 - y^2 = -d^k.
    The output is also saved in ``case_n_2_Frey.txt``.

    Return a pair of dictionaries ``(left, small_k)``: ``left`` maps
    ``(d, case, k0)`` to the labels of the newforms not eliminated, and
    ``small_k`` maps ``(d, case, k)`` to the solutions with that k (``None``
    if the computation failed); ``small_k`` is empty if ``integral_points``
    is false.
    """
    log_path = os.path.splitext(os.path.abspath(__file__))[0] + ".txt"
    left, small_k = {}, {}
    with open(log_path, "w") as log:
        with contextlib.redirect_stdout(sip._Tee(sys.stdout, log)):
            t0 = time.perf_counter()
            for d in ds:
                for sign in (-1, +1):          # minus case, then plus case
                    case = sip._case(sign)
                    for k0, labels in report(d, sign, k0s, ell_bound).items():
                        left[(d, case, k0)] = labels
                    if integral_points:
                        for k, sols in small_k_report(d, sign).items():
                            small_k[(d, case, k)] = sols
                    print()
            open_classes = [key for key, labels in left.items() if labels]
            print("Residue classes (d, case, k0) with newforms not eliminated: "
                  f"{open_classes if open_classes else 'none'}")
            sols = sip._dedup([s for found in small_k.values() if found for s in found])
            print(f"Solutions (x, y, d, k) from the integral points: {sols}")
            print(f"Real time: {time.perf_counter() - t0:.2f} s")
    return left, small_k


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("d", nargs="*", type=int, default=list(FREY_CURVE_DS))
    parser.add_argument("--k0", nargs="+", type=int, default=[5], choices=range(6),
                        help="residue classes k mod 6 (default: 5)")
    parser.add_argument("--ell-bound", type=int, default=None,
                        help=f"use the primes l <= ELL_BOUND (default: {ELL_BOUND})")
    parser.add_argument("--integral-points", action="store_true",
                        help="also compute the solutions with 1 <= k <= 6 from the integral "
                             "points of Y^2 = X^3 +/- d^k, for every such k whatever --k0")
    args = parser.parse_args()
    main(ds=args.d, k0s=args.k0, ell_bound=args.ell_bound,
         integral_points=args.integral_points)
