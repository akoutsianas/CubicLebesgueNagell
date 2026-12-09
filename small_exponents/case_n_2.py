r"""
Integer solutions of the equations (3.1)

    y^2 - d^k = x^3   (minus case)
    y^2 + d^k = x^3   (plus  case)

for 2 <= d <= D_BOUND, d not a perfect power, k >= 1, gcd(x, d) = 1.
These are the n = 2 solutions of the Cubic Lebesgue-Nagell equation
x^3 +/- d^k = y^n of [Cazorla Garcia, Koutsianas, "Cubic Lebesgue-Nagell
equations"].

Primary method (Section 3.1.1): writing k = 6*lambda + k0 (k0 = 0..5), a
solution (x0, y0) corresponds to the S-integral point
(X, Y) = (x0/d^(2 lambda), y0/d^(3 lambda)) on the Mordell curve
Y^2 = X^3 +/- d^{k0}  (3.2), where S = {p : p | d}.

Fallback (Section 3.1.2), only for d in FREY_CURVE_DS = (70, 78): when the
S-integral points of a curve (3.2) cannot be computed, the solutions with
k = k0 (mod 6) are obtained with the Frey curve of signature (2, 3, n); for
the other d, such a residue class is reported as not solved.  For k >= 7 the
Frey curve
E : Y^2 = X^3 - 3xX - 2y  (3.3)  of a solution has its conductor N(E) in a
finite list (Proposition 3.1), and by modularity a_l(E) = a_l(f) for a
rational newform f of level N(E) and every prime l not dividing N(E).  The
rational newforms of these levels are computed from the spaces of newforms
S_2^new(Gamma_0(N)).  A newform f is eliminated if, for some prime
l <= ELL_BOUND, a_l(f) is not the trace of Frobenius of the Frey curve of any
pair (x, y) mod l.  If all of them are eliminated, there is no solution with
k >= 7 in the residue class; otherwise the class is not solved.  The only
k <= 6 of the residue class is solved with the integral points of the Mordell
curve  Y^2 = X^3 +/- d^k.

The explicit methods with Thue-Mahler equations and reducible cubic forms are
not used in this version.  The curves whose S-integral points could not be
computed are still recorded and listed at the end, so that we can see for
which values of d the S-integral points alone do not suffice.
"""

import functools
import multiprocessing
import os
import resource
import sys
import time
import io
import contextlib


from sage.all import EllipticCurve, Gamma0, Mod, Newforms, ZZ, QQ, gcd, prime_range, prod

try:
    from small_exponents.utils import (s_integral_points, mordell_weil_basis,
                                       time_limit, TimeLimitExceeded, format_duration)
except ImportError:  # run from inside small_exponents/
    from utils import (s_integral_points, mordell_weil_basis,
                       time_limit, TimeLimitExceeded, format_duration)

D_BOUND = 100

# The rational newforms of the levels of Proposition 3.1 are sieved with the
# traces of Frobenius at the primes l <= ELL_BOUND not dividing 6d
# (Section 3.1.2).
ELL_BOUND = 100

# The Frey curve method (Section 3.1.2) is applied only for these values of
# d, whose S-integral points cannot be computed for k0 = 5 (Section 3.1.1).
# For any other d, a residue class whose S-integral points cannot be
# computed is reported as not solved.
FREY_CURVE_DS = (70, 78)

# Wall-clock limit (in seconds) for one S-integral-points computation,
# once the Mordell-Weil basis is known (the basis computation has its own
# limits, see :func:`utils.mordell_weil_basis`).  Default: 1 day.  Can be
# overridden with the environment variable ``S_INTEGRAL_TIMEOUT``.
days = 1
S_INTEGRAL_TIMEOUT = int(os.environ.get("S_INTEGRAL_TIMEOUT", days * 24 * 60 * 60))

# Wall-clock limit (in seconds) for the computation of the rational newforms
# of the levels of Proposition 3.1 for one d (Section 3.1.2).  Default: 1
# hour.  Can be overridden with the environment variable ``NEWFORMS_TIMEOUT``.
NEWFORMS_TIMEOUT = int(os.environ.get("NEWFORMS_TIMEOUT", 60 * 60))

# Curves whose S-integral points could not be computed, filled by the current
# worker process (see :func:`_record_sip_failure`).
_SIP_FAILURES = []

# Pairs (case, k0) whose solutions were determined neither by the S-integral
# points nor by the Frey curve method, filled by the current worker process
# (``k0 = None`` when the whole case failed).
_UNRESOLVED = []

# Label of the failing method in the warnings, for each status returned by
# :func:`utils.s_integral_points`.
_SIP_FAILURE_LABELS = {
    "basis": "Mordell-Weil basis",
    "timeout": "S-integral points (timeout)",
    "failure": "S-integral points",
}


def _record_sip_failure(curve, d, k0=None, case=None, reason="failure", extra=""):
    r"""
    Record an elliptic curve whose S-integral points could not be computed.

    The record keeps the curve (its printed equation and a-invariants), the
    corresponding ``d``, residue class ``k0`` and ``case`` (when available),
    and the reason (Mordell-Weil basis not determined, timeout or failure of
    the S-integral points computation).  The field ``resolved`` becomes
    ``True`` when the Frey curve method (Section 3.1.2) determines the solutions of that
    residue class instead.  The records are returned by
    :func:`_solve_d_worker` and listed at the end of :func:`main`.
    """
    try:
        ainvs = tuple(curve.a_invariants())
    except Exception:
        ainvs = None
    rec = {
        "curve": str(curve),
        "ainvs": ainvs,
        "d": int(d),
        "k0": None if k0 is None else int(k0),
        "case": case,
        "reason": reason,
        "extra": extra,
        "resolved": False,
    }
    _SIP_FAILURES.append(rec)
    return rec


# --------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------- #
def _dedup(sols):
    """Remove duplicate solution tuples and sort them."""
    seen = set()
    out = []
    for s in sols:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return sorted(out, key=lambda t: (t[2], t[0], t[1], t[3]))


def _report_failure(reason, case=None, k=None, k0=None, info=""):
    r"""
    Print a uniform diagnostic whenever a sub-computation fails.

    Only the arguments that are genuinely available where the failure occurs
    are passed; the remaining ones stay ``None`` and are omitted from the
    message.

    INPUT:

    - ``reason`` -- the method that failed (``"Mordell-Weil basis"``,
      ``"S-integral points (timeout)"``, ``"S-integral points"``,
      ``"Frey curve method"`` or ``"unexpected error"``).
    - ``case``   -- ``"minus"`` (``y^2 - d^k = x^3``) or ``"plus"``
      (``y^2 + d^k = x^3``), or ``None``.
    - ``k``      -- ``"even"``, ``"odd"`` or ``None``.
    - ``k0``     -- a residue class, an iterable of residue classes, or
      ``None``.
    - ``info``   -- extra information (the equation or curve involved).

    The single printed line is shown by :func:`main` above the solutions of
    the corresponding ``d``.
    """
    parts = []
    if case is not None:
        parts.append(f"case={case}")
    parts.append(f"reason={reason}")
    if k is not None:
        parts.append(f"k={k}")
    if k0 is not None:
        vals = sorted(k0) if isinstance(k0, (list, tuple, set, frozenset)) else [k0]
        parts.append("k0=" + ",".join(str(v) for v in vals))
    msg = "FAILED: " + ", ".join(parts)
    if info:
        msg += f" ({info})"
    print(msg)


def _power_of_d_exponent(m, d):
    r"""Return the integer e >= 0 with m == d^e, or None if no such e exists.

    Uses Sage's :meth:`is_power_of` and :meth:`perfect_power`.
    """
    m = ZZ(m)
    if m <= 0:
        return None
    if m == 1:
        return ZZ(0)
    if not m.is_power_of(d):
        return None
    b, e = m.perfect_power()
    if b != d:
        return None
    return ZZ(e)


# --------------------------------------------------------------------- #
# primary method (Section 3.1.1): S-integral points on Y^2 = X^3 + sign*d^{k0}
# --------------------------------------------------------------------- #
def _s_integral_points(d, sign):
    r"""
    Compute S-integral points on Y^2 = X^3 + sign*d^{k0} for k0 = 0..5 and
    recover the solutions of y^2 = x^3 + sign*d^k.

    sign = +1 : minus case (y^2 - d^k = x^3), sign = -1 : plus case.

    Returns (sols, problematic_k0s).
    """
    sols = []
    problematic = []
    S = ZZ(d).prime_factors()
    for k0 in range(6):
        E0 = E0min = EllipticCurve([0, sign * d ** k0])
        if not E0.is_minimal():
            E0min = E0.minimal_model()
        phi = E0min.isomorphism_to(E0)
        for p in phi.u.denominator().prime_factors():
            if p not in S:
                S.append(p)
        pts, status, info = s_integral_points(E0min, S, timeout=S_INTEGRAL_TIMEOUT)
        if pts is None:
            problematic.append(k0)
            _record_sip_failure(E0, d, k0, case=("minus" if sign == 1 else "plus"),
                                reason=info, extra=f"minimal model {E0min}, S={list(S)}")
            _report_failure(
                _SIP_FAILURE_LABELS[status],
                case=("minus" if sign == 1 else "plus"),
                k=("even" if k0 % 2 == 0 else "odd"),
                k0=k0,
                info=f"Y^2 = X^3 {'+' if sign == 1 else '-'} {d}^{k0}",
            )
            continue
        # Sage's S_integral_points may return only one point of a pair
        # {Q, -Q}; the set is closed under negation and the negation sends
        # (x0, y0) -> (x0, -y0), so add the negatives explicitly.
        for pt in list(pts) + [-Q for Q in pts]:
            sol = _recover_sintegral(pt, phi, d, k0, sign)
            if sol is not None:
                sols.append(sol)
    return sols, problematic


def _recover_sintegral(pt, phi, d, k0, sign):
    r"""
    Recover the primitive solution (x0, y0, d, k) from an S-integral point
    pt on the minimal model, mapped back to Y^2 = X^3 + sign*d^{k0}.
    Returns None if the point does not come from a primitive solution.
    """
    P0 = phi(pt)
    X, Y = P0[0], P0[1]
    e2 = _power_of_d_exponent(X.denominator(), d)
    e3 = _power_of_d_exponent(Y.denominator(), d)
    if e2 is None or e3 is None:
        return None
    if 2 * e3 != 3 * e2:          # denominators must be d^{2 lambda}, d^{3 lambda}
        return None
    if e2 % 2 != 0 or e3 % 3 != 0:
        return None
    lam = ZZ(e2 / 2)
    x0 = ZZ(X.numerator())
    y0 = ZZ(Y.numerator())
    k = ZZ(6 * lam + k0)
    if k < 1:
        return None
    if gcd(x0, y0) != 1:
        return None
    if y0 ** 2 != x0 ** 3 + sign * d ** k:
        return None
    return (x0, y0, d, k)


# --------------------------------------------------------------------- #
# fallback (Section 3.1.2): Frey curve of signature (2, 3, n) and rational
# newforms
# --------------------------------------------------------------------- #
def _frey_conductors(d):
    r"""
    The possible conductors of the Frey curve  E : Y^2 = X^3 - 3xX - 2y
    (3.3)  of a solution of y^2 = x^3 +/- d^k with gcd(x, d) = 1 and k >= 7
    (Proposition 3.1):

        N(E) = 2^e2 * 3^e3 * prod_{p | d, p != 2, 3} p,

    with  e2 = 1 if 2 | d (taking y = 1 mod 4), e2 = 5 or 6 otherwise,  and
    e3 = 2 if 3 | d, e3 = 2 or 3 otherwise.  When d is even, taking
    y = 1 (mod 4) is no restriction, since (x, -y) is also a solution.
    """
    rad = prod(p for p in ZZ(d).prime_factors() if p > 3)
    e2s = (1,) if d % 2 == 0 else (5, 6)
    e3s = (2,) if d % 3 == 0 else (2, 3)
    return sorted(2 ** e2 * 3 ** e3 * rad for e2 in e2s for e3 in e3s)


def _integral_solutions(d, sign, k):
    r"""
    The solutions (x, y, d, k) of y^2 = x^3 + sign*d^k with gcd(x, d) = 1,
    for a single exponent ``k``, from the integral points of the Mordell
    curve  Y^2 = X^3 + sign*d^k.  The Mordell-Weil basis is computed with
    :func:`utils.mordell_weil_basis` and the integral points run for at most
    ``S_INTEGRAL_TIMEOUT`` seconds; a failure raises an exception.
    """
    E = EllipticCurve([0, sign * d ** k])
    basis, _ = mordell_weil_basis(E)
    try:
        with time_limit(S_INTEGRAL_TIMEOUT):
            pts = E.integral_points(mw_base=basis)
    except TimeLimitExceeded:
        raise RuntimeError(f"integral points of {E}: timeout after "
                           f"{format_duration(S_INTEGRAL_TIMEOUT)}") from None
    sols = []
    for P in pts:
        x, y = ZZ(P[0]), ZZ(P[1])
        if y != 0 and gcd(x, d) == 1:
            sols += [(x, y, d, k), (x, -y, d, k)]
    return sols


def _frey_traces(d, sign, k0, ell):
    r"""
    The possible traces of Frobenius a_ell(E) of the Frey curve
    E : Y^2 = X^3 - 3xX - 2y  (3.3)  of a solution of y^2 = x^3 + sign*d^k
    with k = k0 (mod 6), for a prime ell >= 5 not dividing d.

    E has good reduction at ell, since Delta(E) = 1728 (y^2 - x^3) =
    1728 sign d^k, and its reduction only depends on (x mod ell, y mod ell),
    which satisfies y^2 - x^3 = sign*d^k (mod ell); as k runs over the class
    k0 mod 6, d^k (mod ell) runs over the coset d^{k0} <d^6>.  We return the
    set of

        a_ell(E) = ell + 1 - #E(F_ell) = - sum_{X mod ell} ( (X^3 - 3xX - 2y) / ell )

    (Legendre symbol) over all the pairs (x, y) mod ell with
    y^2 - x^3 = sign*d^k (mod ell) for some k = k0 (mod 6).
    """
    d, ell = int(d), int(ell)
    order = int(Mod(d, ell).multiplicative_order())
    values = {sign * pow(d, k0 + 6 * t, ell) % ell for t in range(order)}
    is_square = [False] * ell
    for t in range(1, ell):
        is_square[t * t % ell] = True
    chi = [0] + [1 if is_square[t] else -1 for t in range(1, ell)]
    cubes = [X ** 3 % ell for X in range(ell)]
    traces = set()
    for x in range(ell):
        for y in range(ell):
            if (y * y - cubes[x]) % ell in values:
                traces.add(-sum(chi[(cubes[X] - 3 * x * X - 2 * y) % ell] for X in range(ell)))
    return traces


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
    The sieve of Section 3.1.2 for the solutions of y^2 = x^3 + sign*d^k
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
            a = f.q_expansion(ell_bound + 1)
            results.append((label, f, [ell for ell in ells if int(a[ell]) not in traces[ell]]))
    return ells, results


def _frey_curve_method(d, sign, k0s):
    r"""
    Solutions of y^2 = x^3 + sign*d^k with k mod 6 in ``k0s``, obtained with
    the method of Section 3.1.2 (sign = +1: minus case, sign = -1: plus
    case).

    - k >= 7: the Frey curve E (3.3) of a solution has its conductor N(E) in
      the list of :func:`_frey_conductors` (Proposition 3.1), and by
      modularity a_l(E) = a_l(f) for a rational newform f of level N(E) and
      every prime l not dividing N(E).  For each residue class k0, the
      rational newforms of these levels are sieved with the traces of
      Frobenius at the primes l <= ``ELL_BOUND`` (:func:`_frey_newform_sieve`).
      If all of them are eliminated, there is no solution with k >= 7 in the
      class.  Otherwise the class is not solved by this method, and the
      newforms that are not eliminated are reported; this is the case for a
      class that contains a solution with k >= 7, e.g. the class k0 = 2 of
      the solution (15613, +/-1549034, 33, 8) of Bruin (plus case).  The
      rational newforms are computed for at most ``NEWFORMS_TIMEOUT``
      seconds.
    - k <= 6, where Proposition 3.1 does not apply: each residue class
      contains a single such k (k0, or 6 when k0 = 0), and the solutions are
      the integral points of  Y^2 = X^3 + sign*d^k  (:func:`_integral_solutions`).

    The residue classes it determines are marked as resolved in the records
    of :func:`_record_sip_failure` and a line ``SOLVED: ...`` is printed; for
    the others a ``FAILED`` line is printed and they are added to
    ``_UNRESOLVED``.
    """
    case = "minus" if sign == 1 else "plus"
    k0s = sorted(set(k0s))
    sols = []
    failed = {}

    # k <= 6
    for k0 in k0s:
        k = k0 if k0 > 0 else 6
        try:
            sols += _integral_solutions(d, sign, k)
        except Exception as exc:
            failed[k0] = f"k={k}: {exc}"

    # k >= 7
    levels = _frey_conductors(d)
    nforms = 0
    sieved = set()      # classes k0 whose sieve is complete
    try:
        with time_limit(NEWFORMS_TIMEOUT):
            for k0 in k0s:
                _, results = _frey_newform_sieve(d, sign, k0)
                nforms = len(results)
                left = [label for label, _, primes in results if not primes]
                if left:
                    failed.setdefault(k0, f"k>=7: newforms not eliminated by a_l, "
                                          f"l <= {ELL_BOUND}: {', '.join(left)}")
                sieved.add(k0)
    except TimeLimitExceeded:
        for k0 in k0s:
            if k0 not in sieved:
                failed.setdefault(k0, f"k>=7: rational newforms of level {levels} not "
                                      f"computed in {format_duration(NEWFORMS_TIMEOUT)}")
    except Exception as exc:
        for k0 in k0s:
            if k0 not in sieved:
                failed.setdefault(k0, f"k>=7: {exc!r}")

    for k0, reason in failed.items():
        _report_failure("Frey curve method", case=case, k0=k0, info=f"d={d}, {reason}")
        _UNRESOLVED.append((case, k0))
    solved = [k0 for k0 in k0s if k0 not in failed]
    for rec in _SIP_FAILURES:
        if rec["d"] == d and rec["case"] == case and rec["k0"] in solved:
            rec["resolved"] = True
    if solved:
        print(f"SOLVED: case={case}, method=Frey curve (Section 3.1.2), "
              f"k0={','.join(map(str, solved))} (k <= 6: integral points; "
              f"k >= 7: all {nforms} rational newforms of level {levels} "
              f"eliminated by a_l, l <= {ELL_BOUND})")
    return sols


def _fallback(d, sign, k0s):
    r"""
    The residue classes ``k0s`` of y^2 = x^3 + sign*d^k whose S-integral
    points could not be computed.  For d in ``FREY_CURVE_DS`` their solutions
    are obtained with the Frey curve method (:func:`_frey_curve_method`) and
    returned.  For the other d they are not determined: they are added to
    ``_UNRESOLVED`` and nothing is returned.
    """
    if not k0s:
        return []
    if d in FREY_CURVE_DS:
        return _frey_curve_method(d, sign, k0s)
    case = "minus" if sign == 1 else "plus"
    _UNRESOLVED.extend((case, k0) for k0 in k0s)
    return []


# --------------------------------------------------------------------- #
# MINUS case:  y^2 - d^k = x^3
# --------------------------------------------------------------------- #
def case_n_2_minus(d):
    r"""
    Solutions (x, y, d, k) of y^2 - d^k = x^3 with gcd(x, d) = 1.

    They are obtained from the S-integral points of Y^2 = X^3 + d^{k0},
    k0 = 0..5; the k0 whose S-integral points cannot be computed are treated
    by :func:`_fallback`.
    """
    sols, problematic = _s_integral_points(d, +1)
    sols += _fallback(d, +1, problematic)
    return _dedup(sols)


# --------------------------------------------------------------------- #
# PLUS case:  y^2 + d^k = x^3
# --------------------------------------------------------------------- #
def case_n_2_plus(d):
    r"""
    Solutions (x, y, d, k) of y^2 + d^k = x^3 with gcd(x, d) = 1.

    They are obtained from the S-integral points of Y^2 = X^3 - d^{k0},
    k0 = 0..5; the k0 whose S-integral points cannot be computed are treated
    by :func:`_fallback`.
    """
    sols, problematic = _s_integral_points(d, -1)
    sols += _fallback(d, -1, problematic)
    return _dedup(sols)


# --------------------------------------------------------------------- #
# drivers
# --------------------------------------------------------------------- #
def case_n_2(d):
    r"""All solutions (x, y, d, k) of y^2 +/- d^k = x^3, gcd(x, d) = 1."""
    return _dedup(case_n_2_minus(d) + case_n_2_plus(d))


def _cpu_seconds():
    r"""
    Total CPU seconds (user + system) used by this process and by the child
    processes it has reaped so far.
    """
    me = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return me.ru_utime + me.ru_stime + kids.ru_utime + kids.ru_stime


def _self_cpu_seconds():
    r"""CPU seconds (user + system) used by this process alone."""
    me = resource.getrusage(resource.RUSAGE_SELF)
    return me.ru_utime + me.ru_stime


def _solve_d_worker(d):
    r"""
    Compute all solutions of y^2 -/+ d^k = x^3 for a single ``d`` and capture
    the diagnostic messages printed by the sub-computations (``FAILED: ...``
    when a method fails, ``SOLVED: ...`` when the Frey curve method replaces
    the S-integral points).

    Returns ``(d, minus_solutions, plus_solutions, messages, cpu_seconds,
    failures, unresolved)``, where ``cpu_seconds`` is the CPU time spent on
    this ``d`` (including child processes such as ``mwrank``), ``failures``
    lists the elliptic curves whose S-integral points could not be computed
    and ``unresolved`` the pairs ``(case, k0)`` whose solutions are not
    determined.
    """

    cpu0 = _cpu_seconds()
    buf = io.StringIO()
    minus, plus = [], []
    _SIP_FAILURES.clear()
    _UNRESOLVED.clear()
    with contextlib.redirect_stdout(buf):
        for case, fn in (("minus", case_n_2_minus), ("plus", case_n_2_plus)):
            try:
                sols = fn(d)
            except Exception as exc:               # pragma: no cover
                _report_failure("unexpected error", case=case, info=f"d={d}, " + repr(exc))
                _UNRESOLVED.append((case, None))
                continue
            if case == "minus":
                minus = sols
            else:
                plus = sols
    messages = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    failures = list(_SIP_FAILURES)
    unresolved = list(_UNRESOLVED)
    return (d, minus, plus, messages, _cpu_seconds() - cpu0, failures, unresolved)


class _Tee:
    r"""File-like object duplicating every write to several streams."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


def _log_path():
    r"""Path of the ``.txt`` log stored next to this module."""
    return os.path.splitext(os.path.abspath(__file__))[0] + ".txt"


def main(ncpu=1):
    r"""
    Run the ``n = 2`` case for every ``2 <= d <= D_BOUND`` that is not a
    perfect power, using ``ncpu`` processes (``ncpu = None`` uses all cores).

    Results are printed in increasing order of ``d``; at the end we list the
    values of ``d`` with some residue class ``k0`` determined neither by the
    S-integral points nor by the Frey curve method (which is applied only for
    d in ``FREY_CURVE_DS``), the curves whose S-integral points could not be
    computed (and whether the Frey curve method determined the solutions of
    their residue class instead), the wall-clock time and the total CPU time
    (summed over all processes).

    Since a single ``d`` may spawn ``mwrank`` subprocesses, every worker
    reports the CPU it used (itself plus its children) and ``main`` sums those
    figures, so the reported CPU time covers the whole computation.

    The printed output is additionally saved next to this module, in the file
    ``case_n_2.txt``.
    """

    with open(_log_path(), "w") as log:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log)):
            return _run(ncpu)


def _run(ncpu=1):
    r"""Body of :func:`main`; see its docstring."""

    if ncpu is None or ncpu < 1:
        ncpu = 1
    ds = [d for d in range(2, D_BOUND + 1) if not ZZ(d).is_perfect_power()]

    unsolved = []
    results = {}

    failed_curves = []

    def report(d, minus, plus, messages, failures, unresolved):
        results[d] = (minus, plus, messages, failures, unresolved)
        for m in messages:
            print(f"       {m}")
        print(f"d={d}: minus (y^2-d^k=x^3): {minus}")
        print(f"       plus  (y^2+d^k=x^3): {plus}")
        if unresolved:
            unsolved.append(d)
        failed_curves.extend(failures)
        sys.stdout.flush()

    cpu_worker = 0.0
    cpu_parent0 = _self_cpu_seconds()
    t0 = time.perf_counter()

    if ncpu > 1:
        # Python 3.14 changed the default start method on Linux to
        # "forkserver", which re-imports the main module in each child and
        # breaks when the code is run through ``sage -c`` (there is no proper
        # __main__ module).  Sage's parallel machinery relies on fork, so use
        # the fork context explicitly.
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(processes=ncpu) as pool:
            # ``imap`` (not ``imap_unordered``) keeps the output ordered by d.
            for (d, minus, plus, messages, cpu, failures, unresolved) in pool.imap(_solve_d_worker, ds):
                cpu_worker += cpu
                report(d, minus, plus, messages, failures, unresolved)
        # The workers report their own CPU (including mwrank subprocesses);
        # add the parent's own time spent orchestrating them.
        cpu_total = cpu_worker + (_self_cpu_seconds() - cpu_parent0)
    else:
        for d in ds:
            d, minus, plus, messages, cpu, failures, unresolved = _solve_d_worker(d)
            cpu_worker += cpu
            report(d, minus, plus, messages, failures, unresolved)
        cpu_total = cpu_worker

    real = time.perf_counter() - t0

    print()
    print(f"Number of d values: {len(ds)}")
    print(f"Cases not fully solved: {sorted(unsolved)}")
    if failed_curves:
        print(f"S-integral points not computed for {len(failed_curves)} curve(s):")
        for rec in sorted(failed_curves, key=lambda r: (r["d"], r["case"], r["k0"])):
            extra = f" ({rec['extra']})" if rec["extra"] else ""
            status = ("solved with the Frey curve method" if rec["resolved"]
                      else "NOT solved")
            print(f"  d={rec['d']}, case={rec['case']}, k0={rec['k0']}, curve: {rec['curve']}, "
                  f"reason: {rec['reason']}{extra} -> {status}")
    else:
        print("S-integral points computed for all curves.")
    print(f"Processes used: {ncpu}")
    print(f"Real time: {real:.2f} s")
    print(f"CPU time:  {cpu_total:.2f} s")
    if real > 0:
        print(f"CPU/real:  {cpu_total / real:.2f}")
    return results


if __name__ == "__main__":
    _ncpu = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(ncpu=_ncpu)
