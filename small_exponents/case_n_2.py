r"""
Integer solutions of the equations (3.1)

    y^2 - d^k = x^3   (minus case)
    y^2 + d^k = x^3   (plus  case)

for 2 <= d <= D_BOUND, d not a perfect power, k >= 1, gcd(x, d) = 1.
These are the n = 2 solutions of the Cubic Lebesgue-Nagell equation
x^3 +/- d^k = y^n of [Cazorla Garcia, Koutsianas, "Cubic Lebesgue-Nagell
equations"].

Primary method (Section 3.1.2): writing k = 6*lambda + k0 (k0 = 0..5), a
solution (x0, y0) corresponds to the S-integral point
(X, Y) = (x0/d^(2 lambda), y0/d^(3 lambda)) on the Mordell curve
Y^2 = X^3 +/- d^{k0}  (3.3), where S = {p : p | d}.

Fallback (Section 3.1.1): when the S-integral points of a curve (3.3) cannot
be computed, the solutions with k = k0 (mod 6) are obtained with the Frey
curve of signature (2, 3, n) and Cremona's database.  For k >= 7 the Frey
curve  E : Y^2 = X^3 - 3xX - 2y  (3.2)  of a solution has its conductor in a
finite list (Proposition 3.1), so E is isomorphic to a curve E0 of Cremona's
database; the discriminant of E0 bounds k and the solution is read off from
j(E0).  The only k <= 6 of the residue class is solved with the integral
points of the Mordell curve  Y^2 = X^3 +/- d^k.

The explicit methods with Thue-Mahler equations and reducible cubic forms are
not used in this version.  The curves whose S-integral points could not be
computed are still recorded and listed at the end, so that we can see for
which values of d the S-integral points alone do not suffice.
"""

import multiprocessing
import os
import resource
import sys
import time
import io
import contextlib


from sage.all import EllipticCurve, ZZ, QQ, gcd, prod
from sage.databases.cremona import CremonaDatabase

try:
    from small_exponents.utils import (s_integral_points, mordell_weil_basis,
                                       time_limit, TimeLimitExceeded, format_duration)
except ImportError:  # run from inside small_exponents/
    from utils import (s_integral_points, mordell_weil_basis,
                       time_limit, TimeLimitExceeded, format_duration)

D_BOUND = 100

# Wall-clock limit (in seconds) for one S-integral-points computation,
# once the Mordell-Weil basis is known (the basis computation has its own
# limits, see :func:`utils.mordell_weil_basis`).  Default: 1 day.  Can be
# overridden with the environment variable ``S_INTEGRAL_TIMEOUT``.
days = 1
S_INTEGRAL_TIMEOUT = int(os.environ.get("S_INTEGRAL_TIMEOUT", days * 24 * 60 * 60))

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
    ``True`` when the Frey curve method (Section 3.1.1) determines the solutions of that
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
# primary method (Section 3.1.2): S-integral points on Y^2 = X^3 + sign*d^{k0}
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
# fallback (Section 3.1.1): Frey curve of signature (2, 3, n) and Cremona's
# database
# --------------------------------------------------------------------- #
def _frey_conductors(d):
    r"""
    The possible conductors of the Frey curve  E : Y^2 = X^3 - 3xX - 2y
    (3.2)  of a solution of y^2 = x^3 +/- d^k with gcd(x, d) = 1 and k >= 7
    (Proposition 3.1):

        N(E) = 2^e2 * 3^e3 * prod_{p | d, p != 2, 3} p,

    with  e2 = 1 if 2 | d (taking y = 1 mod 4), e2 = 5 or 6 otherwise,  and
    e3 = 2 if 3 | d, e3 = 2 or 3 otherwise.  When d is even, taking
    y = 1 (mod 4) is no restriction: (x, -y) is also a solution and the
    curves of (x, y) and (x, -y) have the same j-invariant.
    """
    rad = prod(p for p in ZZ(d).prime_factors() if p > 3)
    e2s = (1,) if d % 2 == 0 else (5, 6)
    e3s = (2,) if d % 3 == 0 else (2, 3)
    return sorted(2 ** e2 * 3 ** e3 * rad for e2 in e2s for e3 in e3s)


def _frey_exponent_bound(E0, d):
    r"""
    The bound for k of Section 3.1.1 given by a curve E0 of Cremona's
    database (a minimal model) which is isomorphic to the Frey curve E (3.2)
    of a solution with k >= 7:

        k <= min_{p | d} v_p(Delta(E0))                                   if 2 does not divide d,
        k <= min( min_{p | d, p != 2} v_p(Delta(E0)), v_2(Delta(E0)) + 12 )   if 2 | d.

    Here Delta(E) = 1728 (x^3 - y^2) = +/- 2^6 3^3 d^k.  The curve E is
    minimal at every p != 2, and also at 2 when d is odd, so d^k | Delta(E0).
    When d is even (and y = 1 mod 4) E is not minimal at 2: its minimal model
    has discriminant Delta(E) / 2^12, so d^k / 2^12 | Delta(E0).  (In fact
    v_2(Delta(E0)) = k v_2(d) - 6, v_3(Delta(E0)) = k v_3(d) + 3 and
    v_p(Delta(E0)) = k v_p(d) for p >= 5.)  The maximum with 7 is taken in
    :func:`_frey_curve_method`.
    """
    D0 = E0.discriminant()
    return min(D0.valuation(p) + (12 if p == 2 else 0) for p in ZZ(d).prime_factors())


def _solutions_from_j(j, d, sign, k0s):
    r"""
    The solutions (x, y, d, k) of y^2 = x^3 + sign*d^k, gcd(x, d) = 1, with
    k mod 6 in ``k0s``, whose Frey curve (3.2) has j-invariant ``j``.

    We have  j(E) = 1728 x^3 / (x^3 - y^2) = -sign * 1728 x^3 / d^k,  and the
    fraction is in lowest terms because gcd(x, d) = 1.  So the denominator of
    j/1728 is d^k and its numerator is -sign * x^3.
    """
    q = QQ(j) / 1728
    k = _power_of_d_exponent(q.denominator(), d)
    if k is None or k < 1 or k % 6 not in k0s:
        return []
    x, is_cube = ZZ(-sign * q.numerator()).nth_root(3, truncate_mode=True)
    if not is_cube:
        return []
    y2 = x ** 3 + sign * d ** k
    if y2 <= 0 or not y2.is_square():
        return []
    y = y2.sqrt()
    return [(x, y, d, k), (x, -y, d, k)]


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


def _frey_curve_method(d, sign, k0s):
    r"""
    Solutions of y^2 = x^3 + sign*d^k with k mod 6 in ``k0s``, obtained with
    the method of Section 3.1.1 (sign = +1: minus case, sign = -1: plus
    case).

    - k >= 7: the Frey curve E (3.2) of a solution has its conductor in the
      list of :func:`_frey_conductors` (Proposition 3.1), so E is isomorphic
      to a curve E0 of that conductor in Cremona's database.  Then
      d^k | Delta(E0), or d^k / 2^12 | Delta(E0) if 2 | d, which bounds k
      (:func:`_frey_exponent_bound`; the bound over all the curves is shown
      in the ``SOLVED`` line), and since E and E0 have the same j-invariant
      the solution is read off from j(E0) (:func:`_solutions_from_j`).  We
      check that the solutions found satisfy the bound of the curve E0
      isomorphic to their Frey curve.
    - k <= 6, where Proposition 3.1 does not apply: each residue class
      contains a single such k (k0, or 6 when k0 = 0), and the solutions are
      the integral points of  Y^2 = X^3 + sign*d^k  (:func:`_integral_solutions`).

    The solutions with 8 | k given by Bruin, (15613, +/-1549034, 33, 8) (plus
    case) and (96222, +/-30042907, 43, 8) (minus case), are recovered by this
    method.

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
    conductors = _frey_conductors(d)
    db = CremonaDatabase()
    try:
        missing = [N for N in conductors if N > db.largest_conductor()]
        if missing:
            raise ValueError(f"conductors {missing} are beyond Cremona's database")
        ncurves = 0
        bound = 7
        for N in conductors:
            for cls in db.isogeny_classes(N):
                for ainvs, _, _ in cls:
                    ncurves += 1
                    E0 = EllipticCurve(ainvs)
                    b0 = _frey_exponent_bound(E0, d)
                    bound = max(bound, b0)
                    for s in _solutions_from_j(E0.j_invariant(), d, sign, k0s):
                        if s[3] < 7:
                            continue
                        x, y, k = s[0], s[1], s[3]
                        if d % 2 == 0 and y % 4 == 3:
                            y = -y
                        if k > b0 and E0.is_isomorphic(EllipticCurve([-3 * x, -2 * y])):
                            raise ValueError(f"the bound k <= {b0} of {E0} fails for {s}")
                        sols.append(s)
    except Exception as exc:
        for k0 in k0s:
            failed.setdefault(k0, f"k>=7: {exc!r}")

    for k0, reason in failed.items():
        _report_failure("Frey curve method", case=case, k0=k0, info=f"d={d}, {reason}")
        _UNRESOLVED.append((case, k0))
    solved = [k0 for k0 in k0s if k0 not in failed]
    for rec in _SIP_FAILURES:
        if rec["d"] == d and rec["case"] == case and rec["k0"] in solved:
            rec["resolved"] = True
    if solved:
        print(f"SOLVED: case={case}, method=Frey curve (Section 3.1.1), "
              f"k0={','.join(map(str, solved))} (k <= 6: integral points; "
              f"k >= 7: {ncurves} curves of conductor {conductors}, k <= {bound})")
    return sols


# --------------------------------------------------------------------- #
# MINUS case:  y^2 - d^k = x^3
# --------------------------------------------------------------------- #
def case_n_2_minus(d):
    r"""
    Solutions (x, y, d, k) of y^2 - d^k = x^3 with gcd(x, d) = 1.

    They are obtained from the S-integral points of Y^2 = X^3 + d^{k0},
    k0 = 0..5, and, for the k0 whose S-integral points cannot be computed,
    with the Frey curve method of Section 3.1.1.
    """
    sols, problematic = _s_integral_points(d, +1)
    if problematic:
        sols += _frey_curve_method(d, +1, problematic)
    return _dedup(sols)


# --------------------------------------------------------------------- #
# PLUS case:  y^2 + d^k = x^3
# --------------------------------------------------------------------- #
def case_n_2_plus(d):
    r"""
    Solutions (x, y, d, k) of y^2 + d^k = x^3 with gcd(x, d) = 1.

    They are obtained from the S-integral points of Y^2 = X^3 - d^{k0},
    k0 = 0..5, and, for the k0 whose S-integral points cannot be computed,
    with the Frey curve method of Section 3.1.1.
    """
    sols, problematic = _s_integral_points(d, -1)
    if problematic:
        sols += _frey_curve_method(d, -1, problematic)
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
    S-integral points nor by the Frey curve method, the curves whose S-integral
    points could not be computed (and whether the Frey curve method determined
    the solutions of their residue class instead), the wall-clock time and
    the total CPU time (summed over all processes).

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
