r"""
Integer solutions of the equations (3.1)

    x^3 - d^k = y^2   (minus case)
    x^3 + d^k = y^2   (plus  case)

for 2 <= d <= D_BOUND, d not a perfect power, k >= 1, gcd(x, d) = 1.
These are the n = 2 solutions of the Cubic Lebesgue-Nagell equation
x^3 +/- d^k = y^n of [Cazorla Garcia, Koutsianas, "Cubic Lebesgue-Nagell
equations"].

Method (Section 3.1.1): writing k = 6*lambda + k0 (k0 = 0..5), a solution
(x0, y0) corresponds to the S-integral point
(X, Y) = (x0/d^(2 lambda), y0/d^(3 lambda)) on the Mordell curve
Y^2 = X^3 +/- d^{k0}  (3.2), where S = {p : p | d}.  The sign of d^{k0} in
(3.2) is the sign of d^k in (3.1): Y^2 = X^3 + d^{k0} in the plus case and
Y^2 = X^3 - d^{k0} in the minus case.  In the code, ``sign = +1`` is the
plus case and ``sign = -1`` the minus case (:func:`_case`).

The curves whose S-integral points could not be computed are recorded and
listed at the end, and their residue classes k0 are reported as not solved,
so that we can see for which values of d the S-integral points alone do not
suffice.  For d = 70 and d = 78 (k0 = 5), the solutions with k >= 7 are
treated with the Frey curve of signature (2, 3, n) (Section 3.1.2) in
``case_n_2_Frey.py``.  The explicit methods with Thue-Mahler equations and
reducible cubic forms are not used in this version.
"""

import multiprocessing
import os
import resource
import sys
import time
import io
import contextlib


from sage.all import EllipticCurve, ZZ, gcd

try:
    from small_exponents.utils import s_integral_points
except ImportError:  # run from inside small_exponents/
    from utils import s_integral_points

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

# Pairs (case, k0) whose solutions were not determined because the
# S-integral points could not be computed, filled by the current worker
# process (``k0 = None`` when the whole case failed).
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
    the S-integral points computation).  The records are returned by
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
    }
    _SIP_FAILURES.append(rec)
    return rec


# --------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------- #
def _case(sign):
    r"""
    The name of the case of (3.1) given by the sign of d^k in
    x^3 + sign*d^k = y^2: ``"plus"`` for ``sign = +1`` (x^3 + d^k = y^2) and
    ``"minus"`` for ``sign = -1`` (x^3 - d^k = y^2).  The curve (3.2) of the
    case is  Y^2 = X^3 + sign*d^{k0}.
    """
    return "plus" if sign == 1 else "minus"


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
      ``"S-integral points (timeout)"``, ``"S-integral points"`` or
      ``"unexpected error"``).
    - ``case``   -- ``"minus"`` (``x^3 - d^k = y^2``) or ``"plus"``
      (``x^3 + d^k = y^2``), or ``None``.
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
    r"""Return the integer e >= 0 with m == d^e, or None if no such e exists."""
    m = ZZ(m)
    if m <= 0:
        return None
    e = m.exact_log(d)
    return e if ZZ(d) ** e == m else None


# --------------------------------------------------------------------- #
# Section 3.1.1: S-integral points on Y^2 = X^3 + sign*d^{k0}
# --------------------------------------------------------------------- #
def _s_integral_points(d, sign):
    r"""
    Compute S-integral points on Y^2 = X^3 + sign*d^{k0} for k0 = 0..5 and
    recover the solutions of x^3 + sign*d^k = y^2.

    sign = +1 : plus case (x^3 + d^k = y^2), sign = -1 : minus case
    (x^3 - d^k = y^2).

    Returns (sols, problematic_k0s).
    """
    case = _case(sign)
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
            _record_sip_failure(E0, d, k0, case=case,
                                reason=info, extra=f"minimal model {E0min}, S={list(S)}")
            _report_failure(
                _SIP_FAILURE_LABELS[status],
                case=case,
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
# MINUS case:  x^3 - d^k = y^2
# --------------------------------------------------------------------- #
def case_n_2_minus(d):
    r"""
    Solutions (x, y, d, k) of x^3 - d^k = y^2 with gcd(x, d) = 1.

    They are obtained from the S-integral points of Y^2 = X^3 - d^{k0},
    k0 = 0..5; the k0 whose S-integral points cannot be computed are added
    to ``_UNRESOLVED``.
    """
    sols, problematic = _s_integral_points(d, -1)
    _UNRESOLVED.extend((_case(-1), k0) for k0 in problematic)
    return _dedup(sols)


# --------------------------------------------------------------------- #
# PLUS case:  x^3 + d^k = y^2
# --------------------------------------------------------------------- #
def case_n_2_plus(d):
    r"""
    Solutions (x, y, d, k) of x^3 + d^k = y^2 with gcd(x, d) = 1.

    They are obtained from the S-integral points of Y^2 = X^3 + d^{k0},
    k0 = 0..5; the k0 whose S-integral points cannot be computed are added
    to ``_UNRESOLVED``.
    """
    sols, problematic = _s_integral_points(d, +1)
    _UNRESOLVED.extend((_case(+1), k0) for k0 in problematic)
    return _dedup(sols)


# --------------------------------------------------------------------- #
# drivers
# --------------------------------------------------------------------- #
def case_n_2(d):
    r"""All solutions (x, y, d, k) of x^3 +/- d^k = y^2, gcd(x, d) = 1."""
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
    Compute all solutions of x^3 +/- d^k = y^2 for a single ``d`` and capture
    the diagnostic messages printed by the sub-computations (``FAILED: ...``
    when a method fails).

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
    values of ``d`` with some residue class ``k0`` not determined by the
    S-integral points, the curves whose S-integral points could not be
    computed, the wall-clock time and the total CPU time (summed over all
    processes).  The Frey curve method for d = 70 and d = 78 is run
    separately, with ``case_n_2_Frey.py``.

    Since a single ``d`` may spawn ``mwrank`` subprocesses, every worker
    reports the CPU it used (itself plus its children) and ``main`` sums those
    figures, so the reported CPU time covers the whole computation.

    The printed output is additionally saved next to this module, in the file
    ``case_n_2_S_integral_pts.txt``.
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
        print(f"d={d}: minus (x^3-d^k=y^2): {minus}")
        print(f"       plus  (x^3+d^k=y^2): {plus}")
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
            print(f"  d={rec['d']}, case={rec['case']}, k0={rec['k0']}, curve: {rec['curve']}, "
                  f"reason: {rec['reason']}{extra}")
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
