r"""
Integer solutions of the equations

    y^2 - d^k = x^3   (minus case, Section 3.1.1)
    y^2 + d^k = x^3   (plus  case, Section 3.1.2)

for 2 <= d <= D_BOUND, d not a perfect power, k >= 1, gcd(x, d) = 1.
These are the n = 2 solutions of the Cubic Lebesgue-Nagell equation
x^3 +/- d^k = y^n of [Cazorla Garcia, Koutsianas, "Cubic Lebesgue-Nagell
equations"].

Method: writing k = 6*lambda + k0 (k0 = 0..5), a solution (x0, y0)
corresponds to the S-integral point (X, Y) = (x0/d^(2 lambda), y0/d^(3 lambda))
on the Mordell curve Y^2 = X^3 +/- d^{k0}, where S = {p : p | d}.

This version uses only the S-integral points of these Mordell curves.  There
is no fallback to the explicit methods of Sections 3.1.1/3.1.2 (Thue-Mahler
equations and reducible cubic forms): when the S-integral points of a curve
cannot be computed, the solutions with k = k0 (mod 6) are not determined, and
the pair (d, k0) is reported as problematic.  The purpose is to find the
values of d for which the S-integral points alone do not suffice.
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

# Label of the failing method in the warnings, for each status returned by
# :func:`utils.s_integral_points`.
_SIP_FAILURE_LABELS = {
    "basis": "Mordell-Weil basis",
    "timeout": "S-integral points (timeout)",
    "failure": "S-integral points",
}


def _record_sip_failure(curve, d, k0=None, reason="failure", extra=""):
    r"""
    Record an elliptic curve whose S-integral points could not be computed.

    The record keeps the curve (its printed equation and a-invariants), the
    corresponding ``d`` and residue class ``k0`` (when available), and the
    reason (Mordell-Weil basis not determined, timeout or failure of the
    S-integral points computation).  The records are returned by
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
        "reason": reason,
        "extra": extra,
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
      ``"S-integral points (timeout)"``, ``"S-integral points"`` or
      ``"unexpected error"``).
    - ``case``   -- ``"minus"`` (``y^2 - d^k = x^3``) or ``"plus"``
      (``y^2 + d^k = x^3``), or ``None``.
    - ``k``      -- ``"even"``, ``"odd"`` or ``None``.
    - ``k0``     -- a residue class, an iterable of residue classes, or
      ``None``.
    - ``info``   -- extra information (the equation or curve involved).

    The single printed line is what :func:`main` collects as a warning.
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
# primary method: S-integral points on Y^2 = X^3 + sign*d^{k0}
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
            _record_sip_failure(E0, d, k0, reason=info,
                                extra=f"minimal model {E0min}, S={list(S)}")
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
# MINUS case (Section 3.1.1):  y^2 - d^k = x^3
# --------------------------------------------------------------------- #
def case_n_2_minus(d):
    r"""
    Solutions (x, y, d, k) of y^2 - d^k = x^3 with gcd(x, d) = 1, obtained
    from the S-integral points of Y^2 = X^3 + d^{k0}, k0 = 0..5.

    The solutions with k = k0 (mod 6) are missing for every k0 whose curve
    could not be handled; those curves are recorded and reported.
    """
    sols, _ = _s_integral_points(d, +1)
    return _dedup(sols)


# --------------------------------------------------------------------- #
# PLUS case (Section 3.1.2):  y^2 + d^k = x^3
# --------------------------------------------------------------------- #
def case_n_2_plus(d):
    r"""
    Solutions (x, y, d, k) of y^2 + d^k = x^3 with gcd(x, d) = 1, obtained
    from the S-integral points of Y^2 = X^3 - d^{k0}, k0 = 0..5.

    The solutions with k = k0 (mod 6) are missing for every k0 whose curve
    could not be handled; those curves are recorded and reported.
    """
    sols, _ = _s_integral_points(d, -1)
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
    the diagnostic messages printed when some sub-computation fails.

    Returns ``(d, minus_solutions, plus_solutions, warnings, cpu_seconds,
    failures)``, where ``cpu_seconds`` is the CPU time spent on this ``d``
    (including child processes such as ``mwrank``) and ``failures`` lists the
    elliptic curves whose S-integral points could not be computed.
    """

    cpu0 = _cpu_seconds()
    buf = io.StringIO()
    minus, plus = [], []
    _SIP_FAILURES.clear()
    with contextlib.redirect_stdout(buf):
        for case, fn in (("minus", case_n_2_minus), ("plus", case_n_2_plus)):
            try:
                sols = fn(d)
            except Exception as exc:               # pragma: no cover
                _report_failure("unexpected error", case=case, info=f"d={d}, " + repr(exc))
                continue
            if case == "minus":
                minus = sols
            else:
                plus = sols
    warnings = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    failures = list(_SIP_FAILURES)
    return (d, minus, plus, warnings, _cpu_seconds() - cpu0, failures)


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

    Results are printed in increasing order of ``d``; at the end the values
    of ``d`` for which some sub-computation failed are listed, together with
    the wall-clock time and the total CPU time (summed over all processes).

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

    def report(d, minus, plus, warnings, failures):
        results[d] = (minus, plus, warnings, failures)
        for w in warnings:
            print(f"       WARNING: {w}")
        print(f"d={d}: minus (y^2-d^k=x^3): {minus}")
        print(f"       plus  (y^2+d^k=x^3): {plus}")
        if warnings:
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
            for (d, minus, plus, warnings, cpu, failures) in pool.imap(_solve_d_worker, ds):
                cpu_worker += cpu
                report(d, minus, plus, warnings, failures)
        # The workers report their own CPU (including mwrank subprocesses);
        # add the parent's own time spent orchestrating them.
        cpu_total = cpu_worker + (_self_cpu_seconds() - cpu_parent0)
    else:
        for d in ds:
            d, minus, plus, warnings, cpu, failures = _solve_d_worker(d)
            cpu_worker += cpu
            report(d, minus, plus, warnings, failures)
        cpu_total = cpu_worker

    real = time.perf_counter() - t0

    print()
    print(f"Number of d values: {len(ds)}")
    print(f"Cases not fully solved: {sorted(unsolved)}")
    if failed_curves:
        print(f"S-integral points not computed for {len(failed_curves)} curve(s):")
        for rec in sorted(failed_curves, key=lambda r: (r["d"], r["k0"])):
            extra = f" ({rec['extra']})" if rec["extra"] else ""
            print(f"  d={rec['d']}, k0={rec['k0']}, curve: {rec['curve']}, "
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
