"""Fit and solve Arps capacity decline from a single battery's early cycles."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


@dataclass(frozen=True)
class ArpsFit:
    """Initial capacity, initial decline per cycle, exponent, and cycle origin."""

    q0: float
    d0: float
    b: float
    start_cycle: float


def arps_rhs(_cycle, state, b):
    """Return the derivatives of capacity q and fractional decline rate D."""
    q, decline = state
    return -decline * q, -b * decline**2


def _validate_params(q0, d0, b, start_cycle):
    if not np.isfinite([q0, d0, b, start_cycle]).all():
        raise ValueError("Arps parameters and the starting cycle must be finite")
    if q0 <= 0 or d0 < 0 or not 0 <= b <= 1:
        raise ValueError("Arps requires positive q0, nonnegative d0, and 0 <= b <= 1")


def _cycles_array(cycles):
    cycles = np.asarray(cycles, dtype=float)
    if cycles.ndim != 1 or not cycles.size or not np.isfinite(cycles).all():
        raise ValueError("Provide a nonempty one-dimensional array of finite cycles")
    if np.any(np.diff(cycles) <= 0):
        raise ValueError("Cycles must be strictly increasing")
    return cycles


def _integrate(end, q0, d0, b, *, t_eval=None, event=None):
    solution = solve_ivp(
        arps_rhs,
        (0.0, end),
        (q0, d0),
        args=(b,),
        t_eval=t_eval,
        events=event,
        rtol=1e-9,
        atol=1e-11,
    )
    if not solution.success:
        raise RuntimeError(f"Arps integration failed: {solution.message}")
    return solution


def solve_arps(cycles, q0, d0, b, *, start_cycle=1.0):
    """Return capacity at the requested cycles by solving the Arps ODE.

    At start_cycle the capacity is q0 and the fractional decline rate is d0.
    Use b=0 for exponential, 0<b<1 for hyperbolic, and b=1 for harmonic.
    """
    _validate_params(q0, d0, b, start_cycle)
    elapsed = _cycles_array(cycles) - start_cycle
    if elapsed[0] < 0:
        raise ValueError("Requested cycles cannot precede the starting cycle")
    if elapsed[-1] == 0:
        return np.array([q0], dtype=float)
    return _integrate(elapsed[-1], q0, d0, b, t_eval=elapsed).y[0]


def fit_arps(cycles, capacity, q0, *, model="hyperbolic"):
    """Fit to a single battery's supplied early-cycle prefix.

    Pass cycle and Capacity from the prefix of results/cycles.csv, and its
    reference c0 as q0. Use a prefix that includes the first five valid cycles
    used by the data loader to compute c0. The fit starts at the first cycle
    supplied. The hyperbolic fit lets b vary on [0, 1], including its limiting
    exponential and harmonic cases.
    """
    fixed_exponents = {"exponential": 0.0, "hyperbolic": None, "harmonic": 1.0}
    if model not in fixed_exponents:
        raise ValueError(f"Unknown Arps model: {model!r}")
    _validate_params(q0, 0.0, 0.0, 0.0)
    cycles = _cycles_array(cycles)
    capacity = np.asarray(capacity, dtype=float)
    if capacity.shape != cycles.shape or not np.isfinite(capacity).all() or np.any(capacity <= 0):
        raise ValueError("Provide one finite, positive capacity for each cycle")

    fixed_b = fixed_exponents[model]
    min_cycles = 3 if fixed_b is None else 2
    if cycles.size < min_cycles:
        raise ValueError(f"The {model} fit requires at least {min_cycles} cycles")

    elapsed = cycles - cycles[0]
    d0 = max((np.log(q0) - np.log(capacity[-1])) / elapsed[-1], 1e-6)
    initial = [d0, 0.5] if fixed_b is None else [d0]
    upper_bounds = [np.inf, 1.0] if fixed_b is None else [np.inf]

    def residual(params):
        b = params[1] if fixed_b is None else fixed_b
        modeled = _integrate(elapsed[-1], q0, params[0], b, t_eval=elapsed).y[0]
        return (modeled - capacity) / q0

    result = least_squares(residual, initial, bounds=(0.0, upper_bounds), gtol=1e-11)
    if not result.success:
        raise RuntimeError(f"Arps fit failed: {result.message}")
    b = float(result.x[1]) if fixed_b is None else fixed_b
    return ArpsFit(float(q0), float(result.x[0]), b, float(cycles[0]))


def predict_eol(fit, *, eol_soh=0.8, max_cycle=10000.0):
    """Return the continuous cycle of the downward threshold crossing, if any.

    The crossing is a model prediction. Convert it to the required discrete
    cycle convention when comparing against labels from results/cycles.csv.
    """
    _validate_params(fit.q0, fit.d0, fit.b, fit.start_cycle)
    if not 0 < eol_soh < 1:
        raise ValueError("eol_soh must be between 0 and 1")
    if not np.isfinite(max_cycle) or max_cycle <= fit.start_cycle:
        raise ValueError("max_cycle must be finite and follow the starting cycle")

    threshold = eol_soh * fit.q0

    def crosses_eol(_cycle, state, _b):
        return state[0] - threshold

    crosses_eol.direction = -1
    crosses_eol.terminal = True
    solution = _integrate(
        max_cycle - fit.start_cycle, fit.q0, fit.d0, fit.b, event=crosses_eol,
    )
    crossings = solution.t_events[0]
    return float(fit.start_cycle + crossings[0]) if crossings.size else None
