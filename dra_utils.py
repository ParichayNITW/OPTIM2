
"""Drag reducer (DRA) helper utilities.

Adds inverse interpolation (ppm_to_dr) and keeps get_ppm_for_dr API.
"""

from __future__ import annotations

from typing import Optional

# ── Pipeline context (set by app before each optimizer run) ──────────────────
_ACTIVE_PIPELINE_CODE: Optional[str] = None


def set_pipeline(code: Optional[str]) -> None:
    """Store the active pipeline code so dispatcher context is accessible."""
    global _ACTIVE_PIPELINE_CODE
    _ACTIVE_PIPELINE_CODE = code


def get_active_pipeline() -> Optional[str]:
    """Return the currently active pipeline code, or None if not set."""
    return _ACTIVE_PIPELINE_CODE
# ─────────────────────────────────────────────────────────────────────────────

import math
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# ── Fitted saturation-curve DRA model (Apr–Oct 2025, 1 773 steady hours) ─────
# %DR  = DRmax × ppm / (K + ppm)
# DRmax = exp(P[0] + P[1]·ln(visc/6) + P[2]·ln(Q/2700))
# K     = exp(P[3] + P[4]·ln(visc/6) + P[5]·ln(Q/2700))
_P: list[float] = [
    3.595084784457421, -0.6062723906220072, 1.446521521028207,
    1.401788485595725, -0.8238553678737044, 1.560557176242614,
]
_VISC_MAX_MODEL: float = 14.0   # cSt — clamp heavier crudes to this bracket
_FLOW_MIN_MODEL: float = 2300.0
_FLOW_MAX_MODEL: float = 3300.0
_FLOW_REF_MODEL: float = 2700.0
_CURRENT_FLOW: float   = _FLOW_REF_MODEL   # updated by set_current_flow()


def set_current_flow(Q: float) -> None:
    """Set the pipeline flow rate (m³/h) for the saturation-curve DRA model.

    Call in worker.py before each solve_pipeline_with_types() so DR% uses the
    correct hourly flow. Q is clamped to the fitted range 2300–3300 m³/h.
    """
    global _CURRENT_FLOW
    _CURRENT_FLOW = max(_FLOW_MIN_MODEL, min(_FLOW_MAX_MODEL, float(Q)))


def get_current_flow() -> float:
    """Return the flow rate currently set for the saturation-curve model."""
    return _CURRENT_FLOW


def _drmax_k(visc: float, Q: float) -> tuple[float, float]:
    """Return (DRmax, K) for the saturation-curve model at visc cSt and Q m³/h."""
    q = max(_FLOW_MIN_MODEL, min(_FLOW_MAX_MODEL, Q))
    lv = math.log(visc / 6.0)
    lq = math.log(q / _FLOW_REF_MODEL)
    drmax = math.exp(_P[0] + _P[1] * lv + _P[2] * lq)
    k     = math.exp(_P[3] + _P[4] * lv + _P[5] * lq)
    return drmax, k
# ─────────────────────────────────────────────────────────────────────────────

# Mapping of viscosity (cSt) to CSV file name
DRA_CSV_FILES: Dict[float, str] = {
    1: "1 cst.csv",
    2: "2 cst.csv",
    2.5: "2.5 cst.csv",
    3: "3 cst.csv",
    3.5: "3.5 cst.csv",
    4: "4 cst.csv",
    4.5: "4.5 cst.csv",
    10: "10 cst.csv",
    15: "15 cst.csv",
    20: "20 cst.csv",
    25: "25 cst.csv",
    30: "30 cst.csv",
    35: "35 cst.csv",
    40: "40 cst.csv",
}

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the drag-reducer curves lazily at import time
DRA_CURVE_DATA: Dict[float, pd.DataFrame | None] = {}
for cst, fname in DRA_CSV_FILES.items():
    _full_path = os.path.join(_MODULE_DIR, fname)
    if os.path.exists(_full_path):
        try:
            df = pd.read_csv(_full_path)
            # Ensure required columns exist
            if "%Drag Reduction" in df.columns and "PPM" in df.columns:
                df = df[["%Drag Reduction", "PPM"]].dropna().sort_values("%Drag Reduction")
                DRA_CURVE_DATA[cst] = df.reset_index(drop=True)
            else:
                DRA_CURVE_DATA[cst] = None
        except Exception:
            DRA_CURVE_DATA[cst] = None
    else:
        DRA_CURVE_DATA[cst] = None


def _ppm_from_df(df: pd.DataFrame, dr: float) -> float:
    """Return the PPM value for ``dr`` using breakpoints in ``df``."""
    x = df['%Drag Reduction'].values.astype(float)
    y = df['PPM'].values.astype(float)
    if dr <= x[0]:
        return float(y[0])
    if dr >= x[-1]:
        return float(y[-1])
    return float(np.interp(dr, x, y))


def _dr_from_df(df: pd.DataFrame, ppm: float) -> float:
    """Return %Drag Reduction for a given ``ppm`` by inverse interpolation of ``df``."""
    x = df['%Drag Reduction'].values.astype(float)
    y = df['PPM'].values.astype(float)
    if ppm <= y[0]:
        return float(x[0])
    if ppm >= y[-1]:
        return float(x[-1])
    # Interpolate inverse: x(y)
    return float(np.interp(ppm, y, x))


def _nearest_bounds(visc: float, data: Dict[float, pd.DataFrame | None]) -> Tuple[float, float]:
    cst_list = sorted([c for c in data.keys() if data[c] is not None])
    if not cst_list:
        return (visc, visc)
    if visc <= cst_list[0]:
        return (cst_list[0], cst_list[0])
    if visc >= cst_list[-1]:
        return (cst_list[-1], cst_list[-1])
    lower = max(c for c in cst_list if c <= visc)
    upper = min(c for c in cst_list if c >= visc)
    return (lower, upper)


_DEFAULT_CURVE_SENTINEL = object()
_PPM_CACHE: Dict[tuple[float, ...], float] = {}
_DR_CACHE: Dict[tuple[float, ...], float] = {}
_PPM_BOUND_CACHE: Dict[tuple[float, ...], tuple[float, float]] = {}


def _normalise_rounding_step(step: float | None) -> float:
    """Return a validated rounding increment for PPM requirements."""

    try:
        step_value = 1.0 if step is None else float(step)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        step_value = 1.0
    if step_value <= 0.0:
        step_value = 1.0
    return step_value


def get_ppm_bounds(
    visc: float,
    dra_curve_data: Dict[float, pd.DataFrame | None] = _DEFAULT_CURVE_SENTINEL,
) -> tuple[float, float]:
    """Return the minimum and maximum PPM supported by available curves."""

    use_global = False
    if dra_curve_data is _DEFAULT_CURVE_SENTINEL or dra_curve_data is DRA_CURVE_DATA:
        dra_curve_data = DRA_CURVE_DATA
        use_global = True

    visc = float(visc)
    cache_key = _round_cache_key(visc)
    if use_global:
        cached = _PPM_BOUND_CACHE.get(cache_key)
        if cached is not None:
            return cached
    lower, upper = _nearest_bounds(visc, dra_curve_data)

    def _bounds_for(df: pd.DataFrame | None) -> tuple[float, float]:
        if df is None or df.empty:
            return (0.0, 0.0)
        ppm_vals = df["PPM"].values.astype(float)
        if ppm_vals.size == 0:
            return (0.0, 0.0)
        return (float(np.nanmin(ppm_vals)), float(np.nanmax(ppm_vals)))

    if lower not in dra_curve_data or dra_curve_data[lower] is None:
        return (0.0, 0.0)

    lower_bounds = _bounds_for(dra_curve_data[lower])
    if lower == upper:
        return lower_bounds

    upper_bounds = _bounds_for(dra_curve_data.get(upper))
    min_ppm = lower_bounds[0] if upper_bounds[0] == 0.0 else min(lower_bounds[0], upper_bounds[0])
    max_ppm = max(lower_bounds[1], upper_bounds[1])
    result = (min_ppm, max_ppm)
    if use_global:
        if len(_PPM_BOUND_CACHE) > 8192:
            _PPM_BOUND_CACHE.clear()
        _PPM_BOUND_CACHE[cache_key] = result
    return result


def _round_cache_key(*values: float, precision: int = 6) -> tuple[float, ...]:
    """Return a tuple suitable for memoisation keyed by rounded ``values``."""

    return tuple(round(float(val), precision) for val in values)


def _compute_ppm_for_dr(
    visc: float,
    dr: float,
    dra_curve_data: Dict[float, pd.DataFrame | None],
    rounding_step: float | None = None,
) -> float:
    """Internal helper implementing :func:`get_ppm_for_dr` without caching."""

    visc = float(visc)
    lower, upper = _nearest_bounds(visc, dra_curve_data)
    if lower not in dra_curve_data or dra_curve_data[lower] is None:
        return 0.0

    step_value = _normalise_rounding_step(rounding_step)

    def round_ppm(val: float) -> float:
        """Round ``val`` up to the next multiple of ``step_value``."""

        if val <= 0.0:
            return 0.0
        quotient = val / step_value
        nearest = round(quotient)
        if math.isclose(quotient, nearest, rel_tol=1e-9, abs_tol=1e-9):
            return nearest * step_value
        return math.ceil(quotient) * step_value

    if lower == upper:
        return round_ppm(_ppm_from_df(dra_curve_data[lower], dr))

    df_lower = dra_curve_data[lower]
    df_upper = dra_curve_data[upper]
    ppm_lower = _ppm_from_df(df_lower, dr)
    ppm_upper = _ppm_from_df(df_upper, dr)
    ppm_interp = np.interp(visc, [lower, upper], [ppm_lower, ppm_upper])
    return round_ppm(float(ppm_interp))


def get_ppm_for_dr(
    visc: float,
    dr: float,
    dra_curve_data: Dict[float, pd.DataFrame | None] = _DEFAULT_CURVE_SENTINEL,
    rounding_step: float | None = None,
) -> float:
    """Return the DRA ppm required to achieve ``dr`` % drag reduction.

    Uses the fitted saturation-curve model by default (the global data path).
    Falls back to the CSV-interpolation path only when a custom
    ``dra_curve_data`` dict is supplied (e.g. unit tests with mock data).
    PPM is rounded up to the next multiple of ``rounding_step`` (default 1 ppm).
    """
    step_value = _normalise_rounding_step(rounding_step)

    # Custom data → keep legacy CSV path for backward compatibility
    if dra_curve_data is not _DEFAULT_CURVE_SENTINEL and dra_curve_data is not DRA_CURVE_DATA:
        return _compute_ppm_for_dr(visc, dr, dra_curve_data, step_value)

    # Saturation-curve analytical inverse: ppm = dr·K / (DRmax - dr)
    if dr <= 0:
        return 0.0
    v = min(float(visc), _VISC_MAX_MODEL)
    drmax, k = _drmax_k(v, _CURRENT_FLOW)
    if dr >= drmax:
        # Target exceeds model maximum — return ppm at 99.9 % of DRmax
        dr_use = drmax * 0.999
    else:
        dr_use = float(dr)
    ppm_raw = dr_use * k / (drmax - dr_use)
    if ppm_raw <= 0.0:
        return 0.0
    quotient = ppm_raw / step_value
    nearest = round(quotient)
    if math.isclose(quotient, nearest, rel_tol=1e-9, abs_tol=1e-9):
        return nearest * step_value
    return math.ceil(quotient) * step_value


def _compute_dr_for_ppm(
    visc: float,
    ppm: float,
    dra_curve_data: Dict[float, pd.DataFrame | None],
) -> float:
    """Internal helper implementing :func:`get_dr_for_ppm` without caching."""

    visc = float(visc)
    lower, upper = _nearest_bounds(visc, dra_curve_data)
    if lower not in dra_curve_data or dra_curve_data[lower] is None:
        return 0.0

    if lower == upper:
        return _dr_from_df(dra_curve_data[lower], ppm)

    df_lower = dra_curve_data[lower]
    df_upper = dra_curve_data[upper]
    dr_lower = _dr_from_df(df_lower, ppm)
    dr_upper = _dr_from_df(df_upper, ppm)
    dr_interp = np.interp(visc, [lower, upper], [dr_lower, dr_upper])
    return float(dr_interp)


def get_dr_for_ppm(
    visc: float,
    ppm: float,
    dra_curve_data: Dict[float, pd.DataFrame | None] = _DEFAULT_CURVE_SENTINEL,
) -> float:
    """Return % Drag Reduction for a given DRA dose (ppm) and viscosity (cSt).

    Uses the fitted saturation-curve model by default (the global data path).
    Falls back to the CSV-interpolation path only when a custom
    ``dra_curve_data`` dict is supplied (e.g. unit tests with mock data).
    Viscosity above 14 cSt is clamped to 14 cSt (model fitting range).
    """
    # Custom data → keep legacy CSV path for backward compatibility
    if dra_curve_data is not _DEFAULT_CURVE_SENTINEL and dra_curve_data is not DRA_CURVE_DATA:
        return _compute_dr_for_ppm(visc, ppm, dra_curve_data)

    # Saturation-curve model
    if ppm <= 0:
        return 0.0
    v = min(float(visc), _VISC_MAX_MODEL)
    drmax, k = _drmax_k(v, _CURRENT_FLOW)
    return drmax * ppm / (k + ppm)


def compute_drag_reduction(visc: float, ppm: float) -> float:
    """Return effective % drag reduction for ``ppm`` at viscosity ``visc``."""
    if ppm <= 0:
        return 0.0
    return get_dr_for_ppm(visc, ppm)


__all__ = [
    "DRA_CSV_FILES",
    "DRA_CURVE_DATA",
    "get_ppm_for_dr",
    "get_dr_for_ppm",
    "compute_drag_reduction",
    "set_current_flow",
    "get_current_flow",
]
