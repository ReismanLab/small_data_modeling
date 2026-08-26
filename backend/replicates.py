"""Replicates, experimental noise, and the ceiling they impose.

Repeated measurements of the same reaction are usually treated as a nuisance to
be averaged away. They are the most useful rows in the table, because they
measure the thing no model can beat:

    pooled variance   σ̄² = Σ(nᵢ−1)·sᵢ² / Σ(nᵢ−1)          df = Σ(nᵢ−1)
    error floor       MAE_floor = σ̄·√(2/π)
    ceiling           R²_max = 1 − σ̄² / Var(y)

`R²_max` is the best R² anyone could obtain on this dataset. A model at R² 0.86
against a ceiling of 0.90 is nearly perfect and looking for more descriptors is
wasted effort; the same model against a ceiling of 0.99 has room left. Reporting
one without the other invites the wrong conclusion.

Pooled variance, not a mean of per-ligand standard deviations, because ligands
contribute unequal information. And the whole thing is suppressed below
`MIN_DF`: σ̄ from three measurements is barely an estimate, and a
precise-looking ceiling built on it is worse than none at all.
"""
from __future__ import annotations

import math

import numpy as np

MIN_DF = 5                  # below this, report nothing but the reason
Z_975 = 1.959963984540054   # two-sided 95%
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _chi2_quantile(p: float, df: int) -> float:
    """χ² quantile. Exact via scipy when available, else Wilson-Hilferty."""
    try:
        from scipy.stats import chi2
        return float(chi2.ppf(p, df))
    except Exception:
        z = Z_975 if p > 0.5 else -Z_975
        return df * (1.0 - 2.0 / (9 * df) + z * math.sqrt(2.0 / (9 * df))) ** 3


def summarise(groups, values, min_df: int = MIN_DF) -> dict:
    """Noise statistics from replicate groups.

    `groups` labels each row with the thing being repeated - normally the
    ligand, or ligand+conditions when several reactions are pooled. `values`
    are the measurements in the units being modelled (ΔΔG‡, so that σ is in
    kcal/mol and directly comparable with a model's MAE).
    """
    groups = list(groups)
    y = np.asarray(values, dtype=float)
    if len(groups) != len(y):
        raise ValueError(f"{len(groups)} group labels for {len(y)} values")

    per_group, ss, df = {}, 0.0, 0
    for g in dict.fromkeys(groups):                       # stable order
        idx = [i for i, gg in enumerate(groups) if gg == g]
        vals = y[idx]
        vals = vals[np.isfinite(vals)]
        entry = {"n": int(len(vals)),
                 "mean": float(vals.mean()) if len(vals) else None,
                 "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                 "range": (float(vals.max() - vals.min())
                           if len(vals) > 1 else None)}
        per_group[str(g)] = entry
        if len(vals) > 1:
            ss += float(((vals - vals.mean()) ** 2).sum())
            df += len(vals) - 1

    finite = y[np.isfinite(y)]
    var_y = float(finite.var(ddof=1)) if len(finite) > 1 else 0.0
    replicated = {g: e for g, e in per_group.items() if e["n"] > 1}

    out = {
        "n_rows": int(len(y)),
        "n_groups": len(per_group),
        "n_replicated_groups": len(replicated),
        "df": df,
        "variance_of_y": round(var_y, 6),
        "per_group": per_group,
        "min_df_required": min_df,
        "units": "same as the modelled outcome (kcal/mol for ΔΔG‡)",
    }

    if df < min_df:
        out.update({
            "usable": False,
            "sigma": None, "mae_floor": None, "r2_max": None,
            "message": (
                f"Only {df} degree(s) of freedom of replication "
                f"({len(replicated)} repeated group(s)); at least {min_df} are "
                f"needed before a noise floor means anything. No ceiling is "
                f"reported rather than a number nobody should trust."),
        })
        return out

    sigma2 = ss / df
    sigma = math.sqrt(sigma2)
    lo = sigma2 * df / _chi2_quantile(0.975, df)
    hi = sigma2 * df / _chi2_quantile(0.025, df)

    def r2max(s2: float) -> float | None:
        return round(1.0 - s2 / var_y, 4) if var_y > 0 else None

    out.update({
        "usable": True,
        "sigma": round(sigma, 4),
        "sigma_ci95": [round(math.sqrt(max(lo, 0.0)), 4), round(math.sqrt(hi), 4)],
        "mae_floor": round(sigma * SQRT_2_OVER_PI, 4),
        "r2_max": r2max(sigma2),
        # note the inversion: a larger σ gives a lower ceiling
        "r2_max_ci95": [r2max(hi), r2max(lo)],
        "message": (
            f"Experimental noise σ = {sigma:.3f} from {df} degrees of freedom. "
            f"No model can do better than MAE ≈ {sigma * SQRT_2_OVER_PI:.3f} or "
            f"R² ≈ {r2max(sigma2)}."),
    })
    return out


def verdict(mae: float | None, r2: float | None, noise: dict) -> dict:
    """Compare one model against the floor, in words as well as numbers."""
    if not noise.get("usable"):
        return {"comparable": False, "reason": noise.get("message")}
    floor, ceiling = noise["mae_floor"], noise["r2_max"]
    at_floor = mae is not None and mae <= floor * 1.05
    out = {
        "comparable": True,
        "mae": mae, "mae_floor": floor,
        "r2": r2, "r2_max": ceiling,
        "at_noise_floor": at_floor,
        "mae_over_floor": round(mae / floor, 2) if mae and floor else None,
    }
    if at_floor:
        out["message"] = ("At the noise floor: this model's error is within "
                          "experimental uncertainty, so any further improvement "
                          "would not be measurable with this data.")
    elif mae is not None:
        out["message"] = (f"Error is {mae / floor:.1f}× the experimental noise "
                          f"floor, so there is room to improve.")
    return out


def aggregate(groups, values, weights_from_counts: bool = True) -> dict:
    """Collapse replicates to one row per group, ready for handoff.

    ROBERT's internal cross-validation is not group-aware, so replicates are
    aggregated before it sees the data; σ stays here, computed above. Weights
    of 1/n keep a five-times-repeated ligand from outweighing a single
    measurement in anything that accepts sample weights.
    """
    groups = list(groups)
    y = np.asarray(values, dtype=float)
    order = list(dict.fromkeys(groups))
    rows = []
    for g in order:
        idx = [i for i, gg in enumerate(groups) if gg == g]
        vals = y[idx]
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            continue
        rows.append({
            "group": g,
            "value": float(vals.mean()),
            "n": int(len(vals)),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
            "weight": 1.0 / len(vals) if weights_from_counts else 1.0,
            "source_rows": idx,
        })
    return {
        "rows": rows,
        "n_in": int(len(y)),
        "n_out": len(rows),
        "n_collapsed": int(len(y)) - len(rows),
        "weighting": "1/n per group" if weights_from_counts else "equal",
    }
