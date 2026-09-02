"""A first pass over the descriptor table, before any modelling.

Two filters, both **unsupervised** - they never look at the outcome:

1. **Near-zero variance, by two rules, because "zero" and "close to zero" are
   different failures.** Both are unit-free, and **the survivors come back
   unscaled** - scaling belongs to the modelling preprocessing, which is fitted
   inside each fold.

   - *Effectively constant*: the column's range is negligible against its own
     magnitude, `max - min <= constant_tol * (|median| + 1)`. This is the "zero
     variance" case, and it catches the descriptor that is 3.5 for every ligand
     and the one that is 3.5 plus 1e-9 of numerical noise.
   - *Degenerate distribution*: the variance of the column after **min-max**
     scaling to [0, 1] falls below `min_variance`. This is the tuneable "close to
     zero" case. Min-max is the right scaling for it because a *z-score* sets
     every variance to exactly 1 and could never drop anything, and a raw
     variance would drop a good charge descriptor in electrons while keeping a
     constant measured in thousands.

   The two are not redundant and neither subsumes the other, which cost a
   rewrite to notice: min-max scaling **normalises flatness away**. A column of
   1e-9 noise around 3.5 spreads across the full [0, 1] after scaling and comes
   out with variance 0.048 - indistinguishable from a real descriptor. So the
   scaled variance detects a *spike* (most of the mass at one value, as in a
   descriptor that is zero for all but two ligands) and says nothing about
   magnitude; the range rule detects magnitude and says nothing about shape.

2. **Correlation.** The greedy walk: keep a descriptor, drop any later one whose
   |r| with an already-kept descriptor exceeds the threshold. Which keeper each
   dropped column duplicated is recorded, so refinement can put it back.

`curve()` answers the question the threshold actually raises - how many
descriptors survive at each setting - without running anything else.

**Why this is separate from `workflows.Preprocessor`, and what it costs.** The
preprocessing in a workflow is fitted on the training rows of each fold and
applied to the rest, so nothing about the held-out rows reaches the model. This
pass runs once, over every row, before any split. That is a deliberate trade and
it is not free: the *descriptor values* of the hold-out rows influence which
columns exist. It cannot leak the outcome - neither filter sees y - so it cannot
manufacture a correlation, which is why the same argument already licenses the
unsupervised preprocessing inside `validity.y_randomisation`. But a variance or
correlation estimate computed on 30 rows including the 4 you plan to predict is
not quite an honest out-of-sample filter, and on a 17-ligand dataset "not quite"
is worth writing down. Pass `fit_rows` if you want it fitted on a
subset - the training rows, say; every run records which rows it used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# A descriptor that varies this little after min-max scaling carries no
# information any model here could use; 1e-4 corresponds to a standard deviation
# of 1% of the column's own range.
DEFAULT_MIN_VARIANCE = 1e-4
DEFAULT_MAX_CORRELATION = 0.95
# A column whose whole range is this small relative to its own magnitude is a
# constant with rounding on it, whatever its scaled variance says.
DEFAULT_CONSTANT_TOL = 1e-8


def one_row_per_molecule(ligands) -> list[int]:
    """The first row index of each distinct molecule, in first-seen order.

    Both filters here are estimates over rows, and with replicates kept a molecule
    contributes as many rows as it has measurements - so a molecule measured twice
    counts twice toward every variance and every correlation, while one measured
    once counts once. The descriptor rows of a molecule are **identical** (they come
    from one library lookup keyed on canonical SMILES), so those extra rows carry no
    information about the descriptors at all: they only reweight the statistic
    toward the molecules that happen to have been repeated, and inflate the
    effective sample size the |r| is judged on.

    Deduplicating is therefore not an approximation, it is the correct estimate.
    """
    seen: dict[str, int] = {}
    for i, lg in enumerate(ligands):
        key = str(lg)
        if key not in seen:
            seen[key] = i
    return list(seen.values())


def _minmax(df: pd.DataFrame) -> pd.DataFrame:
    """Each column to [0, 1]. A constant column becomes all zeros."""
    lo = df.min()
    span = df.max() - lo
    span = span.where(span.abs() >= 1e-12, 1.0)
    return (df - lo) / span


def scaled_variances(df: pd.DataFrame) -> pd.Series:
    """Variance after min-max scaling: detects a spike, not a small magnitude.

    A uniformly spread column lands near 1/12 = 0.083; a column with most of its
    mass at one value lands well below that. An effectively constant column also
    lands near 0.083, because min-max scaling stretches its noise to fill [0, 1] -
    that case is `relative_ranges`' job, not this one.
    """
    if df.shape[1] == 0:
        return pd.Series(dtype=float)
    v = _minmax(df.astype(float)).var(ddof=0)
    return v.fillna(0.0)


def relative_ranges(df: pd.DataFrame) -> pd.Series:
    """(max - min) / (|median| + 1) per column: is this a constant with noise on it?

    The +1 keeps a descriptor centred on zero - most charges - from dividing by
    almost nothing and looking infinitely variable.
    """
    if df.shape[1] == 0:
        return pd.Series(dtype=float)
    d = df.astype(float)
    span = (d.max() - d.min()).abs()
    scale = d.median().abs() + 1.0
    return (span / scale).fillna(0.0)


def _greedy_correlated(corr: np.ndarray, cols: list[str], thr: float
                       ) -> tuple[list[str], dict[str, tuple[str, float]]]:
    """Walk the columns in order; drop any that duplicates an earlier keeper.

    Takes a precomputed |r| matrix so that `curve()` can sweep many thresholds
    without recomputing it - which is the whole cost on 512 descriptors.
    """
    keep_pos: list[int] = []
    drop: list[str] = []
    twin: dict[str, tuple[str, float]] = {}
    for j, c in enumerate(cols):
        above = [k for k in keep_pos if corr[j, k] > thr]
        if above:
            best = max(above, key=lambda k: corr[j, k])
            drop.append(c)
            twin[c] = (cols[best], float(corr[j, best]))
        else:
            keep_pos.append(j)
    return drop, twin


def _abs_corr(df: pd.DataFrame) -> np.ndarray:
    a = df.to_numpy(float)
    if a.shape[1] < 2:
        return np.ones((a.shape[1], a.shape[1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(a, rowvar=False)
    return np.nan_to_num(np.abs(c))


def curve(df: pd.DataFrame, min_variance: float = DEFAULT_MIN_VARIANCE,
          thresholds: list[float] | None = None,
          include: float | None = None,
          fit_rows: np.ndarray | None = None) -> dict:
    """How many descriptors survive at each correlation threshold.

    Returned per point: the threshold, `independence` = 1 - threshold (how much
    of a column's variation has to be its own), and the count. The variance
    filter is applied first, since it changes the pool the correlation filter
    walks over.

    `include` adds one threshold to the grid exactly. Without it the chosen
    threshold falls between two grid points 0.025 apart while the count shown
    beside the plot is computed at the exact value, so the marker sat off the
    curve and the two numbers disagreed by a few descriptors for no reason.
    """
    df = df.astype(float)
    # Same basis as `apply`, or the curve would answer a different question from
    # the count in the box beside it.
    basis = df if fit_rows is None else df.iloc[np.asarray(fit_rows, dtype=int)]
    var = scaled_variances(basis)
    rng_rel = relative_ranges(basis)
    kept_var = [c for c in df.columns
                if rng_rel.get(c, 0.0) > DEFAULT_CONSTANT_TOL
                and var.get(c, 0.0) >= float(min_variance)]
    sub = basis[kept_var]
    corr = _abs_corr(sub)
    cols = list(sub.columns)

    if thresholds is None:
        thresholds = [round(t, 3) for t in np.arange(0.50, 1.0001, 0.025)]
    if include is not None:
        thresholds = sorted(set(thresholds) | {round(float(include), 4)})
    points = []
    for thr in thresholds:
        drop, _ = _greedy_correlated(corr, cols, float(thr))
        points.append({"threshold": float(thr),
                       "independence": round(1.0 - float(thr), 3),
                       "n_kept": len(cols) - len(drop),
                       "n_dropped": len(drop)})
    return {
        "n_in": int(df.shape[1]),
        "n_rows": int(df.shape[0]),
        "n_rows_used": int(basis.shape[0]),
        "min_variance": float(min_variance),
        "n_after_variance": len(kept_var),
        "n_dropped_by_variance": int(df.shape[1] - len(kept_var)),
        "points": points,
    }


def variance_curve(df: pd.DataFrame,
                   thresholds: list[float] | None = None) -> dict:
    """The same question for the variance threshold, on a log grid."""
    df = df.astype(float)
    var = scaled_variances(df)
    if thresholds is None:
        thresholds = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.05, 0.1]
    alive = relative_ranges(df) > DEFAULT_CONSTANT_TOL
    return {
        "n_in": int(df.shape[1]),
        "n_effectively_constant": int((~alive).sum()),
        "points": [{"threshold": float(t),
                    "n_kept": int(((var >= float(t)) & alive).sum())}
                   for t in thresholds],
        "smallest": {c: round(float(v), 8)
                     for c, v in var[alive].nsmallest(12).items()},
    }


def apply(df: pd.DataFrame, min_variance: float = DEFAULT_MIN_VARIANCE,
          max_correlation: float | None = DEFAULT_MAX_CORRELATION,
          fit_rows: np.ndarray | None = None,
          constant_tol: float = DEFAULT_CONSTANT_TOL) -> tuple[pd.DataFrame, dict]:
    """Run both filters and return the surviving, **unscaled** descriptors.

    `fit_rows` restricts which rows the variance and correlation are computed on
    while still filtering the whole table - use it to fit the pass on training
    rows only. Default is every row, which is what "a first pass over the
    descriptor table" means, and the record says so either way.
    """
    df = df.astype(float)
    basis = df if fit_rows is None else df.iloc[np.asarray(fit_rows, dtype=int)]
    record: dict = {
        "n_in": int(df.shape[1]),
        "n_rows_total": int(df.shape[0]),
        "n_rows_used": int(basis.shape[0]),
        "fitted_on": ("every row" if fit_rows is None
                      else f"{len(fit_rows)} rows, one per molecule"
                      if len(fit_rows) < df.shape[0] else "every row"),
        "unsupervised": True,
        "note": "Neither filter sees the outcome, so neither can manufacture a "
                "correlation. Both do see the descriptor values of rows you will "
                "later hold out.",
        "min_variance": float(min_variance),
        "max_correlation": None if max_correlation is None else float(max_correlation),
    }

    var = scaled_variances(basis)
    rng_rel = relative_ranges(basis)
    dropped_const = [c for c in df.columns
                     if rng_rel.get(c, 0.0) <= float(constant_tol)]
    dropped_spike = [c for c in df.columns
                     if c not in set(dropped_const)
                     and var.get(c, 0.0) < float(min_variance)]
    dropped_var = dropped_const + dropped_spike
    cols = [c for c in df.columns if c not in set(dropped_var)]
    record["constant_tol"] = float(constant_tol)
    record["dropped_effectively_constant"] = dropped_const
    record["dropped_degenerate_distribution"] = dropped_spike
    record["dropped_near_zero_variance"] = dropped_var
    record["n_dropped_effectively_constant"] = len(dropped_const)
    record["n_dropped_degenerate_distribution"] = len(dropped_spike)
    record["n_dropped_near_zero_variance"] = len(dropped_var)
    record["n_after_variance"] = len(cols)
    record["variance_of_dropped"] = {c: round(float(var.get(c, 0.0)), 10)
                                     for c in dropped_var[:50]}
    record["relative_range_of_dropped"] = {
        c: float(f"{rng_rel.get(c, 0.0):.3g}") for c in dropped_const[:50]}

    if max_correlation is not None and len(cols) > 1:
        corr = _abs_corr(basis[cols])
        dropped_corr, twin = _greedy_correlated(corr, cols, float(max_correlation))
        cols = [c for c in cols if c not in set(dropped_corr)]
        record["dropped_correlated"] = dropped_corr
        record["n_dropped_correlated"] = len(dropped_corr)
        record["twin_of"] = {d: k for d, (k, _r) in twin.items()}
        record["twin_r"] = {d: round(r, 4) for d, (_k, r) in twin.items()}
    else:
        record["dropped_correlated"] = []
        record["n_dropped_correlated"] = 0
        record["twin_of"] = {}
        record["twin_r"] = {}

    record["n_out"] = len(cols)
    record["kept_columns"] = cols
    if not cols:
        raise ValueError(
            f"The first-pass filter removed every one of the {df.shape[1]} "
            f"descriptors: {len(dropped_const)} as effectively constant, "
            f"{len(dropped_spike)} for a near-zero scaled variance (below "
            f"{min_variance}) and {record['n_dropped_correlated']} as correlated "
            f"above {max_correlation}. Lower the variance threshold, raise the "
            f"correlation threshold, or switch the pass off.")
    return df[cols], record
