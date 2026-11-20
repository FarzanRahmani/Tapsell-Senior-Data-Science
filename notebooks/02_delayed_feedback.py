# %% [markdown]
# # Q2: Delayed feedback and the 6000-time cutoff
#
# This notebook investigates why rates trained at time 6000 differ from the
# eventual full-data conversion rates.  The operational cutoff is defined
# precisely: an impression belongs to the training cohort when
# `impression_time < 6000`, and its conversion is observable at that cutoff
# only when `conversion_time <= 6000`.  The one impression at exactly 6000 is
# excluded from the primary analysis and is included in a boundary sensitivity
# check.

# %%
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

CUTOFF: int = 6000
CREATIVES: tuple[int, ...] = (0, 1)
FIGURE_DPI: int = 160


# %% [markdown]
# ## Reproducible setup and path discovery
#
# The source is executable from the repository root, from `notebooks/`, or
# from another descendant directory.  Root discovery is based on the presence
# of `datasets/Q2.csv`, so no machine-specific absolute path is required.


# %%
def discover_root(start: Path | None = None) -> Path:
    """Return the nearest ancestor containing the Q2 dataset."""
    origin: Path = (start or Path.cwd()).resolve()
    candidates: tuple[Path, ...] = (origin, *origin.parents)
    for candidate in candidates:
        if (candidate / "datasets" / "Q2.csv").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find datasets/Q2.csv in the current directory or its ancestors."
    )


def load_data(root: Path) -> pd.DataFrame:
    """Load and validate Q2, returning a clean typed event table."""
    path: Path = root / "datasets" / "Q2.csv"
    data: pd.DataFrame = pd.read_csv(path)
    data = data.rename(columns={"Unnamed: 0": "event_id"})
    required: tuple[str, ...] = (
        "event_id",
        "winner",
        "conversions",
        "impression_time",
        "conversion_time",
    )
    missing: set[str] = set(required).difference(data.columns)
    if missing:
        raise ValueError(f"Q2.csv is missing required columns: {sorted(missing)}")
    if data.empty or data[list(required[:-1])].isna().any().any():
        raise ValueError(
            "Q2 needs nonmissing IDs, actions, outcomes and impression times."
        )
    for column in required[:-1]:
        values = pd.to_numeric(data[column], errors="raise")
        if (
            not np.isfinite(values).all()
            or not np.equal(values, np.floor(values)).all()
        ):
            raise ValueError(f"{column} must contain finite integer values.")
    if not data["event_id"].is_unique:
        raise ValueError("Duplicate impression IDs would double-count feedback.")
    if not data["conversions"].isin([0, 1]).all():
        raise ValueError("Conversion labels must be binary.")
    data = data[list(required)].sort_values("event_id").reset_index(drop=True)
    data["winner"] = data["winner"].astype(int)
    data["conversions"] = data["conversions"].astype(int)
    data["impression_time"] = data["impression_time"].astype(int)
    data["conversion_time"] = pd.to_numeric(data["conversion_time"], errors="coerce")
    if data.loc[data["conversions"].eq(0), "conversion_time"].notna().any():
        raise ValueError("Non-conversions unexpectedly have an event time.")
    if not np.isfinite(data.loc[data["conversions"].eq(1), "conversion_time"]).all():
        raise ValueError("Conversions require finite event times.")
    invalid_conversion_rows: pd.Series = (
        data["conversions"].eq(1) & data["conversion_time"].isna()
    )
    if invalid_conversion_rows.any():
        raise ValueError("Every conversion must have a conversion_time.")
    data["delay"] = data["conversion_time"] - data["impression_time"]
    invalid_delay_rows: pd.Series = data["conversions"].eq(1) & data["delay"].lt(0)
    if invalid_delay_rows.any():
        raise ValueError("Conversion delays must be non-negative.")
    observed_creatives: tuple[int, ...] = tuple(sorted(data["winner"].unique()))
    if observed_creatives != CREATIVES:
        raise ValueError(f"Expected creatives {CREATIVES}, found {observed_creatives}.")
    return data


def rate(successes: int, trials: int) -> float:
    """Return a finite proportion, or zero when a cell has no trials."""
    return float(successes / trials) if trials else 0.0


def wilson_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    """Return the two-sided Wilson interval for a binomial proportion."""
    if trials <= 0:
        return (0.0, 0.0)
    proportion: float = successes / trials
    denominator: float = 1.0 + z**2 / trials
    center: float = (proportion + z**2 / (2.0 * trials)) / denominator
    radius: float = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / trials + z**2 / (4.0 * trials**2))
        / denominator
    )
    return (max(0.0, center - radius), min(1.0, center + radius))


def make_audit(data: pd.DataFrame) -> dict[str, Any]:
    """Summarize schema, cardinality, missingness, and timing validity."""
    conversion_rows: pd.Series = data["conversions"].eq(1)
    return {
        "rows": int(len(data)),
        "columns": [str(column) for column in data.columns],
        "creative_values": [int(value) for value in sorted(data["winner"].unique())],
        "conversion_rows": int(conversion_rows.sum()),
        "non_conversion_rows": int((~conversion_rows).sum()),
        "missing_conversion_time": int(data["conversion_time"].isna().sum()),
        "missing_conversion_time_among_conversions": int(
            (conversion_rows & data["conversion_time"].isna()).sum()
        ),
        "negative_delays_among_conversions": int(
            (conversion_rows & data["delay"].lt(0)).sum()
        ),
        "impression_time_min": int(data["impression_time"].min()),
        "impression_time_max": int(data["impression_time"].max()),
        "conversion_time_min": float(data["conversion_time"].min()),
        "conversion_time_max": float(data["conversion_time"].max()),
        "duplicate_impression_ids": int(data["event_id"].duplicated().sum()),
    }


# %%
ROOT = discover_root()
OUTPUT_DIR = ROOT / "artifacts"
OUTPUT_DIR.mkdir(exist_ok=True)
data = load_data(ROOT)
audit = make_audit(data)
display(pd.DataFrame([audit]).T.rename(columns={0: "observed"}))

# %% [markdown]
# ## 1. Reconstruct labels available at the training cutoff
#
# Let $Y$ be eventual conversion, $T$ impression time, and $D$ delay given a
# conversion. The training cohort has $T<6000$, and its observed label is
# $Z=\mathbf1\{Y=1,T+D\le6000\}$. Ordinary binary training estimates
# $P(Z=1\mid T,x)=p(T,x)F_D(6000-T\mid Y=1,T,x)$, rather than eventual $p(T,x)$.
# Unknown future outcomes are pending, rather than finalized negatives.
# Eventual labels below are retrospective diagnostics unavailable at training.


# %%
def make_cutoff_table(
    data: pd.DataFrame, cutoff: int, inclusive: bool = False
) -> pd.DataFrame:
    """Compute cutoff-observed rates for either strict or inclusive impressions."""
    impression_mask: pd.Series = (
        data["impression_time"].le(cutoff)
        if inclusive
        else data["impression_time"].lt(cutoff)
    )
    observed: pd.Series = (
        impression_mask
        & data["conversions"].eq(1)
        & data["conversion_time"].le(cutoff).fillna(False)
    )
    rows: list[dict[str, Any]] = []
    for creative in CREATIVES:
        creative_mask: pd.Series = data["winner"].eq(creative)
        trials: int = int((creative_mask & impression_mask).sum())
        observed_conversions: int = int((creative_mask & observed).sum())
        eventual_conversions: int = int(
            (creative_mask & impression_mask & data["conversions"].eq(1)).sum()
        )
        rows.append(
            {
                "creative": creative,
                "impressions": trials,
                "observed_conversions": observed_conversions,
                "eventual_pre_cutoff_conversions": eventual_conversions,
                "observed_rate": rate(observed_conversions, trials),
                "eventual_pre_cutoff_rate": rate(eventual_conversions, trials),
                "boundary_definition": "impression <= cutoff"
                if inclusive
                else "impression < cutoff",
            }
        )
    return pd.DataFrame(rows)


def make_full_table(data: pd.DataFrame) -> pd.DataFrame:
    """Compute eventual conversion rates over every impression in the file."""
    rows: list[dict[str, Any]] = []
    for creative in CREATIVES:
        creative_mask: pd.Series = data["winner"].eq(creative)
        trials: int = int(creative_mask.sum())
        conversions: int = int((creative_mask & data["conversions"].eq(1)).sum())
        rows.append(
            {
                "creative": creative,
                "impressions": trials,
                "conversions": conversions,
                "full_rate": rate(conversions, trials),
            }
        )
    return pd.DataFrame(rows)


# %%
cutoff = make_cutoff_table(data, CUTOFF)
inclusive = make_cutoff_table(data, CUTOFF, inclusive=True)
full = make_full_table(data)
display(Markdown("**Training snapshot (strict cutoff)**"))
display(cutoff)
display(Markdown("**Full dataset eventual rates (retrospective)**"))
display(full)
display(Markdown("**Sensitivity: include the impression at exactly time 6000**"))
display(inclusive)
assert [round(value, 5) for value in cutoff.observed_rate] == [0.00357, 0.00446]
assert [round(value, 5) for value in full.full_rate] == [0.00770, 0.00750]

# %% [markdown]
# ## 2. Decompose the discrepancy on the same cohort
#
# The exact identity is
# $$p_{all}-p_{observed}=(p_{pre,eventual}-p_{observed})
#                       +(p_{all}-p_{pre,eventual}).$$
# The first term measures delayed positives within the training cohort; the
# second measures cohort composition/sampling differences. It is not, by itself,
# evidence of temporal drift. Comparing different cohorts confounds the diagnosis.


# %%
def make_decomposition(data: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Decompose full-minus-cutoff rate into delay and cohort-mix components."""
    strict: pd.DataFrame = make_cutoff_table(data, cutoff, inclusive=False)
    full: pd.DataFrame = make_full_table(data)
    rows: list[dict[str, Any]] = []
    for creative in CREATIVES:
        cutoff_row: pd.Series = strict.loc[strict["creative"].eq(creative)].iloc[0]
        full_row: pd.Series = full.loc[full["creative"].eq(creative)].iloc[0]
        cutoff_rate: float = float(cutoff_row["observed_rate"])
        pre_eventual_rate: float = float(cutoff_row["eventual_pre_cutoff_rate"])
        full_rate: float = float(full_row["full_rate"])
        rows.append(
            {
                "creative": creative,
                "cutoff_observed_rate": cutoff_rate,
                "pre_cutoff_eventual_rate_oracle": pre_eventual_rate,
                "full_eventual_rate": full_rate,
                "delay_gap_within_pre_cutoff": pre_eventual_rate - cutoff_rate,
                "cohort_mix_gap": full_rate - pre_eventual_rate,
                "full_minus_cutoff_gap": full_rate - cutoff_rate,
                "decomposition_check": (
                    pre_eventual_rate - cutoff_rate + full_rate - pre_eventual_rate
                ),
            }
        )
    return pd.DataFrame(rows)


# %%
decomposition = make_decomposition(data, CUTOFF)
np.testing.assert_allclose(
    decomposition.full_minus_cutoff_gap,
    decomposition.delay_gap_within_pre_cutoff + decomposition.cohort_mix_gap,
    rtol=1e-12,
)
display(decomposition)
coverage = cutoff[
    ["creative", "observed_conversions", "eventual_pre_cutoff_conversions"]
].copy()
coverage["pending_conversions_retrospective"] = (
    coverage.eventual_pre_cutoff_conversions - coverage.observed_conversions
)
coverage["observable_fraction_retrospective"] = (
    coverage.observed_conversions / coverage.eventual_pre_cutoff_conversions
)
display(coverage)
display(
    Markdown(
        "The two observed feedback fractions are almost equal (about 48%). "
        "Delayed observation explains underestimation, while cohort composition "
        "contributes to the ordering change between the snapshot and the full data. "
        "Neither small difference between creatives establishes a population ranking."
    )
)

# %% [markdown]
# ## 3. Maturity and the cost of discarding recent traffic
#
# At cutoff, keep only impressions at least $w$ time units old, for multiple
# prespecified $w$. Counts and observed rates use only information available at
# cutoff. Wilson intervals describe sampling uncertainty in the *observed*
# rate under independent requests; they do not correct incomplete feedback.
# Oracle coverage uses future labels and is diagnostic only. Choosing $w$ from
# this future information would leak labels; production tuning needs earlier
# mature cohorts. With just 76 eventual conversions, flexible survival/cure
# models would be fragile and require strong tail/stationarity assumptions.


# %%
def make_maturity_table(data: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Measure observed rate, Wilson uncertainty, and retrospective coverage by maturity."""
    maturity_windows: tuple[int, ...] = (0, 500, 1000, 2000, 3000)
    rows: list[dict[str, Any]] = []
    for maturity in maturity_windows:
        mature_limit: int = cutoff - maturity
        mature_impression: pd.Series = data["impression_time"].lt(mature_limit)
        observed: pd.Series = (
            mature_impression
            & data["conversions"].eq(1)
            & data["conversion_time"].le(cutoff).fillna(False)
        )
        eventual: pd.Series = mature_impression & data["conversions"].eq(1)
        for creative in CREATIVES:
            creative_mask: pd.Series = data["winner"].eq(creative)
            trials: int = int((creative_mask & mature_impression).sum())
            observed_conversions: int = int((creative_mask & observed).sum())
            eventual_conversions: int = int((creative_mask & eventual).sum())
            lower, upper = wilson_interval(observed_conversions, trials)
            rows.append(
                {
                    "creative": creative,
                    "maturity_window": maturity,
                    "mature_before": mature_limit,
                    "impressions": trials,
                    "observed_conversions": observed_conversions,
                    "eventual_conversions_oracle": eventual_conversions,
                    "observed_rate": rate(observed_conversions, trials),
                    "wilson_low": lower,
                    "wilson_high": upper,
                    "feedback_coverage_oracle": rate(
                        observed_conversions, eventual_conversions
                    ),
                }
            )
    return pd.DataFrame(rows)


def make_cohort_table(data: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Compute eventual and cutoff-observable rates in impression-time cohorts."""
    bins: list[int] = list(range(0, int(data["impression_time"].max()) + 1000, 1000))
    rows: list[dict[str, Any]] = []
    for left, right in zip(bins[:-1], bins[1:], strict=False):
        cohort: pd.Series = data["impression_time"].ge(left) & data[
            "impression_time"
        ].lt(right)
        for creative in CREATIVES:
            creative_mask: pd.Series = cohort & data["winner"].eq(creative)
            trials: int = int(creative_mask.sum())
            eventual: int = int((creative_mask & data["conversions"].eq(1)).sum())
            observed: int = int(
                (
                    creative_mask
                    & data["conversions"].eq(1)
                    & data["conversion_time"].le(cutoff).fillna(False)
                    & data["impression_time"].lt(cutoff)
                ).sum()
            )
            rows.append(
                {
                    "creative": creative,
                    "cohort_start": left,
                    "cohort_end": right,
                    "impressions": trials,
                    "eventual_rate_oracle": rate(eventual, trials),
                    "observed_rate_at_cutoff": rate(observed, trials),
                    "eventual_conversions": eventual,
                    "observed_conversions": observed,
                }
            )
    return pd.DataFrame(rows)


# %%
maturity = make_maturity_table(data, CUTOFF)
cohorts = make_cohort_table(data, CUTOFF)
display(maturity)
display(cohorts)

# %% [markdown]
# ## 4. Delay, cohort, and maturity diagnostics
#
# Delay CDFs use all eventual converters and hence are retrospective. Observed
# training labels do not reveal their full tails. Cohort curves after time 6000
# have no available training labels; a plotted zero there means unavailable at
# cutoff, not evidence of a zero eventual conversion probability.


# %%
def save_delay_ecdf(data: pd.DataFrame, path: Path) -> None:
    """Save empirical conversion-delay CDFs for each creative."""
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    for creative in CREATIVES:
        delays: np.ndarray = (
            data.loc[data["winner"].eq(creative) & data["conversions"].eq(1), "delay"]
            .dropna()
            .to_numpy(dtype=float)
        )
        delays = np.sort(delays)
        y_values: np.ndarray = np.arange(1, len(delays) + 1) / len(delays)
        axis.step(
            delays,
            y_values,
            where="post",
            linewidth=2,
            label=f"Creative {creative} (n={len(delays)})",
        )
    axis.set(
        title="Empirical conversion-delay distribution",
        xlabel="Impression-to-conversion delay (time units)",
        ylabel="Fraction of eventual conversions observed by delay",
        xlim=(0, None),
        ylim=(0, 1.02),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    display(figure)
    plt.close(figure)


def save_cohort_rates(cohorts: pd.DataFrame, path: Path) -> None:
    """Save cohort eventual rates and rates visible at the training cutoff."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for axis, creative in zip(axes, CREATIVES, strict=False):
        subset: pd.DataFrame = cohorts[cohorts["creative"].eq(creative)]
        centers: pd.Series = (subset["cohort_start"] + subset["cohort_end"]) / 2
        axis.plot(
            centers,
            subset["eventual_rate_oracle"],
            marker="o",
            label="Eventual rate (retrospective oracle)",
        )
        axis.plot(
            centers,
            subset["observed_rate_at_cutoff"],
            marker="o",
            label="Visible at cutoff",
        )
        axis.axvline(CUTOFF, color="black", linestyle="--", linewidth=1)
        axis.set(title=f"Creative {creative}", xlabel="Impression-time cohort")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Conversion rate")
    axes[1].legend(fontsize=8, loc="upper left")
    figure.suptitle("Cohort maturity separates delay from temporal mix")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    display(figure)
    plt.close(figure)


def save_maturity_tradeoff(maturity: pd.DataFrame, path: Path) -> None:
    """Save the observed-rate Wilson intervals across maturity windows."""
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    for creative in CREATIVES:
        subset: pd.DataFrame = maturity[maturity["creative"].eq(creative)]
        x_values: np.ndarray = subset["maturity_window"].to_numpy(dtype=float)
        rates: np.ndarray = subset["observed_rate"].to_numpy(dtype=float)
        lower: np.ndarray = subset["wilson_low"].to_numpy(dtype=float)
        upper: np.ndarray = subset["wilson_high"].to_numpy(dtype=float)
        axis.errorbar(
            x_values,
            rates,
            yerr=[rates - lower, upper - rates],
            marker="o",
            capsize=4,
            linewidth=1.5,
            label=f"Creative {creative}",
        )
    axis.set(
        title="Leakage-free observed rate: maturity versus variance",
        xlabel="Required age before cutoff (time units)",
        ylabel="Observed conversion rate (95% Wilson interval)",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    display(figure)
    plt.close(figure)


# %%
figures = [
    OUTPUT_DIR / name
    for name in ("q2_delay_ecdf.png", "q2_cohort_rates.png", "q2_maturity_tradeoff.png")
]
save_delay_ecdf(data, figures[0])
save_cohort_rates(cohorts, figures[1])
save_maturity_tradeoff(maturity, figures[2])

# %% [markdown]
# ## 5. Conclusion and production remedies
#
# Backfill late labels by immutable impression ID; track pending versus finalized
# feedback. Train on mature cohorts or fit a delayed likelihood with observation
# age and creative/context-specific delay behavior. A single immature snapshot
# cannot generally identify both eventual CVR and an unconstrained long delay
# tail. Kaplan--Meier alone does not distinguish never-converters from sufficiently
# delayed converters. Monitor calibration on mature held-out chronological data.


# %%
def display_conclusions(
    cutoff: pd.DataFrame,
    inclusive: pd.DataFrame,
    decomposition: pd.DataFrame,
) -> None:
    """Explain the observed gap without conflating delay and cohort effects."""
    creative_text: list[str] = []
    for _, row in decomposition.iterrows():
        creative_text.append(
            f"Creative {int(row['creative'])}: cutoff {row['cutoff_observed_rate']:.5f}, "
            f"full {row['full_eventual_rate']:.5f}; delay gap "
            f"{row['delay_gap_within_pre_cutoff']:.5f}, cohort-mix gap "
            f"{row['cohort_mix_gap']:.5f}."
        )
    boundary_changes: list[str] = []
    for creative in CREATIVES:
        strict_rate: float = float(
            cutoff.loc[cutoff["creative"].eq(creative), "observed_rate"].iloc[0]
        )
        inclusive_rate: float = float(
            inclusive.loc[inclusive["creative"].eq(creative), "observed_rate"].iloc[0]
        )
        boundary_changes.append(
            f"creative {creative}: {strict_rate:.5f} to {inclusive_rate:.5f}"
        )
    display(
        Markdown(
            "**Measured discrepancy.** "
            + " ".join(creative_text)
            + " The quoted cutoff estimates 0.00357 and 0.00446 are exactly "
            "11/3084 and 13/2916 after rounding; the quoted full-data means "
            "0.00770 and 0.00750 are 39/5067 and 37/4933 after rounding. "
            "The exact decomposition shows that the primary discrepancy is "
            "delayed observation of conversions already belonging to the pre-cutoff "
            "cohort; the residual cohort-mix term captures how post-cutoff traffic "
            "and conversion composition differ from that cohort. Boundary sensitivity "
            + "; ".join(boundary_changes)
            + ".\n\n"
            "A defensible production remedy is a delayed-feedback likelihood such as "
            "`p(x) F(age | x)`, with the observation window and censoring process made "
            "explicit. If negatives are subsampled, correct the sampling odds or "
            "calibrate the resulting probabilities. Partial feedback still couples "
            "the label to the creative that was shown, so exposure policy and drift "
            "must be modeled or monitored. Survival or cure-model corrections require "
            "assumptions about the tail of the delay distribution and its stability; "
            "these data alone do not identify an unbiased corrected rate."
        )
    )


# %%
display_conclusions(cutoff, inclusive, decomposition)

# %% [markdown]
# ## 6. Export numeric evidence
#
# These finite JSON results and the saved figures feed the LaTeX report directly.


# %%
def write_summary(
    output_dir: Path,
    audit: dict[str, Any],
    cutoff: pd.DataFrame,
    inclusive: pd.DataFrame,
    full: pd.DataFrame,
    decomposition: pd.DataFrame,
    maturity: pd.DataFrame,
    figures: list[Path],
) -> Path:
    """Write finite JSON results using only Python builtin scalar types."""

    def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        """Convert a selected result frame to JSON-safe builtin records."""
        result: list[dict[str, Any]] = []
        for record in frame.to_dict(orient="records"):
            clean: dict[str, Any] = {}
            for key, value in record.items():
                if pd.isna(value):
                    clean[str(key)] = None
                elif isinstance(value, (np.integer, int)):
                    clean[str(key)] = int(value)
                elif isinstance(value, (np.floating, float)):
                    numeric: float = float(value)
                    clean[str(key)] = numeric if math.isfinite(numeric) else None
                else:
                    clean[str(key)] = value
            result.append(clean)
        return result

    summary: dict[str, Any] = {
        "cutoff": CUTOFF,
        "cutoff_definition": {
            "impression": "impression_time < 6000",
            "observable_conversion": "conversion_time <= 6000 and pre-cutoff impression",
        },
        "audit": audit,
        "cutoff_strict": records(cutoff),
        "cutoff_inclusive_boundary_sensitivity": records(inclusive),
        "full_eventual_rates": records(full),
        "exact_gap_decomposition": records(decomposition),
        "maturity_tradeoff": records(maturity),
        "figures": [str(path.relative_to(output_dir.parent)) for path in figures],
        "retrospective_oracle_warning": (
            "Eventual labels, oracle rates, and feedback coverage use future data "
            "and were unavailable at training cutoff."
        ),
    }
    output_path: Path = output_dir / "q2_summary.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return output_path


# %%
summary_path = write_summary(
    OUTPUT_DIR, audit, cutoff, inclusive, full, decomposition, maturity, figures
)
display(Markdown(f"Artifacts written to `{summary_path.parent}`."))
