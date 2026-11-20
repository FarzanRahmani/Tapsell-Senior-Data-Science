# %% [markdown]
# # Q1. Which algorithm should receive tomorrow's traffic?
#
# We compare the conversion probability of the **whole selection policy** A or B.
# Because every creative has the same value, maximizing this probability also
# maximizes expected reward per request. Day-specific allocation can make the
# pooled comparison misleading when conversion opportunities change over time.
# The primary comparison therefore gives both policies the **same historical
# request population**, followed by uncertainty and transportability checks.
#
# This notebook is self-contained. Run all cells from the project directory or
# any descendant. It reads `datasets/Q1.csv`, writes `artifacts/q1_summary.json`
# and report-ready `artifacts/q1_*.png`, and uses a deterministic random seed.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]
SEED = 20250405
BOOTSTRAP_REPLICATES = 20_000
CONFIDENCE = 0.95
Z_CRITICAL = float(norm.ppf((1.0 + CONFIDENCE) / 2.0))


def discover_root(start: Path) -> Path:
    """Find the closest ancestor containing the assignment dataset."""
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "datasets" / "Q1.csv").is_file():
            return candidate
    raise FileNotFoundError("Cannot find datasets/Q1.csv from cwd or its parents.")


ROOT = discover_root(Path.cwd())
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "axes.titlesize": 12,
    }
)
COLORS = {"A": "#2463a0", "B": "#c65b25"}


def publish_figure(figure: Figure, filename: str) -> None:
    """Save the same figure that is displayed in the executed notebook."""
    figure.savefig(ARTIFACTS / filename, dpi=160, bbox_inches="tight")
    display(figure)
    plt.close(figure)


display(Markdown(f"**Project:** `{ROOT}`  |  **Seed:** `{SEED}`"))

# %% [markdown]
# ## Estimand and identification
#
# Let $D=d$ denote day, $Z\in\{A,B\}$ the assigned algorithm, and $Y(z)$
# the binary conversion outcome under policy $z$. Define $N_{zd}$ requests,
# $C_{zd}$ conversions, $N_d=N_{Ad}+N_{Bd}$, and $N=\sum_d N_d$.
# Our primary estimand and estimator are
#
# $$\tau_w=\sum_d w_d\{E[Y(B)\mid D=d]-E[Y(A)\mid D=d]\},\qquad
# w_d=N_d/N,\quad \widehat\mu_z=\sum_d w_d C_{zd}/N_{zd},\quad
# \widehat\tau_w=\widehat\mu_B-\widehat\mu_A.$$
#
# Relative lift is $L=\mu_B/\mu_A-1$. Positive effects favor B. This targets
# a randomly drawn **request from the observed 30-day mix**, not a randomly
# drawn day. Equal-day weights $1/30$ answer a different question and are a
# sensitivity analysis. The naive pooled rates instead use arm-specific
# weights $N_{zd}/\sum_d N_{zd}$, so they need not compare the same population.
#
# Causal interpretation requires all of the following:
#
# - **Randomized assignment within day**, or conditional exchangeability
#   $Y(z)\perp Z\mid D$. Operational, non-performance reasons for changing
#   allocation are insufficient evidence: routing by user, zone or device can
#   still bias the result. Verify assignment logs and pre-treatment balance.
# - **Positivity**: both policies have traffic on every target day.
# - **Consistency and no interference**: assignment identifies the policy
#   actually served, without cross-policy effects or material carryover.
# - **Comparable observation**: conversion attribution, follow-up maturity and
#   missingness do not differ between policies or calendar days.
#
# The Bernoulli standard errors also assume independent requests conditional
# on day and assignment. Repeated users, zones or auction dependencies cannot
# be checked from these columns. We do **not** adjust for selected creative:
# policy assignment changes the selected creative, making it a mediator of the
# total policy effect. Its composition is part of the policy's performance.

# %%
EXPECTED_COLUMNS = {"Unnamed: 0", "creative", "algorithm", "time", "conversion"}
data = pd.read_csv(
    ROOT / "datasets" / "Q1.csv",
    dtype={
        "Unnamed: 0": "int64",
        "creative": "int64",
        "algorithm": "category",
        "time": "int64",
        "conversion": "int64",
    },
)
if set(data.columns) != EXPECTED_COLUMNS:
    raise ValueError(f"Unexpected Q1 columns: {list(data.columns)}")
if data.empty or data.isna().any().any():
    raise ValueError("Q1 must be nonempty and contain no missing values.")
if set(data["algorithm"].unique()) != {"A", "B"}:
    raise ValueError("Expected exactly algorithms A and B.")
if not data["conversion"].isin([0, 1]).all():
    raise ValueError("Conversion must be binary.")
if set(data["time"].unique()) != set(range(30)):
    raise ValueError("Expected all and only days 0 through 29.")
if not data["Unnamed: 0"].is_unique:
    raise ValueError("Request indices repeat; resolve duplicate logging first.")

audit: dict[str, int | float | bool] = {
    "rows": int(len(data)),
    "days": int(data["time"].nunique()),
    "creatives": int(data["creative"].nunique()),
    "missing_cells": int(data.isna().sum().sum()),
    "duplicate_request_indices": int(data["Unnamed: 0"].duplicated().sum()),
    "total_conversions": int(data["conversion"].sum()),
    "memory_mib": float(data.memory_usage(deep=True).sum() / 1024**2),
}
daily = (
    data.groupby(["time", "algorithm"], observed=True)["conversion"]
    .agg(requests="size", conversions="sum")
    .reset_index()
    .sort_values(["time", "algorithm"])
)
request_counts = daily.pivot(index="time", columns="algorithm", values="requests")
conversion_counts = daily.pivot(index="time", columns="algorithm", values="conversions")
if request_counts.isna().any().any() or (request_counts <= 0).any().any():
    raise ValueError("Daily positivity failed: both arms need positive counts.")
n_a = request_counts["A"].to_numpy(dtype=np.float64)
n_b = request_counts["B"].to_numpy(dtype=np.float64)
c_a = conversion_counts["A"].to_numpy(dtype=np.float64)
c_b = conversion_counts["B"].to_numpy(dtype=np.float64)
n_day = n_a + n_b
n_total = float(n_day.sum())
day_weights = n_day / n_total
equal_weights = np.full(len(n_day), 1.0 / len(n_day), dtype=np.float64)
p_a = c_a / n_a
p_b = c_b / n_b
allocation_b = n_b / n_day
days = request_counts.index.to_numpy(dtype=np.float64)
audit.update(
    {
        "min_daily_requests": int(n_day.min()),
        "max_daily_requests": int(n_day.max()),
        "min_daily_b_allocation": float(allocation_b.min()),
        "max_daily_b_allocation": float(allocation_b.max()),
        "minimum_arm_day_conversions": int(min(c_a.min(), c_b.min())),
        "minimum_arm_day_nonconversions": int(
            min((n_a - c_a).min(), (n_b - c_b).min())
        ),
    }
)
daily["rate"] = daily["conversions"] / daily["requests"]
daily["day_requests"] = daily["time"].map(pd.Series(n_day, index=request_counts.index))
daily["allocation"] = daily["requests"] / daily["day_requests"]
daily["target_weight"] = daily["day_requests"] / n_total
display(Markdown("### Data audit"))
display(pd.DataFrame([audit]).T.rename(columns={0: "observed"}))
display(Markdown("### Daily sufficient statistics (all 60 day-policy cells)"))
with pd.option_context("display.max_rows", 65, "display.float_format", "{:.6f}".format):
    display(daily)
del data

# %% [markdown]
# The index is treated as a request identifier for duplicate detection; repeated
# creative/day/outcome combinations are legitimate requests and are not dropped.
# The file cannot establish randomization, within-day allocation constancy,
# unique users, attribution maturity or pre-treatment balance. There are no
# within-day timestamps or user/zone features with which to audit these claims.
# All subsequent computation uses 60 grouped cells, avoiding request-level
# bootstrap or model fitting over millions of rows.
#
# ## Effect estimates and conditional sampling uncertainty
#
# With fixed day weights and independent Bernoulli requests,
#
# $$\widehat V_z=\sum_d w_d^2\frac{\widehat p_{zd}(1-\widehat p_{zd})}{N_{zd}},
# \quad SE(\widehat\tau_w)=\sqrt{\widehat V_A+\widehat V_B}.$$
#
# The delta method for the **ratio of standardized rates**, not the average of
# daily ratios, gives
#
# $$\widehat V_L=\frac{\widehat V_B}{\widehat\mu_A^2}
# +\frac{\widehat\mu_B^2\widehat V_A}{\widehat\mu_A^4}.$$
#
# We report two-sided 95% normal intervals, conditional on these days and their
# observed allocation counts. These approximations are suitable when cell
# successes and failures are sufficiently numerous; the audit reports their
# minima. They omit unobserved request clustering and future population drift.
# Naive intervals describe the pooled association, not an adjusted causal effect.


# %%
def effect_summary(
    counts_a: FloatArray,
    counts_b: FloatArray,
    events_a: FloatArray,
    events_b: FloatArray,
    weights: FloatArray,
) -> dict[str, float]:
    """Estimate standardized rates, risk difference and delta-method lift."""
    rates_a = events_a / counts_a
    rates_b = events_b / counts_b
    mean_a = float(weights @ rates_a)
    mean_b = float(weights @ rates_b)
    if mean_a <= 0:
        raise ValueError("Relative lift requires a positive reference rate.")
    var_a = float((weights**2) @ (rates_a * (1.0 - rates_a) / counts_a))
    var_b = float((weights**2) @ (rates_b * (1.0 - rates_b) / counts_b))
    difference = mean_b - mean_a
    se_difference = float(np.sqrt(var_a + var_b))
    lift = mean_b / mean_a - 1.0
    se_lift = float(np.sqrt(var_b / mean_a**2 + mean_b**2 * var_a / mean_a**4))
    return {
        "rate_a": mean_a,
        "rate_b": mean_b,
        "rate_a_se": float(np.sqrt(var_a)),
        "rate_b_se": float(np.sqrt(var_b)),
        "difference_b_minus_a": difference,
        "difference_se": se_difference,
        "difference_ci_low": difference - Z_CRITICAL * se_difference,
        "difference_ci_high": difference + Z_CRITICAL * se_difference,
        "relative_lift": lift,
        "relative_lift_se": se_lift,
        "relative_lift_ci_low": lift - Z_CRITICAL * se_lift,
        "relative_lift_ci_high": lift + Z_CRITICAL * se_lift,
    }


pooled = effect_summary(
    np.array([n_a.sum()]),
    np.array([n_b.sum()]),
    np.array([c_a.sum()]),
    np.array([c_b.sum()]),
    np.array([1.0]),
)
standardized = effect_summary(n_a, n_b, c_a, c_b, day_weights)
equal_day = effect_summary(n_a, n_b, c_a, c_b, equal_weights)
estimates = {
    "Naive pooled": pooled,
    "Common historical requests (primary)": standardized,
    "Equal days (sensitivity)": equal_day,
}
comparison = pd.DataFrame.from_dict(estimates, orient="index")
comparison_display = pd.DataFrame(
    {
        "A conversion (%)": comparison["rate_a"] * 100,
        "B conversion (%)": comparison["rate_b"] * 100,
        "B - A (pp)": comparison["difference_b_minus_a"] * 100,
        "95% low (pp)": comparison["difference_ci_low"] * 100,
        "95% high (pp)": comparison["difference_ci_high"] * 100,
        "Relative lift (%)": comparison["relative_lift"] * 100,
        "Lift 95% low (%)": comparison["relative_lift_ci_low"] * 100,
        "Lift 95% high (%)": comparison["relative_lift_ci_high"] * 100,
    }
)
display(comparison_display.round(5))

# %% [markdown]
# ## Why pooling can reverse the answer
#
# The first plot shows allocation alongside conversion rates. The second links
# traffic composition to a day-level opportunity proxy (A's observed daily
# rate), and compares pooled and standardized policy rates. A's daily rate is
# a descriptive proxy, not a pre-treatment covariate or proof of confounding.
# The causal concern is that day predicts both allocation and outcomes.

# %%
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
axes[0].plot(days, 100 * (1 - allocation_b), "o-", color=COLORS["A"], label="A")
axes[0].plot(days, 100 * allocation_b, "o-", color=COLORS["B"], label="B")
axes[0].set(ylabel="Daily traffic (%)", title="Changing allocation and daily outcomes")
axes[0].legend(ncols=2)
axes[1].plot(days, 100 * p_a, "o-", color=COLORS["A"], label="A")
axes[1].plot(days, 100 * p_b, "o-", color=COLORS["B"], label="B")
axes[1].set(xlabel="Day", ylabel="Conversion (%)", xticks=np.arange(0, 30, 2))
axes[1].legend(ncols=2)
publish_figure(fig, "q1_daily_context.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
scatter = axes[0].scatter(
    100 * allocation_b, 100 * p_a, c=days, cmap="viridis", s=55, edgecolor="white"
)
fig.colorbar(scatter, ax=axes[0], label="Day")
axes[0].set(
    xlabel="B share of daily requests (%)",
    ylabel="A's within-day conversion (%)",
    title="Allocation versus daily opportunity",
)
for offset, algorithm in zip([-0.1, 0.1], ["A", "B"], strict=True):
    rate_key = f"rate_{algorithm.lower()}"
    se_key = f"{rate_key}_se"
    axes[1].errorbar(
        np.array([0.0, 1.0]) + offset,
        100 * np.array([pooled[rate_key], standardized[rate_key]]),
        yerr=100 * Z_CRITICAL * np.array([pooled[se_key], standardized[se_key]]),
        fmt="o-",
        capsize=5,
        color=COLORS[algorithm],
        label=algorithm,
    )
axes[1].set(
    xticks=[0, 1],
    xticklabels=["Naive pooled", "Common daily request mix"],
    ylabel="Conversion (%) with 95% Bernoulli CI",
    title="Same policies, different comparison populations",
)
axes[1].legend()
publish_figure(fig, "q1_simpson.png")

simpson_reversal = bool(
    pooled["difference_b_minus_a"] * standardized["difference_b_minus_a"] < 0
)
daily_b_wins = int(np.sum(p_b > p_a))
allocation_risk_correlation = float(np.corrcoef(allocation_b, p_a)[0, 1])
display(
    Markdown(
        f"**Observed composition diagnostic.** B has the higher empirical rate on "
        f"{daily_b_wins} of {len(days)} days. The pooled B-minus-A difference is "
        f"{100 * pooled['difference_b_minus_a']:.4f} percentage points "
        f"({100 * pooled['relative_lift']:.2f}% naive relative lift), versus "
        f"{100 * standardized['difference_b_minus_a']:.4f} after giving both "
        f"policies the common request mix. A sign reversal is "
        f"**{'present (Simpson reversal)' if simpson_reversal else 'absent'}**. "
        f"The correlation of B allocation with A's daily conversion rate is "
        f"{allocation_risk_correlation:.3f}. Correlation is descriptive; the "
        "identification argument still depends on within-day assignment. "
        "A pooled-versus-adjusted reversal does not imply that every day's "
        "effect has the same sign."
    )
)

# %% [markdown]
# ## Direct standardization equals daily inverse propensity weighting
#
# Let $e_{zd}=N_{zd}/N_d$ be the observed allocation proportion. For either arm,
#
# $$\frac{1}{N}\sum_{i:Z_i=z}\frac{Y_i}{e_{zD_i}}
# =\frac{1}{N}\sum_d\frac{C_{zd}}{N_{zd}/N_d}
# =\sum_d\frac{N_d}{N}\widehat p_{zd}=\widehat\mu_z.$$
#
# Also $\sum_{i:Z_i=z}1/e_{zD_i}=N$, so the normalized (Hajek) and
# Horvitz-Thompson forms coincide here. This is an algebraic check using
# empirical daily allocations, not independent corroboration of randomization.
# Use logged assignment probabilities when available. Precision below uses the
# stratified Bernoulli formula, not a falsely unweighted IPW variance.

# %%
ipw_rows: list[dict[str, str | float]] = []
for algorithm, counts, events in [("A", n_a, c_a), ("B", n_b, c_b)]:
    propensity = counts / n_day
    ipw_mean = float(np.sum(events / propensity) / n_total)
    standard_mean = standardized[f"rate_{algorithm.lower()}"]
    np.testing.assert_allclose(ipw_mean, standard_mean, rtol=1e-12, atol=1e-15)
    ipw_rows.append(
        {
            "algorithm": algorithm,
            "ipw_rate": ipw_mean,
            "standardized_rate": standard_mean,
            "weighted_denominator": float(np.sum(counts / propensity)),
            "minimum_propensity": float(propensity.min()),
            "maximum_inverse_weight": float((1 / propensity).max()),
            "kish_effective_requests": float(
                np.sum(counts / propensity) ** 2 / np.sum(counts / propensity**2)
            ),
        }
    )
display(pd.DataFrame(ipw_rows).set_index("algorithm"))

# %% [markdown]
# ## Sensitivity to treating days as random blocks
#
# We resample the **paired daily cells**, keeping A and B together. Each
# replicate recomputes $N_d/\sum_dN_d$ among its sampled days. This preserves
# unequal daily traffic volumes and targets the request-weighted effect in a
# hypothetical collection of days. We show ordinary day resampling and circular
# moving blocks of 3 and 5 consecutive days to probe serial dependence.
#
# These percentile intervals address a different question from the primary,
# fixed-history Bernoulli interval. They combine observed between-day effect
# variation and daily estimation noise; we do not additionally resample requests
# and double-count that noise. With only 30 days there are few independent
# blocks, the block length is uncertain, and stationarity is unverified.
# Circular wrapping is a computational assumption, not evidence that day 29 and
# day 0 are adjacent in the data-generating process. These checks cannot predict
# a regime shift, remove selection bias or establish future superiority.


# %%
def bootstrap_days(
    counts_by_day: FloatArray,
    rates_a: FloatArray,
    rates_b: FloatArray,
    block_length: int,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    """Return paired circular-block percentile intervals from daily counts."""
    rng = np.random.default_rng(seed)
    day_count = len(counts_by_day)
    block_count = (day_count + block_length - 1) // block_length
    starts = rng.integers(0, day_count, size=(replicates, block_count))
    indices = (
        (starts[:, :, None] + np.arange(block_length)[None, None, :]) % day_count
    ).reshape(replicates, -1)[:, :day_count]
    sampled_counts = counts_by_day[indices]
    sampled_weights = sampled_counts / sampled_counts.sum(axis=1, keepdims=True)
    sampled_a = np.sum(sampled_weights * rates_a[indices], axis=1)
    sampled_b = np.sum(sampled_weights * rates_b[indices], axis=1)
    if np.any(sampled_a <= 0):
        raise ValueError("Bootstrap reference rates must be positive for lift.")
    differences = sampled_b - sampled_a
    lifts = sampled_b / sampled_a - 1.0
    tail = (1.0 - CONFIDENCE) / 2.0
    difference_interval = np.quantile(differences, [tail, 1.0 - tail])
    lift_interval = np.quantile(lifts, [tail, 1.0 - tail])
    return {
        "block_length": block_length,
        "replicates": replicates,
        "seed": seed,
        "difference_ci_low": float(difference_interval[0]),
        "difference_ci_high": float(difference_interval[1]),
        "relative_lift_ci_low": float(lift_interval[0]),
        "relative_lift_ci_high": float(lift_interval[1]),
        "bootstrap_difference_sd": float(differences.std(ddof=1)),
    }


bootstrap_results = {
    f"Paired days, block {length}": bootstrap_days(
        n_day, p_a, p_b, length, BOOTSTRAP_REPLICATES, SEED + length
    )
    for length in (1, 3, 5)
}
bootstrap_display = pd.DataFrame.from_dict(bootstrap_results, orient="index")
for column in ["difference_ci_low", "difference_ci_high", "bootstrap_difference_sd"]:
    bootstrap_display[column] = 100 * bootstrap_display[column]
for column in ["relative_lift_ci_low", "relative_lift_ci_high"]:
    bootstrap_display[column] = 100 * bootstrap_display[column]
bootstrap_display = bootstrap_display.rename(
    columns={
        "difference_ci_low": "Difference 95% low (pp)",
        "difference_ci_high": "Difference 95% high (pp)",
        "bootstrap_difference_sd": "Difference bootstrap SD (pp)",
        "relative_lift_ci_low": "Lift 95% low (%)",
        "relative_lift_ci_high": "Lift 95% high (%)",
    }
)
display(bootstrap_display.round(5))

fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
effect_rows = [
    (
        name,
        result["difference_b_minus_a"],
        result["difference_ci_low"],
        result["difference_ci_high"],
    )
    for name, result in estimates.items()
] + [
    (
        name,
        standardized["difference_b_minus_a"],
        float(result["difference_ci_low"]),
        float(result["difference_ci_high"]),
    )
    for name, result in bootstrap_results.items()
]
for position, (_label, point, low, high) in enumerate(effect_rows):
    color = "#555555" if position == 0 else COLORS["B"]
    ax.plot([100 * low, 100 * high], [position, position], color=color, linewidth=2)
    ax.scatter(100 * point, position, color=color, s=40, zorder=3)
ax.axvline(0, color="black", linewidth=1, linestyle="--")
ax.set(
    yticks=np.arange(len(effect_rows)),
    yticklabels=[row[0] for row in effect_rows],
    xlabel="B - A conversion (percentage points); 95% intervals",
    title="Conditional precision and exploratory day/block sensitivity",
)
ax.invert_yaxis()
publish_figure(fig, "q1_effect_intervals.png")

# %% [markdown]
# ## Decision and practical next steps
#
# The following conclusion is generated from the data, including the absolute
# effect, relative lift and uncertainty. The assignment permits extrapolating a
# historically superior policy to upcoming days. That is a decision assumption,
# not a consequence of a narrow confidence interval: high empirical precision
# about historical traffic does not eliminate future population drift.

# %%
point_difference = standardized["difference_b_minus_a"]
preferred_algorithm = (
    "B" if point_difference > 0 else "A" if point_difference < 0 else "Tie"
)
primary_excludes_zero = bool(
    standardized["difference_ci_low"] > 0 or standardized["difference_ci_high"] < 0
)
bootstrap_same_direction = (
    bool(
        all(
            float(result["difference_ci_low"]) > 0
            if point_difference > 0
            else float(result["difference_ci_high"]) < 0
            for result in bootstrap_results.values()
        )
    )
    if point_difference != 0
    else False
)
decision = (
    f"Prefer **{preferred_algorithm}** under the assignment's assumption that "
    "historical superiority carries forward."
    if primary_excludes_zero
    else "The primary interval includes zero; these data do not establish a winner."
)
weighting_note = (
    "All days have the same number of requests, so equal-day and request "
    "weights coincide exactly here; this sensitivity adds no new information."
    if np.all(n_day == n_day[0])
    else "Equal-day weighting changes the target from requests to days."
)
recommended_action = (
    f"Prefer {preferred_algorithm}, conditional on verified assignment and stable future ranking"
    if primary_excludes_zero
    else "Continue a concurrent randomized comparison; do not select a winner from pooled rates"
)
display(
    Markdown(
        f"**Conclusion.** {decision} On the common historical request mix, "
        f"A converts at **{100 * standardized['rate_a']:.4f}%** and B at "
        f"**{100 * standardized['rate_b']:.4f}%**. The B-minus-A effect is "
        f"**{100 * point_difference:.4f} percentage points** "
        f"(95% Bernoulli CI {100 * standardized['difference_ci_low']:.4f} to "
        f"{100 * standardized['difference_ci_high']:.4f}), or "
        f"**{100 * standardized['relative_lift']:.2f}% relative lift** "
        f"(delta-method CI {100 * standardized['relative_lift_ci_low']:.2f}% to "
        f"{100 * standardized['relative_lift_ci_high']:.2f}%). This corresponds "
        f"to {1_000_000 * point_difference:,.1f} additional B conversions per "
        "million requests on that mix.\n\n"
        f"**Sensitivity.** The equal-day effect is "
        f"{100 * equal_day['difference_b_minus_a']:.4f} percentage points. "
        f"{weighting_note} "
        f"All three exploratory day/block intervals "
        f"{'retain' if bootstrap_same_direction else 'do not all retain'} "
        "the primary direction away from zero. A pooled comparison "
        f"{'reverses' if simpson_reversal else 'does not reverse'} the adjusted "
        "ranking. Use the standardized comparison for the stated population. "
        "Failure to exclude zero is not proof of equivalence; that requires a "
        "prespecified practical equivalence margin.\n\n"
        f"**Immediate action:** {recommended_action}."
    )
)

# %% [markdown]
# Before operational rollout, verify the within-day randomization mechanism and
# logged propensities, check pre-treatment user/zone/device balance, confirm
# complete conversion windows and inspect outages or policy changes. Re-estimate
# uncertainty at the assignment unit (for example user) when those IDs are
# available. Daily resampling is not a substitute for this audit.
#
# Continue a randomized comparison if a winner is unresolved; if a policy is
# selected, maintain a randomized holdout during its ramp. Prespecify a minimum
# worthwhile effect and monitor revenue, latency,
# delivery constraints and other guardrails. Equal creative values make conversion
# the assignment's reward metric; actual business deployment should check that
# assumption. If multiple metrics or stopping rules are used, prespecify the
# decision procedure rather than repeatedly testing until significance.
#
# Monitor daily treatment effects and traffic composition after rollout. Changing
# day/user/zone mix, interference or policy updates can invalidate extrapolation;
# historical intervals are not prediction intervals. A new concurrent randomized
# experiment provides stronger evidence for upcoming traffic than reweighting
# alone. No selected-creative adjustment is needed for the total policy decision.
#
# If the business must select exactly one policy immediately, with equal costs
# and a risk-neutral point-estimate rule, choose A on this common historical
# mix. Its estimated advantage is extremely small and statistically unresolved;
# this is a decision under uncertainty, not evidence of established superiority.

# %%
daily_records: list[dict[str, int | float | str]] = [
    {
        "day": int(row.time),
        "algorithm": str(row.algorithm),
        "requests": int(row.requests),
        "conversions": int(row.conversions),
        "conversion_rate": float(row.rate),
        "allocation": float(row.allocation),
        "target_weight": float(row.target_weight),
    }
    for row in daily.itertuples(index=False)
]
summary: dict[str, object] = {
    "question": "Q1",
    "schema_version": 1,
    "seed": SEED,
    "confidence_level": CONFIDENCE,
    "primary_target": "Observed 30-day request mix; day weights N_day / N",
    "effect_direction": "B minus A; relative lift B / A - 1",
    "causal_assumptions": [
        "Randomized or exchangeable assignment within day; requires verification",
        "Positive allocation to both policies on every target day",
        "Consistency, no interference, comparable mature outcome ascertainment",
    ],
    "primary_uncertainty": "Fixed days and allocation counts; independent Bernoulli requests",
    "lift_uncertainty": "Delta method for ratio of standardized rates",
    "bootstrap_caveat": "Paired day/block percentile sensitivity; only 30 days, unverified stationarity; not a future prediction interval",
    "audit": audit,
    "estimates": estimates,
    "daily_statistics": daily_records,
    "ipw_equivalence": ipw_rows,
    "day_bootstrap_sensitivity": bootstrap_results,
    "diagnostics": {
        "simpson_sign_reversal": simpson_reversal,
        "days_b_empirically_higher": daily_b_wins,
        "allocation_b_vs_daily_a_rate_correlation": allocation_risk_correlation,
    },
    "decision": {
        "historical_point_estimate_winner": preferred_algorithm,
        "recommended_action": recommended_action,
        "primary_ci_excludes_zero": primary_excludes_zero,
        "all_bootstrap_intervals_retain_direction": bootstrap_same_direction,
        "deployment_condition": "Verify identification and assume historical ranking persists",
    },
    "figures": [
        "q1_daily_context.png",
        "q1_simpson.png",
        "q1_effect_intervals.png",
    ],
}
# allow_nan=False enforces finite JSON numbers; all payload scalars are builtins.
serialized_summary = json.dumps(summary, indent=2, allow_nan=False)
summary_path = ARTIFACTS / "q1_summary.json"
summary_path.write_text(serialized_summary + "\n", encoding="utf-8")
print(f"Wrote {summary_path}")
print("Saved figures: " + ", ".join(str(name) for name in summary["figures"]))
