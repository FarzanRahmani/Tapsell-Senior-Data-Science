# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3.12
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Q3: Creative conversion rates under selective exposure
#
# **Question.** Two policies process the same requests, with user and zone features
# unavailable in the logs. Estimate each creative's population conversion rate,
# explain why policy-specific empirical rates differ, and characterize independent
# 50:50 exploration. All creatives have the same value, so CVR is proportional to
# expected reward. This notebook uses only `Q3-Alg-A.csv` and `Q3-Alg-B.csv`.
#
# **Estimands.** Write the policies' choices as $S_A,S_B\in\{0,1\}$ and the
# request-level potential outcome of creative $i$ as $Y_i$. The target is
# $\mu_i=E[Y_i]$ over the common request population. The directly observed
# policy-specific creative rate is $E[Y_i\mid S_k=i]$, and the policy value is
# $V_k=E[Y_{S_k}]$. These are three different quantities. No context columns,
# conditional selection propensities, or randomized exploration log are supplied.
#
# The executable analysis audits request identifiers, joins one-to-one, checks
# repeated outcomes, reports conditional rates with Wilson intervals, and derives
# sharp partial-identification bounds and a sensitivity analysis. Statistical
# uncertainty is reported separately from missing-counterfactual uncertainty.

# %%
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.lines import Line2D


def project_root() -> Path:
    """Locate the project whether launched at its root or inside notebooks."""
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if all(
            (candidate / "datasets" / name).is_file()
            for name in ("Q3-Alg-A.csv", "Q3-Alg-B.csv")
        ):
            return candidate
    raise FileNotFoundError("Cannot locate both Q3 CSVs in cwd or its ancestors.")


def load_log(path: Path, policy: str) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate the explicit CSV index as the candidate shared request ID."""
    raw = pd.read_csv(path)
    expected = ["Unnamed: 0", "winner", "conversions"]
    if list(raw.columns) != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {list(raw.columns)}")
    audit: dict[str, object] = {
        "policy": policy,
        "rows": int(len(raw)),
        "missing_cells": int(raw.isna().sum().sum()),
        "duplicate_request_ids": int(raw.iloc[:, 0].duplicated().sum()),
        "invalid_action_rows": int((~raw["winner"].isin([0, 1])).sum()),
        "invalid_outcome_rows": int((~raw["conversions"].isin([0, 1])).sum()),
    }
    if len(raw) == 0 or any(
        int(audit[key]) != 0
        for key in (
            "missing_cells",
            "duplicate_request_ids",
            "invalid_action_rows",
            "invalid_outcome_rows",
        )
    ):
        raise ValueError(f"Invalid Q3 log: {audit}")
    ids = pd.to_numeric(raw.iloc[:, 0], errors="raise")
    if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all():
        raise ValueError(f"{path.name}: request IDs must be finite integers")
    frame = raw.rename(
        columns={
            "Unnamed: 0": "request_id",
            "winner": f"choice_{policy}",
            "conversions": f"outcome_{policy}",
        }
    ).astype("int64")
    audit["id_min"] = int(frame["request_id"].min())
    audit["id_max"] = int(frame["request_id"].max())
    audit["id_monotonic"] = bool(frame["request_id"].is_monotonic_increasing)
    audit["id_is_zero_based_position"] = bool(
        np.array_equal(frame["request_id"].to_numpy(), np.arange(len(frame)))
    )
    return frame, audit


def wilson_interval(successes: int, count: int) -> tuple[float, float]:
    """Return a two-sided 95% Wilson interval for a binomial proportion."""
    if count <= 0:
        raise ValueError("A Wilson interval requires at least one observation")
    z = NormalDist().inv_cdf(0.975)
    rate = successes / count
    denominator = 1 + z * z / count
    center = (rate + z * z / (2 * count)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / count + z * z / (4 * count**2))
    return center - half / denominator, center + half / denominator


def show_table(frame: pd.DataFrame, title: str) -> None:
    """Render a titled table without optional markdown-table dependencies."""
    display(Markdown(f"**{title}**"))
    display(frame.style.format(precision=6))


def json_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Convert table scalars to builtins and reject undefined numeric entries."""
    numeric = frame.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Summary tables must contain only finite numbers")
    result: list[dict[str, object]] = json.loads(
        frame.to_json(orient="records", double_precision=15)
    )
    return result


ROOT = project_root()
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
plt.rcParams.update(
    {"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False}
)
log_a, audit_a = load_log(ROOT / "datasets" / "Q3-Alg-A.csv", "A")
log_b, audit_b = load_log(ROOT / "datasets" / "Q3-Alg-B.csv", "B")
show_table(pd.DataFrame([audit_a, audit_b]), "Input audit")

# %% [markdown]
# ## 1. Pair requests by the supplied CSV index
#
# The assignment says the requests are shared. The unnamed first CSV column is
# therefore the candidate request identifier, not a column to discard. We check
# uniqueness, missingness, action/outcome domains, ordering and ID coverage, then
# perform an **outer merge with `validate="one_to_one"`**. The analysis stops if
# coverage is incomplete. It never assumes that equal row positions imply a pair.
# The common-ID interpretation also relies on the assignment's shared-request
# statement; the files contain no external request-key metadata to verify it.

# %%
coverage = log_a.merge(
    log_b, on="request_id", how="outer", validate="one_to_one", indicator=True
)
coverage_counts = coverage["_merge"].value_counts()
alignment = {
    "shared_ids": int(coverage_counts.get("both", 0)),
    "only_A_ids": int(coverage_counts.get("left_only", 0)),
    "only_B_ids": int(coverage_counts.get("right_only", 0)),
    "same_id_order": bool(log_a["request_id"].equals(log_b["request_id"])),
    "A_coverage_fraction": float(coverage_counts.get("both", 0) / len(log_a)),
    "B_coverage_fraction": float(coverage_counts.get("both", 0) / len(log_b)),
}
show_table(pd.DataFrame([alignment]), "Request alignment and coverage")
if alignment["only_A_ids"] or alignment["only_B_ids"]:
    raise ValueError("Incomplete pairing: cannot treat these as the same requests")
paired = (
    coverage.drop(columns="_merge").sort_values("request_id").reset_index(drop=True)
)
N = int(len(paired))
agreement = paired["choice_A"].eq(paired["choice_B"])
disagreement = ~agreement
outcome_conflict = agreement & paired["outcome_A"].ne(paired["outcome_B"])
agreement_audit = []
for creative in (0, 1):
    mask = agreement & paired["choice_A"].eq(creative)
    agreement_audit.append(
        {
            "creative": creative,
            "agreement_requests": int(mask.sum()),
            "outcome_discrepancies": int(outcome_conflict[mask].sum()),
        }
    )
show_table(pd.DataFrame(agreement_audit), "Repeated outcomes on agreement requests")
STABLE_REALIZED_OUTCOMES_COMPATIBLE = not bool(outcome_conflict.any())
display(
    Markdown(
        f"All **{N:,}** requests are paired. Policies agree on "
        f"**{int(agreement.sum()):,}** and disagree on "
        f"**{int(disagreement.sum()):,}** requests. Agreement rows have "
        f"**{int(outcome_conflict.sum()):,}** outcome discrepancies. "
        + (
            "Thus a single fixed potential outcome per request and creative is "
            "compatible with these observations, although agreement alone does "
            "not prove that simulator mechanism."
            if STABLE_REALIZED_OUTCOMES_COMPATIBLE
            else "A single fixed realized potential outcome per request and "
            "creative is contradicted. Subsequent bounds must instead be read "
            "as estimates for stable stochastic response means, under the "
            "simulation assumptions stated below."
        )
    )
)

# %% [markdown]
# ## 2. What the empirical creative CVRs measure
#
# For each log and selected creative, the following rate estimates
# $E[Y_i\mid S_k=i]$, **not generally $E[Y_i]$**. User and zone features affect
# both selection and conversion. The two policies can expose the same creative
# to different populations even though they receive exactly the same requests.
# Wilson intervals quantify binomial sampling variability within these selected
# groups under independent requests and a stable data-generating distribution.
# They do not repair selection bias, are not simultaneous intervals, and must
# not be compared as if the two logs were independent samples.

# %%
rate_rows = []
for policy in ("A", "B"):
    for creative in (0, 1):
        selected = paired[f"choice_{policy}"].eq(creative)
        count = int(selected.sum())
        successes = int(paired.loc[selected, f"outcome_{policy}"].sum())
        lower, upper = wilson_interval(successes, count)
        rate_rows.append(
            {
                "policy": policy,
                "creative": creative,
                "requests": count,
                "conversions": successes,
                "sample_selection_share": count / N,
                "conditional_cvr": successes / count,
                "wilson_95_lower": lower,
                "wilson_95_upper": upper,
            }
        )
rates = pd.DataFrame(rate_rows)
show_table(rates, "Empirical CVRs conditional on policy selection")
display(
    Markdown(
        "The estimates differ: "
        + "; ".join(
            f"creative {i}: A = "
            f"{rates.query("policy == 'A' and creative == @i").iloc[0]['conditional_cvr']:.3%}, "
            f"B = {rates.query("policy == 'B' and creative == @i").iloc[0]['conditional_cvr']:.3%}"
            for i in (0, 1)
        )
        + ". Sample selection shares near 0.5 do not establish random assignment. "
        "A marginal share $P(S_k=i)$ is not the conditional propensity "
        r"$P(S_k=i\mid X)$ needed to adjust for context."
    )
)

# %% [markdown]
# ## 3. Four choice strata reveal exactly what is observed
#
# Let $p_{ab}=P(S_A=a,S_B=b)$ and $m_{i,ab}=E[Y_i\mid S_A=a,S_B=b]$.
# In strata 01 and 10, each creative is observed once on **the same request**.
# In stratum 00 only creative 0 is observed; in stratum 11 only creative 1 is
# observed. Repeated outcomes of the agreed creative do not observe its
# alternative. The two logs therefore improve coverage without filling all
# counterfactuals.
#
# On agreement rows we combine the two observations by their average. With fixed
# compatible outcomes this equals their common value and each request is counted
# once. If the simulator makes fresh Bernoulli draws, use this average as an
# estimator of a common request-specific response mean. That interpretation
# requires policy-invariant response means, consistency/no interference, and
# simulator draws unbiased conditional on request context and the policy choices.
# It does not produce exact realized-potential-outcome bounds from noisy draws.

# %%
observed = pd.DataFrame(index=paired.index)
for creative in (0, 1):
    selected_a = paired["choice_A"].eq(creative)
    selected_b = paired["choice_B"].eq(creative)
    multiplicity = selected_a.astype(int) + selected_b.astype(int)
    outcome_sum = paired["outcome_A"] * selected_a + paired["outcome_B"] * selected_b
    observed[f"covered_{creative}"] = multiplicity.gt(0)
    observed[f"y_{creative}"] = outcome_sum / multiplicity.where(multiplicity.gt(0))

stratum_rows = []
for a_choice, b_choice in ((0, 0), (0, 1), (1, 0), (1, 1)):
    mask = paired["choice_A"].eq(a_choice) & paired["choice_B"].eq(b_choice)
    count = int(mask.sum())
    if count == 0:
        raise ValueError("Expected all four choice strata in these Q3 datasets")
    row: dict[str, object] = {
        "stratum": f"{a_choice}{b_choice}",
        "requests": count,
        "weight": count / N,
        "A_observed_cvr": float(paired.loc[mask, "outcome_A"].mean()),
        "B_observed_cvr": float(paired.loc[mask, "outcome_B"].mean()),
    }
    for creative in (0, 1):
        covered = mask & observed[f"covered_{creative}"]
        row[f"creative_{creative}_covered"] = int(covered.sum())
        row[f"creative_{creative}_mean"] = (
            float(observed.loc[covered, f"y_{creative}"].mean())
            if covered.any()
            else "unobserved"
        )
    stratum_rows.append(row)
strata = pd.DataFrame(stratum_rows).set_index("stratum", drop=False)
show_table(strata.reset_index(drop=True), "Choice strata and observed creative means")

coverage_rows = []
for creative in (0, 1):
    covered = observed[f"covered_{creative}"]
    coverage_rows.append(
        {
            "creative": creative,
            "covered_requests": int(covered.sum()),
            "unobserved_requests": int((~covered).sum()),
            "coverage_fraction": float(covered.mean()),
            "covered_population_cvr": float(
                observed.loc[covered, f"y_{creative}"].mean()
            ),
            "disagreement_requests": int(disagreement.sum()),
            "disagreement_cvr": float(
                observed.loc[disagreement, f"y_{creative}"].mean()
            ),
        }
    )
creative_coverage = pd.DataFrame(coverage_rows)
show_table(creative_coverage, "Union-of-logs coverage, counting requests once")
display(
    Markdown(
        "On the disagreement population, both creative means are observable: "
        + ", ".join(
            f"creative {int(row.creative)} = {row.disagreement_cvr:.3%}"
            for row in creative_coverage.itertuples()
        )
        + ". These are overlap-population means, not population CVRs. Pooling "
        "the CSV rows double-weights agreement requests for the chosen creative; "
        "even deduplicating cannot supply the missing alternative. Unique IDs "
        "alone provide no exchangeability or extrapolation assumption."
    )
)

# %% [markdown]
# ## 4. Sharp bounds and the missing counterfactuals
#
# The exact stratum decomposition is
#
# $$\mu_0=p_{00}m_{0,00}+p_{01}m_{0,01}+p_{10}m_{0,10}
#             +p_{11}\theta_0=L_0+p_{11}\theta_0,$$
# $$\mu_1=p_{01}m_{1,01}+p_{10}m_{1,10}+p_{11}m_{1,11}
#             +p_{00}\theta_1=L_1+p_{00}\theta_1,$$
#
# where $\theta_0=E[Y_0\mid 11]$ and $\theta_1=E[Y_1\mid 00]$ are unknown.
# Thus $\mu_0\in[L_0,L_0+p_{11}]$ and
# $\mu_1\in[L_1,L_1+p_{00}]$. With outcomes bounded in $[0,1]$, these are
# **sharp worst-case identification bounds**: setting all missing outcomes to 0
# or 1 attains each endpoint under stable realized potential outcomes. Intermediate
# finite-sample values lie on the attainable binary-outcome grid; response means
# allow the whole continuum. No restriction couples the two missing groups, so
# the sharp contrast bounds are $[L_0-U_1,U_0-L_1]$.
#
# For the actual finite request set these bounds are exact under the fixed-outcome
# assumption. As population claims, their plug-in endpoints also have sampling
# error. For stable stochastic response means, the same equations define the
# population identified set, and observed mean outcomes estimate the known terms.
# The interval between identification endpoints is **not a 95% confidence interval**.

# %%
ALPHA = 0.05
# Four endpoint sample means, each bounded in [0, 1]; two tails per endpoint.
hoeffding_radius = math.sqrt(math.log(8 / ALPHA) / (2 * N))
bound_rows = []
for creative in (0, 1):
    covered = observed[f"covered_{creative}"]
    lower_summands = observed[f"y_{creative}"].fillna(0).to_numpy()
    upper_summands = lower_summands + (~covered).to_numpy(dtype=float)
    lower = float(lower_summands.mean())
    upper = float(upper_summands.mean())
    bound_rows.append(
        {
            "creative": creative,
            "known_contribution": lower,
            "missing_mass": float((~covered).mean()),
            "identification_lower": lower,
            "identification_upper": upper,
            "conservative_95_envelope_lower": max(0.0, lower - hoeffding_radius),
            "conservative_95_envelope_upper": min(1.0, upper + hoeffding_radius),
        }
    )
bounds = pd.DataFrame(bound_rows).set_index("creative", drop=False)
show_table(bounds.reset_index(drop=True), "Identification bounds and sampling envelope")
L0 = float(bounds.loc[0, "identification_lower"])
U0 = float(bounds.loc[0, "identification_upper"])
L1 = float(bounds.loc[1, "identification_lower"])
U1 = float(bounds.loc[1, "identification_upper"])
P11 = float(strata.loc["11", "weight"])
P00 = float(strata.loc["00", "weight"])
contrast_lower = L0 - U1
contrast_upper = U0 - L1
if contrast_lower > 0:
    ranking = "Creative 0 has higher population CVR throughout the identified set."
elif contrast_upper < 0:
    ranking = "Creative 1 has higher population CVR throughout the identified set."
else:
    ranking = "Neither population creative ranking is identified by these logs."
display(
    Markdown(
        f"**Creative 0: [{L0:.5f}, {U0:.5f}]; creative 1: "
        f"[{L1:.5f}, {U1:.5f}].** The sharp bound for "
        f"$\\mu_0-\\mu_1$ is **[{contrast_lower:.5f}, {contrast_upper:.5f}]**. "
        + ranking
        + f" The simultaneous Hoeffding endpoint radius is {hoeffding_radius:.5f}."
    )
)

# %% [markdown]
# The optional conservative 95% envelope expands the empirical identification
# endpoints by $\epsilon=\sqrt{\log(8/0.05)/(2n)}$, clipped to $[0,1]$.
# A union bound covers both tails of all four endpoints simultaneously. Under
# iid requests from the target population, bounded outcomes, and the stable
# response assumptions above, the envelope contains the population identified
# sets with probability at least 95%. It does not shrink the missing-outcome
# region or turn the identification interval itself into a confidence interval.
# Request dependence (for example repeated users) would require cluster-level
# inference; those cluster identifiers are not supplied. No sampling inference
# is needed if the target is exactly this fixed request set with fixed outcomes.
#
# A sensitivity grid below varies the **two distinct** unknown means separately.
# Each entry is $\mu_0-\mu_1=L_0-L_1+p_{11}\theta_0-p_{00}\theta_1$.
# Any point within the stated ranges requires an assumption about the missing
# groups. The grid is not an estimate or prior distribution for those means.

# %%
grid_values = np.linspace(0, 1, 5)
sensitivity_rows = []
for theta_0 in grid_values:
    for theta_1 in grid_values:
        mu_0 = L0 + P11 * float(theta_0)
        mu_1 = L1 + P00 * float(theta_1)
        sensitivity_rows.append(
            {
                "theta_0_in_11": float(theta_0),
                "theta_1_in_00": float(theta_1),
                "mu_0": mu_0,
                "mu_1": mu_1,
                "mu_0_minus_mu_1": mu_0 - mu_1,
            }
        )
sensitivity = pd.DataFrame(sensitivity_rows)
show_table(
    sensitivity.pivot(
        index="theta_0_in_11", columns="theta_1_in_00", values="mu_0_minus_mu_1"
    ),
    "Sensitivity: rows are theta_0 in stratum 11; columns are theta_1 in stratum 00",
)
display(
    Markdown(
        f"Creative 0 ranks above creative 1 exactly when "
        f"$\\theta_1 < ({L0 - L1:.5f} + {P11:.5f}\\theta_0)/{P00:.5f}$. "
        "This makes the extra counterfactual assumption needed for a ranking explicit."
    )
)

# %% [markdown]
# ## 5. Policy value comparison uses the request pairs
#
# Policy performance is observed even though each creative's population CVR is
# only partially identified. Let $D_t=Y_{S_B,t}-Y_{S_A,t}\in[-1,1]$. Estimate
# $V_B-V_A$ by $\bar D$ and its standard error by $s_D/\sqrt n$, preserving the
# within-request covariance. This uses bounded Bernoulli **paired moments**
# directly rather than treating 200,000 log rows as independent observations.
# The 95% normal interval is an iid-request large-sample approximation; the
# Hoeffding interval is a conservative bounded-variable alternative.
# On fixed-outcome agreement rows $D_t=0$, but simulator redraws could produce
# agreement differences and are retained rather than silently set to zero.

# %%
differences = (paired["outcome_B"] - paired["outcome_A"]).to_numpy(dtype=float)
policy_difference = float(differences.mean())
paired_se = float(differences.std(ddof=1) / math.sqrt(N))
z_975 = NormalDist().inv_cdf(0.975)
policy_hoeffding_radius = math.sqrt(2 * math.log(2 / ALPHA) / N)
policy_summary = {
    "requests": N,
    "A_policy_cvr": float(paired["outcome_A"].mean()),
    "B_policy_cvr": float(paired["outcome_B"].mean()),
    "B_minus_A": policy_difference,
    "paired_standard_error": paired_se,
    "paired_normal_95_lower": max(-1.0, policy_difference - z_975 * paired_se),
    "paired_normal_95_upper": min(1.0, policy_difference + z_975 * paired_se),
    "hoeffding_95_lower": max(-1.0, policy_difference - policy_hoeffding_radius),
    "hoeffding_95_upper": min(1.0, policy_difference + policy_hoeffding_radius),
    "B_better_requests": int((differences > 0).sum()),
    "A_better_requests": int((differences < 0).sum()),
    "equal_outcome_requests": int((differences == 0).sum()),
}
show_table(pd.DataFrame([policy_summary]), "Paired policy performance")
stratum_policy_difference = sum(
    float(row.weight) * (float(row.B_observed_cvr) - float(row.A_observed_cvr))
    for row in strata.itertuples(index=False)
)
assert math.isclose(policy_difference, stratum_policy_difference, abs_tol=1e-12)
policy_result = (
    "B has higher observed policy value"
    if policy_difference > 0
    else "A has higher observed policy value"
    if policy_difference < 0
    else "The observed policy values are equal"
)
display(
    Markdown(
        f"**{policy_result}**: B minus A = "
        f"**{100 * policy_difference:.3f} percentage points**, with paired SE "
        f"{100 * paired_se:.3f} percentage points and approximate 95% interval "
        f"[{100 * policy_summary['paired_normal_95_lower']:.3f}, "
        f"{100 * policy_summary['paired_normal_95_upper']:.3f}] percentage points. "
        "This estimates a policy contrast on the shared request distribution, "
        "not a creative's population contrast."
    )
)

# %% [markdown]
# ## 6. Independent 50:50 exploration
#
# If an exploratory policy chooses each creative with probability 0.5
# **independently of context and potential outcomes on every request**, then
# $E[Y\mid S=i]=E[Y_i]=\mu_i$. Its per-creative sample average is unbiased
# conditional on a nonempty randomized arm (and consistent); random finite
# samples will not exactly equal the population CVRs. With a fixed request set,
# $n^{-1}\sum_t 2\mathbf{1}(S_t=i)Y_t$ is also an unconditionally unbiased
# Horvitz-Thompson estimator for that set's mean. A balanced marginal traffic
# split alone does not imply this independence or conditional positivity.
#
# No exploration log is supplied, so no numerical exploratory empirical CVRs,
# realized action counts, or confidence intervals can be reported. Under the
# stable-outcome model its population per-creative means must lie in the bounds
# already derived. Its expected overall CVR is $(\mu_0+\mu_1)/2$, whose sharp
# range is half the sums of the creative endpoints. This is a range for an
# expectation, not a bound forcing a future finite-sample empirical rate inside it.

# %%
exploration_bounds = {
    "expected_policy_cvr_lower": (L0 + L1) / 2,
    "expected_policy_cvr_upper": (U0 + U1) / 2,
    "actual_randomized_log_available": False,
}
display(
    Markdown(
        "Independent 50:50 exploration would identify the two population "
        "creative means. The current logs allow its **expected overall CVR** "
        f"to range from **{exploration_bounds['expected_policy_cvr_lower']:.5f}** "
        f"to **{exploration_bounds['expected_policy_cvr_upper']:.5f}**; "
        "they do not identify a point within that range."
    )
)

# %% [markdown]
# ## 7. Visual evidence
#
# The first figure separates observed stratum means from unknown agreement
# counterfactuals. The second shows empirical conditional rates alongside the
# population identification bounds: the Wilson intervals answer a different
# question from the horizontal population intervals. Separate legends identify
# creative colors and the interval/marker meanings. The final figure displays
# which ranking follows from each pair of missing-group mean assumptions.

# %%
colors = ("#176B87", "#B85042")
fig, ax = plt.subplots(figsize=(9, 4.6))
x_positions = np.arange(len(strata))
for creative in (0, 1):
    for position, row in enumerate(strata.itertuples(index=False)):
        value = getattr(row, f"creative_{creative}_mean")
        x_value = position + (creative - 0.5) * 0.22
        if isinstance(value, str):
            ax.plot(
                [x_value, x_value],
                [0, 1],
                color=colors[creative],
                linestyle=":",
                linewidth=2,
                alpha=0.65,
            )
            ax.text(
                x_value, 0.5, " ? ", ha="center", va="center", color=colors[creative]
            )
        else:
            ax.scatter(x_value, value, color=colors[creative], s=65, zorder=3)
    ax.scatter([], [], color=colors[creative], label=f"Creative {creative}")
ax.set(
    xticks=x_positions,
    xticklabels=[
        f"{row.stratum}\nn={row.requests:,}; weight={row.weight:.1%}"
        for row in strata.itertuples(index=False)
    ],
    xlabel="Choice stratum (A, B); dotted line = unobserved mean in [0, 1]",
    ylabel="Conversion probability",
    ylim=(-0.04, 1.04),
    title="Disagreement observes both creatives; agreement leaves one unknown",
)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(ARTIFACTS / "q3_stratum_means.png", bbox_inches="tight")
plt.show()
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.6))
for creative in (0, 1):
    row = bounds.loc[creative]
    ax.plot(
        [row["conservative_95_envelope_lower"], row["conservative_95_envelope_upper"]],
        [creative, creative],
        color=colors[creative],
        linewidth=13,
        alpha=0.15,
    )
    ax.plot(
        [row["identification_lower"], row["identification_upper"]],
        [creative, creative],
        color=colors[creative],
        linewidth=5,
    )
    for policy, marker, offset in (("A", "o", -0.11), ("B", "s", 0.11)):
        rate_row = rates.loc[
            rates["creative"].eq(creative) & rates["policy"].eq(policy)
        ].iloc[0]
        rate = float(rate_row["conditional_cvr"])
        ax.errorbar(
            rate,
            creative + offset,
            xerr=np.array(
                [
                    [rate - rate_row["wilson_95_lower"]],
                    [rate_row["wilson_95_upper"] - rate],
                ]
            ),
            fmt=marker,
            color=colors[creative],
            capsize=3,
        )
ax.set(
    yticks=[0, 1],
    yticklabels=["Creative 0", "Creative 1"],
    xlabel="Conversion probability",
    ylim=(-0.5, 1.7),
    xlim=(0, 1),
    title="Conditional rates do not point-identify population creative CVRs",
)
creative_legend = ax.legend(
    handles=[
        Line2D(
            [], [], color=colors[creative], linewidth=5, label=f"Creative {creative}"
        )
        for creative in (0, 1)
    ],
    title="Creative (color)",
    loc="upper left",
    fontsize=8,
    title_fontsize=8,
)
ax.add_artist(creative_legend)
ax.legend(
    handles=[
        Line2D(
            [],
            [],
            color="0.35",
            linewidth=13,
            alpha=0.15,
            label="95% conservative sampling envelope",
        ),
        Line2D(
            [],
            [],
            color="0.35",
            linewidth=5,
            label="Population identification interval",
        ),
        *[
            Line2D(
                [],
                [],
                color="0.35",
                linewidth=1,
                marker=marker,
                markersize=6,
                label=f"Policy {policy} selected CVR, Wilson 95%",
            )
            for policy, marker in (("A", "o"), ("B", "s"))
        ],
    ],
    title="Estimate / interval",
    loc="upper right",
    fontsize=8,
    title_fontsize=8,
)
fig.tight_layout()
fig.savefig(ARTIFACTS / "q3_identification_bounds.png", bbox_inches="tight")
plt.show()
plt.close(fig)

theta_axis = np.linspace(0, 1, 201)
theta_0_mesh, theta_1_mesh = np.meshgrid(theta_axis, theta_axis)
contrast_mesh = L0 - L1 + P11 * theta_0_mesh - P00 * theta_1_mesh
fig, ax = plt.subplots(figsize=(7.2, 5.5))
color_limit = float(np.abs(contrast_mesh).max())
image = ax.pcolormesh(
    theta_0_mesh,
    theta_1_mesh,
    contrast_mesh,
    shading="auto",
    cmap="RdBu",
    vmin=-color_limit,
    vmax=color_limit,
)
if contrast_lower < 0 < contrast_upper:
    contour = ax.contour(
        theta_0_mesh, theta_1_mesh, contrast_mesh, levels=[0], colors="black"
    )
    ax.clabel(contour, fmt={0: "Equal population CVRs"}, fontsize=8)
ax.set(
    xlabel="Unknown creative 0 mean in stratum 11 (theta_0)",
    ylabel="Unknown creative 1 mean in stratum 00 (theta_1)",
    title="Creative ranking depends on unobserved agreement counterfactuals",
)
fig.colorbar(image, ax=ax, label="Population CVR contrast: creative 0 minus creative 1")
fig.tight_layout()
fig.savefig(ARTIFACTS / "q3_counterfactual_sensitivity.png", bbox_inches="tight")
plt.show()
plt.close(fig)

# %% [markdown]
# ## 8. Operational implications and limitations
#
# Log request and user/cluster IDs, decision-time context, eligible creatives,
# chosen action, policy/version, the **actual conditional action probability**,
# outcome horizon and outcome timestamp. Preserve a randomized exploration
# bucket with positive probability for every relevant creative/context pair.
# Confirm that simulator outcomes are shared fixed potential outcomes or fresh
# draws from policy-invariant response distributions before interpreting pairs.
#
# With logged context, conditional exchangeability and known correct conditional
# propensities, IPS can estimate target-policy values or each creative's mean.
# DR additionally uses an outcome model and is consistent when either that model
# or the propensity model is correct, under the same consistency/exchangeability
# and overlap conditions. Deterministic policies may assign probability zero to
# an alternative in some contexts; neither IPS nor DR solves that support gap.
# Large weights also increase variance. The sample action ratios here cannot
# substitute for conditional propensities. Missing features, pooled logs, and
# unique request IDs do not justify a point estimate of population creative CVRs.
#
# The calculations describe these simulated requests. Generalizing to future
# traffic requires a stable request distribution and simulator validity as
# stipulated by the assignment; clustered or time-dependent traffic requires
# inference suited to that dependence. The normal and Hoeffding calculations
# explicitly assume independent requests. Identification conclusions do not
# depend on choosing a normal interval over another sampling interval.

# %%
summary: dict[str, object] = {
    "question": "Q3",
    "target": "Population creative CVRs over the common request distribution",
    "input_audit": [audit_a, audit_b],
    "alignment": alignment,
    "agreement_audit": agreement_audit,
    "agreement_requests": int(agreement.sum()),
    "disagreement_requests": int(disagreement.sum()),
    "agreement_outcome_discrepancies": int(outcome_conflict.sum()),
    "fixed_potential_outcomes_compatible": STABLE_REALIZED_OUTCOMES_COMPATIBLE,
    "empirical_conditional_rates": json_records(rates),
    "choice_strata": json_records(strata.reset_index(drop=True)),
    "creative_observed_coverage": json_records(creative_coverage),
    "creative_bounds": json_records(bounds.reset_index(drop=True)),
    "creative_0_minus_1_identification_bounds": [contrast_lower, contrast_upper],
    "population_ranking_conclusion": ranking,
    "sensitivity_grid": json_records(sensitivity),
    "paired_policy_comparison": policy_summary,
    "independent_half_half_exploration": exploration_bounds,
    "uncertainty": {
        "identification_interval_is_95_confidence_interval": False,
        "endpoint_envelope_method": "Union-bound Hoeffding for four bounded means",
        "simultaneous_confidence_level": 1 - ALPHA,
        "endpoint_hoeffding_radius": hoeffding_radius,
        "policy_normal_interval_method": "Paired request moments, iid-request CLT",
        "policy_hoeffding_radius": policy_hoeffding_radius,
        "request_independence_assumed": True,
    },
    "assumptions_and_caveats": [
        "CSV index IDs are common request IDs, supported by assignment and full coverage.",
        "Fixed request-level outcomes yield exact finite-request sharp bounds if consistent.",
        "No agreement conflicts is compatible with, but does not prove, fixed outcomes.",
        "Stochastic interpretation requires policy-invariant means and unbiased simulator draws.",
        "Stochastic agreement observations are averaged; their means remain estimated.",
        "Population confidence calculations assume iid requests and a stable distribution.",
        "Missing agreement counterfactuals prevent point identification and may prevent ranking.",
        "Marginal action shares are not conditional propensities.",
        "No randomized exploration log or observed exploration rates are available.",
        "IPS/DR require consistency, conditional exchangeability and overlap.",
    ],
    "figure_paths": [
        "artifacts/q3_stratum_means.png",
        "artifacts/q3_identification_bounds.png",
        "artifacts/q3_counterfactual_sensitivity.png",
    ],
}
summary_path = ARTIFACTS / "q3_summary.json"
summary_path.write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
)
display(
    Markdown(
        f"**Conclusion.** {ranking} The sharp creative CVR ranges are "
        f"[{L0:.5f}, {U0:.5f}] and [{L1:.5f}, {U1:.5f}]. "
        f"{policy_result}, with B minus A equal to {policy_difference:.5f}. "
        "Independent 50:50 exploration would identify each creative's population "
        "mean, but that log is absent. Figures and the finite, builtin-type JSON "
        f"summary were written to `{ARTIFACTS.relative_to(ROOT)}`."
    )
)
