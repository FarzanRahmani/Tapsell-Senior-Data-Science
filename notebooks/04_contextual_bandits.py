# %% [markdown]
# # Q4. Creative recommendation as a contextual bandit
#
# **Decision:** use calibrated CVR estimation inside a contextual exploration
# policy, with a persistent randomized audit bucket. These are complementary
# components: a CVR model predicts outcomes; a bandit policy decides which
# outcomes we get to observe.
#
# This notebook is self-contained. It explains the formal problem, compares
# modeling choices, and runs a seeded simulation with paired request streams.
# The simulation is illustrative, **not an estimate from the supplied CSVs**.

# %%
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from numpy.typing import NDArray
from scipy.stats import t

ROOT = next(
    path for path in [Path.cwd(), *Path.cwd().parents] if (path / "datasets").is_dir()
)
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
plt.rcParams.update(
    {"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False}
)
SEED = 20251119
display(Markdown("All experiments below are synthetic; seed = **20251119**."))

# %% [markdown]
# ## 1. Formalization and the information available at decision time
#
# At request $t$, observe context $X_t=(u_t,z_t)$ and the eligible creative set
# $\mathcal A_t$. Draw $A_t\sim\pi_t(\cdot\mid X_t,H_{t-1})$ and receive
# $R_t=v_{A_t}Y_t(A_t)$, potentially after delay $D_t$. Log the request ID,
# timestamp, features available then, candidate set, chosen action, exact
# conditional propensity, model/policy version, value and eventual event time.
#
# The goal is large cumulative expected revenue, equivalently low contextual
# pseudo-regret:
# $$\mathcal R_T=\sum_{t=1}^T\left[
# \max_{a\in\mathcal A_t}v_a\mu_a(X_t)-v_{A_t}\mu_{A_t}(X_t)\right],
# \quad \mu_a(x)=\Pr(Y(a)=1\mid X=x).$$
# Only the chosen action's outcome is observed. Contexts are exogenous in the
# basic bandit model. Each request has one decision, but learning spans many
# requests. If actions change future user state, fatigue, or retention, the
# one-step formulation misses long-term effects and an MDP may be needed.
# With equal $v_a$, maximizing expected revenue reduces to maximizing CVR.
#
# **Non-contextual baseline:** independent Beta-Bernoulli Thompson sampling:
# $\theta_a\sim\mathrm{Beta}(\alpha_a,\beta_a)$; pick
# $\arg\max_a v_a\theta_a$ and update successes/failures for mature feedback.
# This shares no information across users and cannot personalize.
# **Contextual version:** estimate $\mu_a(x)$ with a feature model, then use
# posterior sampling, a justified confidence bound, or an explicit randomized
# exploration policy. Independent Beta posteriors per context are adequate for
# the finite two-context demonstration below, not millions of user IDs.

# %% [markdown]
# ## 2. Comparison of the two approaches
#
# | Aspect | CVR estimation + greedy serving | Contextual bandit policy |
# |:--|:--|:--|
# | Main task | Estimate calibrated outcome probability | Allocate traffic while learning |
# | Strength | Rich features, transfer to new creatives, calibration and auditability | Explicit exploration, online learning and measurable regret |
# | Main risk | Self-reinforcing selection, cold start and no coverage of alternatives | Exploration costs revenue; uncertain or misspecified models can harm users |
# | Partial feedback | Needs overlap and a valid logging design for population claims | Creates overlap if exploration is designed and logged correctly |
# | Late feedback | Mature labels, delayed likelihood, or censoring-aware training | Pending events must not be recorded as failures; exploration adapts more slowly |
# | Scale | Fast batch training and cached scoring | Candidate retrieval, posterior state and low-latency scoring add complexity |
# | Nonstationarity | Time-based validation and retraining | Sliding windows/discounting and change detection; forgetting weakens stationary guarantees |
# | Evaluation | Log loss, Brier score, calibration and randomized revenue tests | Policy value, uncertainty, exploration cost, guardrails and delayed revenue |
#
# A greedy policy based on an excellent model can be appropriate after sufficient
# exploration. A bandit is not automatically better: it requires support,
# trustworthy feedback and a suitable uncertainty model. A hybrid is practical.

# %% [markdown]
# ## 3. Controlled experiment: context changes which creative is best
#
# We simulate two equally frequent contexts and two creatives. Their CVRs are
# $(0.02,0.08)$ in context 0 and $(0.10,0.03)$ in context 1. The optimal creative
# therefore changes by context. Both creatives have value 1. We compare:
# uniform random, a contextual greedy learner, contextual epsilon-greedy
# ($\epsilon=0.10$), non-contextual Thompson sampling, and contextual Thompson
# sampling. All learners start from Beta(1,1) priors. Feedback is immediate and
# stationary here; this deliberately omits delays to isolate selection effects.
#
# Every method sees the same contexts **and the same latent potential outcomes**
# in a replicate. Learners receive only the selected outcome. We repeat over
# independent seeds; confidence intervals use the replicate as the sampling unit.
# No learner receives the true probabilities. Pseudo-regret uses them only for
# evaluation, so it is unavailable in production logs.
#
# The greedy baseline uses Beta(1,1)-smoothed means. Its initial prediction of
# 0.5 is optimistic relative to these rare outcomes and encourages early action
# switching as estimates shrink. It has no explicit randomized exploration floor,
# but this initialization can make it strong in an easy stationary environment.

# %%
TRUE_CVR = np.array([[0.02, 0.08], [0.10, 0.03]])
METHODS = [
    "Uniform random",
    "Contextual greedy",
    "Contextual epsilon-greedy",
    "Global Thompson",
    "Contextual Thompson",
]
N_REQUESTS = 12_000
N_REPLICATES = 30


def simulate_replicate(
    seed: int,
) -> tuple[pd.DataFrame, dict[str, NDArray[np.float64]]]:
    """Evaluate policies on paired synthetic requests with chosen-only feedback."""
    environment = np.random.default_rng(seed)
    contexts = environment.integers(0, 2, size=N_REQUESTS)
    potential = environment.random((N_REQUESTS, 2)) < TRUE_CVR[contexts]
    records: list[dict[str, str | float | int]] = []
    trajectories: dict[str, NDArray[np.float64]] = {}
    for method_index, method in enumerate(METHODS):
        rng = np.random.default_rng(np.random.SeedSequence([seed, method_index, 7]))
        successes = np.ones((2, 2))
        failures = np.ones((2, 2))
        regret = np.empty(N_REQUESTS)
        rewards = np.empty(N_REQUESTS)
        for step, context in enumerate(contexts):
            state = 0 if method == "Global Thompson" else int(context)
            if method == "Uniform random":
                action = int(rng.integers(2))
            elif "Thompson" in method:
                action = int(np.argmax(rng.beta(successes[state], failures[state])))
            elif method == "Contextual epsilon-greedy" and rng.random() < 0.10:
                action = int(rng.integers(2))
            else:
                posterior_mean = successes[state] / (successes[state] + failures[state])
                tied = np.flatnonzero(posterior_mean == posterior_mean.max())
                action = int(rng.choice(tied))
            reward = int(potential[step, action])
            successes[state, action] += reward
            failures[state, action] += 1 - reward
            rewards[step] = reward
            regret[step] = TRUE_CVR[context].max() - TRUE_CVR[context, action]
        trajectories[method] = regret.cumsum()
        records.append(
            {
                "replicate_seed": seed,
                "policy": method,
                "realized_cvr": float(rewards.mean()),
                "pseudo_regret": float(regret.sum()),
            }
        )
    return pd.DataFrame(records), trajectories


replicate_frames: list[pd.DataFrame] = []
all_trajectories: dict[str, list[NDArray[np.float64]]] = {
    method: [] for method in METHODS
}
for replicate in range(N_REPLICATES):
    frame, paths = simulate_replicate(SEED + replicate)
    replicate_frames.append(frame)
    for method in METHODS:
        all_trajectories[method].append(paths[method])
simulation = pd.concat(replicate_frames, ignore_index=True)
summary = simulation.groupby("policy", sort=False).agg(
    mean_cvr=("realized_cvr", "mean"),
    se_cvr=("realized_cvr", "sem"),
    mean_regret=("pseudo_regret", "mean"),
    se_regret=("pseudo_regret", "sem"),
)
critical = float(t.ppf(0.975, N_REPLICATES - 1))
summary["cvr_ci_low"] = summary.mean_cvr - critical * summary.se_cvr
summary["cvr_ci_high"] = summary.mean_cvr + critical * summary.se_cvr
display(summary.round(5))
assert (simulation.pseudo_regret >= 0).all()
assert simulation.shape[0] == N_REPLICATES * len(METHODS)

# %%
fig, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
steps = np.arange(1, N_REQUESTS + 1)
for method in METHODS:
    paths_array = np.asarray(all_trajectories[method])
    mean = paths_array.mean(axis=0)
    half_width = critical * paths_array.std(axis=0, ddof=1) / np.sqrt(N_REPLICATES)
    axis.plot(steps[::100], mean[::100], label=method)
    axis.fill_between(
        steps[::100], (mean - half_width)[::100], (mean + half_width)[::100], alpha=0.12
    )
axis.set(
    xlabel="Requests",
    ylabel="Cumulative expected conversions forgone",
    title="Synthetic paired experiment: value of context and exploration",
)
axis.legend(fontsize=8)
fig.savefig(ARTIFACTS / "q4_regret.png", dpi=180, bbox_inches="tight")
plt.show()

paired = simulation.pivot(
    index="replicate_seed", columns="policy", values="realized_cvr"
)
paired_difference = paired["Contextual Thompson"] - paired["Contextual greedy"]
paired_mean = float(paired_difference.mean())
paired_half_width = float(critical * paired_difference.sem())
display(
    Markdown(
        f"Contextual Thompson minus contextual greedy realized CVR: "
        f"**{100 * paired_mean:.3f} percentage points**, replicate-based paired "
        f"95% t interval [{100 * (paired_mean - paired_half_width):.3f}, "
        f"{100 * (paired_mean + paired_half_width):.3f}]. "
        "This is conditional on this synthetic environment and these hyperparameters. "
        "It does not prove that Thompson sampling always wins."
    )
)

# %% [markdown]
# ## 4. Production design addressing the three business challenges
#
# 1. **Late events:** define the attribution window and deduplicate by impression
#    ID. Join events back to the original decision. Keep pending observations
#    separate from finalized negatives. Model $P(Y=1,D\le a\mid x,a_t)$ with
#    censoring awareness, monitor event-delay distributions and backfill labels.
#    Q2 demonstrates why treating pending labels as failures changes rankings.
# 2. **Partial feedback:** reserve independent uniform traffic and log exact
#    action probabilities at serving time, including candidate retrieval.
#    Epsilon-greedy has known probabilities; Thompson sampling needs an actual
#    propensity calculation/approximation, not the realized score as a proxy.
#    Monitor support, weight tails and effective sample size before off-policy
#    evaluation. Q3 shows what cannot be recovered without this information.
# 3. **Rare outcomes and scale:** stream aggregated counts, use embeddings and
#    shared feature models, monitor calibrated probabilities and mature revenue.
#    If retaining all positives and a fraction $s$ of negatives independently
#    conditional on $(x,y)$, fit the population likelihood with inverse retention
#    weights, or correct sampled posterior $q$ via
#    $$p=\frac{s q}{1-q+s q}.$$
#    Derivation: $q=p/[p+s(1-p)]$. This correction assumes all positives are kept
#    and known negative retention; arbitrary SMOTE/class weighting does not
#    preserve population probabilities. Validate using untouched mature traffic.
# 4. **Safe rollout:** start with logging and an A/A check, validate offline on
#    a time split, run a randomized canary, and expand using predeclared mature
#    revenue and user-experience guardrails. Account for repeated users, delayed
#    stopping and budget interference. Q1's daily adjustment does not address
#    these automatically. Own rollout with engineering and product, assign an
#    on-call owner, and retain a rollback policy and immutable policy versions.
#
# With known propensity $e(a\mid x)>0$, IPS evaluates policy $\pi$ through
# $\widehat V_{IPS}=n^{-1}\sum_t\pi(A_t\mid X_t)R_t/e(A_t\mid X_t)$.
# A cross-fitted doubly robust estimator combines a reward model with a weighted
# residual. Neither creates information where support is zero. Correlated
# requests require clustered uncertainty estimates. Online randomization remains
# the decisive validation of an adaptive policy.

# %% [markdown]
# ## 5. Recommendations and references
#
# Start with a well-calibrated feature-based CVR model and explicit small
# randomized exploration. Test contextual Thompson sampling against this baseline
# only after delayed labels, conditional propensity logging and guardrails work.
# Retain the audit bucket even after rollout. Optimizing clicks alone can hurt
# advertiser value if the real billing event is installation or purchase; define
# the reward and attribution window with stakeholders first.
#
# - Auer, Cesa-Bianchi & Fischer (2002), *Finite-time Analysis of the Multiarmed
#   Bandit Problem*, Machine Learning 47, DOI: 10.1023/A:1013689704352.
# - Li et al. (2010), *A Contextual-Bandit Approach to Personalized News Article
#   Recommendation*, WWW, DOI: 10.1145/1772690.1772758.
# - Dudik, Langford & Li (2011), *Doubly Robust Policy Evaluation and Learning*,
#   ICML; https://arxiv.org/abs/1103.4601.
# - Chapelle (2014), *Modeling Delayed Feedback in Display Advertising*, KDD,
#   DOI: 10.1145/2623330.2623634.

# %%
result = {
    "synthetic": True,
    "seed": SEED,
    "requests_per_replicate": N_REQUESTS,
    "replicates": N_REPLICATES,
    "true_cvr": TRUE_CVR.tolist(),
    "policies": summary.reset_index().to_dict(orient="records"),
    "paired_thompson_minus_greedy": {
        "estimate": paired_mean,
        "ci_low": paired_mean - paired_half_width,
        "ci_high": paired_mean + paired_half_width,
    },
}
(ARTIFACTS / "q4_summary.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
)
display(Markdown("Saved the synthetic experiment summary and figure to `artifacts/`."))
