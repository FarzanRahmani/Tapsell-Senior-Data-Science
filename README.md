# Tapsell Senior Data Science Assessment

Reproducible answers to the three required questions and optional bandit section
of the Tapsell Senior Data Scientist assignment. Each question has a separate,
self-contained Jupyter notebook with explanations, executed outputs, tables, and
figures. A LaTeX report brings the results together.

Start with the [report PDF](report/report.pdf), or open the notebooks listed below.
The project name in `pyproject.toml` is `tapsell-senior-data-science`.

## Requirements

- An existing Python installation to install and invoke `uv` using the commands
  below. The project itself runs on Python 3.12, which `uv` can download.
- Internet access for the initial Python and dependency downloads.
- Git if you want to use the repository's pre-commit hooks.
- A LaTeX distribution providing `pdflatex` to rebuild the PDF report, such as
  [TeX Live](https://www.tug.org/texlive/) or
  [MiKTeX](https://miktex.org/). LaTeX is not required to execute the notebooks.

The examples use PowerShell and assume the terminal is open at the repository
root, currently `C:\Users\LENOVO\Desktop\Tapsell`. Paths inside the analyses are
discovered automatically; they are not tied to that absolute location.

## Install Dependencies

Install `uv` with your existing Python interpreter, then create the project
environment using the exact dependency versions in `uv.lock`:

```powershell
python -m pip install --user uv
python -m uv sync --locked
```

`uv sync` creates `.venv/` and obtains Python 3.12 if a suitable interpreter is
not already available. It installs both analysis dependencies and the default
development dependencies, including Ruff and pre-commit. Keep the development
dependencies installed: the validation command records the Ruff version.

No manual virtual-environment activation is needed. The `python -m uv run`
commands below select the project environment automatically. If you already
have the standalone `uv` command on your `PATH`, you can replace `python -m uv`
with `uv` throughout this README.

To check that LaTeX is available before rebuilding the report:

```powershell
pdflatex --version
```

If you install LaTeX while a terminal is open, reopen the terminal so it picks up
the updated `PATH`.

## Run the Project

### Reproduce the Complete Submission

```powershell
python -m uv run --locked python scripts/run_project.py all
```

This command performs the following steps in order:

1. Converts the four percent-format Python sources into Jupyter notebooks.
2. Executes each notebook from the beginning in its own fresh Python kernel.
3. Saves the notebooks with their outputs and generates the JSON summaries and
   PNG figures in `artifacts/`.
4. Validates notebook execution and source consistency, then writes the
   execution manifest.
5. Generates LaTeX tables and numeric macros from the notebook summaries.
6. Runs `pdflatex` three times to resolve references and contents pagination,
   producing `report/report.pdf`.

This regenerates the existing notebooks, artifacts, report tables, and PDF.
Save any notebook edits back to the paired sources before running it; see
[Editing the Notebooks](#editing-the-notebooks).

### Execute Analyses Without LaTeX

```powershell
python -m uv run --locked python scripts/run_project.py execute
```

This executes and validates all four notebooks and saves their outputs. It does
not build the PDF. Q1-Q3 use the supplied CSVs; Q4 runs a seeded synthetic
simulation and does not require additional data.

### Other Runner Actions

Use the same command prefix with any action in this table:

```powershell
python -m uv run --locked python scripts/run_project.py validate
```

| Action | Behavior |
| --- | --- |
| `all` | Execute and validate notebooks, generate report tables, and compile the PDF. Requires LaTeX. |
| `execute` | Rebuild, execute, and validate all four notebooks. No LaTeX required. |
| `validate` | Check existing notebooks for execution counts, error outputs, retained outputs, and consistency with their Python sources; check for summary JSONs and figures; refresh the provenance manifest. Does not execute code. |
| `report` | Validate existing results, regenerate LaTeX tables/macros, and compile the PDF. Does not rerun the analyses. Requires LaTeX. |
| `build` | Convert Python sources into notebooks without executing them. **This clears the existing notebook outputs.** Run `execute` afterward to restore executed notebooks. |

### Use JupyterLab Interactively

```powershell
python -m uv run --locked jupyter lab
```

Open a notebook from `notebooks/` and use **Kernel > Restart Kernel and Run All
Cells**. Each notebook imports its own dependencies, locates its data, and
generates its own results; running another notebook first is unnecessary. Root
discovery supports launching from the project root or from `notebooks/`.

Use a Python kernel belonging to this project's `.venv/`. If imports fail in
Jupyter despite a successful `uv sync`, check the selected kernel and launch
JupyterLab using the command above.

## Repository Structure

```text
Tapsell/
|-- README.md
|-- pyproject.toml
|-- uv.lock
|-- .python-version
|-- .pre-commit-config.yaml
|-- .gitignore
|-- Tapsell-DS-Task (3).pdf
|-- Tapsell-DS-Task (3).md
|-- datasets/
|-- notebooks/
|-- artifacts/
|-- report/
`-- scripts/
```

### Assignment and Configuration

| File | Purpose |
| --- | --- |
| `README.md` | Installation, execution, editing, and repository guide. |
| `Tapsell-DS-Task (3).pdf` | Original assignment, including the traffic-allocation figure. |
| `Tapsell-DS-Task (3).md` | Extracted Markdown version of the assignment. |
| `pyproject.toml` | Project metadata, Python constraint, analysis/development dependencies, Ruff rules, and Jupytext pairing configuration. |
| `uv.lock` | Exact resolved dependency versions for reproducible installation. |
| `.python-version` | Selects the Python 3.12 interpreter family for `uv`. |
| `.pre-commit-config.yaml` | Pins the Ruff hooks used for lint fixes and formatting before commits. |
| `.gitignore` | Excludes local environments, caches, editor settings, ZIP archives, and temporary LaTeX build files. Executed notebooks, results, and the report PDF remain eligible for version control. |
| `DS Task + data.zip` | Original local assignment/data archive, if present. Not read by the code and ignored by Git. |

### Input Data

Keep the supplied filenames unchanged inside `datasets/`.

| File | Purpose |
| --- | --- |
| `datasets/Q1.csv` | Three million requests with creative, algorithm, day, and conversion, used for the adjusted A/B comparison. |
| `datasets/Q2.csv` | Ten thousand impressions with creative, eventual conversion, impression time, and conversion time, used to reconstruct feedback available at time 6000. |
| `datasets/Q3-Alg-A.csv` | Algorithm A's creative choices and outcomes for 100,000 shared simulated requests. |
| `datasets/Q3-Alg-B.csv` | Algorithm B's choices and outcomes for the same requests. The exported request index is used to pair the logs. |

### Notebooks and Paired Sources

Every stem below has two files: `.ipynb` is the executed notebook with retained
outputs, and `.py` is its reviewable Jupytext percent-format source. The command
line runner uses the `.py` files as its source of truth.

| Notebook/source stem | Question and contents |
| --- | --- |
| `notebooks/01_ab_test` | Q1: compare algorithms using a common daily traffic mix, quantify uncertainty, diagnose the pooled comparison, and make a deployment recommendation. |
| `notebooks/02_delayed_feedback` | Q2: reproduce the quoted rates at time 6000, separate delayed feedback from cohort composition, and examine maturity windows. |
| `notebooks/03_selection_bias` | Q3: analyze policy-selected creative rates, pair requests, derive partial-identification bounds, and explain independent exploration. |
| `notebooks/04_contextual_bandits` | Optional Q4: formalize contextual recommendation, compare CVR estimation with bandit policies, and run a clearly labeled synthetic experiment. |

### Generated Analysis Artifacts

The notebooks create these files in `artifacts/`. Regenerate them by executing
the notebooks rather than editing their contents manually.

| File | Purpose |
| --- | --- |
| `q1_summary.json` | Q1 audit, daily statistics, effect estimates, intervals, sensitivity checks, and decision. |
| `q1_daily_context.png` | Daily algorithm traffic shares and conversion rates. |
| `q1_simpson.png` | Traffic-composition diagnostic and pooled versus standardized rates. |
| `q1_effect_intervals.png` | Policy-effect estimates with primary and bootstrap sensitivity intervals. |
| `q2_summary.json` | Cutoff/full-data rates, exact discrepancy decomposition, and maturity-window results. |
| `q2_delay_ecdf.png` | Retrospective empirical conversion-delay distributions. |
| `q2_cohort_rates.png` | Eventual and cutoff-observable rates by impression-time cohort. |
| `q2_maturity_tradeoff.png` | Observed rates and Wilson intervals across maturity windows. |
| `q3_summary.json` | Pairing audit, selected creative rates, choice strata, coverage, bounds, and paired policy comparison. |
| `q3_stratum_means.png` | Which creative outcomes are observed in each pair of policy choices. |
| `q3_identification_bounds.png` | Population CVR identification bounds versus policy-selected empirical rates. |
| `q3_counterfactual_sensitivity.png` | How creative ranking depends on the missing agreement-stratum outcomes. |
| `q4_summary.json` | Simulation settings, per-policy results, and paired policy comparison. These are synthetic results. |
| `q4_regret.png` | Cumulative pseudo-regret in the synthetic bandit experiment. |
| `execution_manifest.json` | Validation timestamp, Python/package versions, executed cell counts, and SHA-256 hashes of inputs, sources, notebooks, and selected project files. |

### Report Files

| File | Purpose |
| --- | --- |
| `report/report.tex` | Editable LaTeX narrative, equations, interpretation, recommendations, and references. |
| `report/report.pdf` | Compiled report for reading or submission. |
| `report/results.tex` | Generated numeric macros and figure filenames used by the report. |
| `report/data_table.tex` | Generated dataset overview. |
| `report/q1_table.tex` | Generated pooled and adjusted A/B estimates. |
| `report/q2_table.tex` | Generated cutoff and eventual conversion rates. |
| `report/q2_decomposition.tex` | Generated decomposition into delay and cohort contributions. |
| `report/q3_empirical.tex` | Generated policy-selected creative rates and Wilson intervals. |
| `report/q3_bounds.tex` | Generated identification bounds and sampling envelopes. |
| `report/q4_table.tex` | Generated synthetic policy comparison. |
| `report/report.aux`, `report/report.out`, `report/report.toc` | Temporary LaTeX reference, bookmark, and contents files; ignored by Git. |
| `report/report.log` | LaTeX build diagnostics; ignored by Git. Inspect it if PDF compilation fails. |

Edit `report/report.tex` for prose changes. The other `.tex` files are generated
from JSON results and will be overwritten by `report` or `all`.

### Scripts and Local Directories

| Path | Purpose |
| --- | --- |
| `scripts/run_project.py` | Main command line entry point for notebook conversion, fresh-kernel execution, validation, provenance, and report compilation. |
| `scripts/render_results.py` | Converts the four notebook JSON summaries and manifest into report tables/macros. Normally called by the main runner. |
| `.venv/` | Local Python environment created by `uv`; ignored by Git. |
| `.git/` | Git repository metadata and installed hooks. |
| `.ruff_cache/`, `__pycache__/`, `.ipynb_checkpoints/` | Rebuildable tool, Python, and notebook caches; ignored by Git. These can also occur inside subdirectories. |
| `.vscode/`, `.kilo/` | Optional local editor/agent configuration; ignored by Git and not required to run the analyses. |

## Editing the Notebooks

The `.py` sources contain `# %%` code-cell markers and `# %% [markdown]` prose
cells. Edit these sources directly, then run `execute` or `all` to regenerate
the notebooks with outputs.

If you edit a notebook in Jupyter instead, save it and explicitly export its
content to the matching source before using the runner. For example:

```powershell
python -m uv run --locked jupytext --to py:percent --output notebooks/01_ab_test.py notebooks/01_ab_test.ipynb
python -m uv run --locked ruff check . --fix
python -m uv run --locked ruff format .
python -m uv run --locked python scripts/run_project.py all
```

Substitute the appropriate filename for the other questions. The runner
reconstructs notebooks from sources, so unsynchronized notebook-only edits would
otherwise be replaced. Editing code or inputs requires re-execution before
refreshing the report; `validate` alone does not rerun calculations.

## Code Quality and Pre-Commit

Check lint rules and formatting without changing files:

```powershell
python -m uv run --locked ruff check .
python -m uv run --locked ruff format --check .
```

Ruff checks both Python files and notebook code, including imports, common bug
patterns, function annotations, and selected style rules. Functions are typed;
the configured line length is 88 characters.

Install the Git hook once per checkout:

```powershell
python -m uv run --locked pre-commit install
```

Run the hooks on all tracked files:

```powershell
python -m uv run --locked pre-commit run --all-files
```

In a newly initialized repository, untracked files are not included in
`--all-files`. To check a specific untracked file, pass its path explicitly:

```powershell
python -m uv run --locked pre-commit run --files notebooks/01_ab_test.py
```

The hooks can modify code to fix lint issues or formatting. After source changes,
rerun the notebook execution workflow so the saved notebooks match their sources.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `No module named uv` | Run `python -m pip install --user uv` using the Python interpreter that will invoke `python -m uv`. |
| A dataset cannot be found | Confirm the four original CSV filenames are under `datasets/`. Run interactive notebooks from the project directory or one of its descendants. |
| Imports fail in a notebook | Run `uv sync --locked` through the command form above, launch JupyterLab through `uv run`, and select the project's Python kernel. |
| Validation reports unexecuted cells, errors, or notebook/source drift | Save/export your intended edits to the `.py` source, then run the `execute` action. |
| `pdflatex` is unavailable | Install TeX Live or MiKTeX and ensure `pdflatex` is on `PATH`. Use `execute` while working without LaTeX. |
| A LaTeX package is missing | Install it using your TeX distribution's package manager, then rerun `report`. |
| `report` fails because results are missing or stale | Run `execute` first, or use `all` to reproduce both analyses and report. |

The notebook outputs and JSON summaries distinguish sampling intervals from
identification bounds. Q4's simulation is illustrative; its results are not
estimates from the supplied advertising logs. Preserve these distinctions when
interpreting or presenting the report.
