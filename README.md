# FLOODABM

FLOODABM couples an agent-based model of household decisions with a catastrophe flood model. It simulates how homeowners and renters respond to floods in New Jersey’s Passaic River Basin (2011–2023).

[Download FLOODABM](https://github.com/WenyuChiou/FLOODABM/releases/latest) · [Quick start](#quick-start) · [Citation](#citing)

![FLOODABM framework diagram showing how flood losses inform household decisions and how adaptation changes insurance, vulnerability, and exposure.](docs/floodabm-framework.png)

## Overview

FLOODABM simulates how homeowners and renters make flood adaptation decisions across 27 census tracts over 13 years of historical flood events. The framework distinguishes four adaptive actions available by homeownership status:

| Action | Available to | Mechanism |
|--------|-------------|-----------|
| Flood Insurance (FI) | Both | Homeowners insure structure and contents, renters insure contents only (NFIP) |
| Elevation and Hardening (EH) | Homeowners | Raise first-floor height to reduce flood vulnerability |
| Buyout Program (BP) | Homeowners | Government acquisition that removes the structure from the floodplain |
| Relocation (RL) | Renters | Move to a different tract to reduce flood exposure |

The flood model calculates household losses. The public tract-depth benchmark updates household threat perception (TP) with a tract-level ground-up loss (GUL) ratio. The optional household-point TP configuration uses each household's own GUL and exposed asset value. Adaptation decisions then change insurance, vulnerability, or exposure for the next year.

### Reproduce the WRR results

| Study version | Inputs and entry point |
| --- | --- |
| NSI foundation-height study (v1.3.0) | Run [the NSI replay and verification commands](docs/WRR_NSI.md) with three separately supplied inputs. The experiment pairs 50 adaptation draws with 50 relocation counterfactuals and one shared no-adaptation control. |
| Revised household-point study (v1.2.0) | Use the two checksum-verified study CSVs and `config/wrr_household_tp_35_45.yaml`. The 2011–2023 runs use adaptation draws 01, 02 and 50 plus a matched no-adaptation control. The annual homeowner FI decision band inside the SFHA is 35–45%. Initial insurance comes from each household's input row. [Inputs, seeds and commands](docs/FIXED_POINT_SIMULATION.md#replay-the-wrr-household-point-experiment) |
| Submitted tract-depth benchmark (v1.1.0) | The release bundles the inputs for the 50 paired draws. The default quick start below uses this configuration. [Run and check the published benchmark](docs/REPRODUCIBILITY.md) |

## Project Structure

```
FLOODABM/
├── main.py                      # Single-run simulation (2011-2023)
├── requirements.txt
│
├── config/                      # Configuration and input data
│   ├── abm_params.yaml          # All simulation parameters
│   ├── households_for_abm_sfha.csv  # Household inventory with inside_SFHA and initial FI status
│   └── overall_md_mean_by_tract_2011_2023.json  # Flood depths by tract-year
│
├── modules/
│   ├── actions/                 # Household decision models (Bayesian + TP)
│   ├── finance/                 # NFIP premium, payout, OOP calculations
│   └── vulnerability/           # Flood damage functions
│
├── models/
│   ├── baseline/                # Fitted posterior draws for the ensemble
│   └── baseline_fast/           # Posterior-mean caches for single runs
│
├── calibration/                 # Calibration provenance and fitted model query
│   ├── bayesian_engine/          # Phase 2 fitting code retained for provenance
│   ├── phase2_bayesian_regression/ # Query the shipped posterior models
│   └── phase3_tp_decay/          # Optional TP decay refitting with external input
│
├── utils/                       # Visualization helpers and output
│
└── scripts/
    ├── examples/                # Example helper scripts (e.g. future-depth generator)
    └── utilities/               # Ensemble runner, figure rebuilds, and verification
```

## Installation

Use a clean Python 3.14.0 environment to run the model.

```bash
python -m pip install -r requirements-benchmark.txt
```

The separate `requirements.txt` is for optional legacy plotting and data preparation.

## Data Requirements

The public tract-depth benchmark has all required inputs in the `config/` directory:

- `abm_params.yaml` -- simulation parameters (TP decay, action bounds, NFIP rates)
- `households_for_abm_sfha.csv` -- current household inventory (52,141 households across 27 tracts), including the binary `inside_SFHA` attribute and the SFHA-specific initial FI status
- `sfha_area_share_by_tract.csv` -- input tract-area fractions used by the initialization builder
- `sfha_shares.csv` -- one SFHA area share per tract, used for both tenure groups
- `sfha_assignment_manifest.json` -- checksums, seeds, initial FI rates and initialization counts
- `overall_md_mean_by_tract_2011_2023.json` -- mean flood depths per tract-year from the CAT model
- `depth_distribution_by_tract_year.csv` -- grid-cell depth distributions used to sample household depths

The repository includes the fitted models and tract-area initialization. The optional fixed-point scenario uses a household-location CSV that you prepare locally with point-year depths and SFHA flags. See the [tract-depth reproduction guide](docs/REPRODUCIBILITY.md) and the [fixed-point input guide](docs/FIXED_POINT_SIMULATION.md#prepare-the-household-locations).

## Quick Start

After installing the benchmark dependencies, run either scenario. Use `--no-plots` to write the simulation data without generating figures:

```bash
# Baseline scenario: households adapt via flood insurance, elevation, buyout, relocation
python main.py --scenario baseline --no-plots --output-mode full

# No-adaptation baseline (--scenario worst disables all adaptive actions)
python main.py --scenario worst --no-plots --output-mode full
```

With the default model (`baseline`), the adaptation run writes to `outputs/baseline/baseline/` and the no-adaptation run writes to `outputs/baseline/worst/`. Each contains `decisions/`, `finance/`, `vulnerability/`, and `states/`. The directory pattern is `outputs/<model>/<scenario>/`.

> To generate PNGs separately, see the [figure guide](docs/WRR_FIGURE_CHECKS.md).

### Fixed residential locations

The fixed-point configuration runs each household at its assigned residential point with site-year water depths. It carries geographic SFHA into decisions, applies buyouts and moves after event accounting, and defaults to compact, plot-ready output. See the [fixed-point guide](docs/FIXED_POINT_SIMULATION.md) for the input contract, coverage handling and run and plotting commands.

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--scenario` | `baseline` | `baseline` (with adaptation) or `worst` (no-adaptation) |
| `--output-mode` | `full` for grid mode, `minimal` for fixed-point mode | `full` / `summary` / `minimal` |
| `--out-root` | `outputs/` | Output directory |
| `--deterministic` | off | Fixed RNG seed for reproducibility |
| `--no-plots` | off | Skip figure generation |
| `--compare-flood-or` | off | Run both scenarios and compare |

### Monte Carlo and Sensitivity Analysis

```bash
# Local 50-run ensemble used for the paper figures (100 scenario runs)
python scripts/utilities/run_mc100_local.py --out-root ../FLOODABM_mc50 --scenarios baseline worst
```

For sensitivity analyses, see [Figures S4–S5 threshold sensitivity](docs/REPRODUCIBILITY.md#recompute-the-threshold-sensitivity-series-figures-s4-and-s5),
[Figure S6 flood-sequence sensitivity](docs/REPRODUCIBILITY.md#recompute-the-flood-sequence-sensitivity-series-figure-s6),
and [Tables S8–S9 paired sensitivities](docs/REPRODUCIBILITY.md#recompute-the-paired-sensitivity-tables-tables-s8-and-s9).
These instructions use the archived cases. For a new
experiment, use the [scenario options](docs/SCENARIOS.md#4-other-scenario-levers-cli-flags-and-parameters).

## Documentation

Guides for running your own scenarios and extending the model (e.g. climate
projections, future-behavior + CAT studies):

| Guide | For |
|---|---|
| [docs/SCENARIOS.md](docs/SCENARIOS.md) | Running climate / CAT hazard scenarios — swap the flood-depth file (`--scenario` is adaptation on/off, **not** the hazard) |
| [docs/FUTURE_SIMULATION.md](docs/FUTURE_SIMULATION.md) | Running beyond 2023 (future-behavior + CAT) — **read the silent-truncation warning** |
| [docs/DATA_FORMATS.md](docs/DATA_FORMATS.md) | Exact input schemas (flood-depth file, household file) + the GEOID-alignment requirement |
| [docs/PARAMETERS.md](docs/PARAMETERS.md) | Calibrated (keep-frozen) vs tunable parameters; reuse the shipped models vs recalibrate |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | Engineering caveats for reusers/extenders: inert config, two-entrypoint differences, hardcoded action set, silent-failure modes |
| `scripts/examples/make_future_depths.py` | Starter script to build a future flood-depth file |

## Configuration

The public tract-depth configuration in `config/abm_params.yaml` groups the parameters as follows.

- **Threat perception** -- shock amplitude, decay rates (owner vs renter)
- **Action dynamics** -- elevation caps, buyout/relocation toggles, draw bounds
- **Finance** -- NFIP premium rates, deductibles, coverage limits by homeownership status
- **Insurance initialization** -- take-up rates by homeowner/renter group and SFHA status
- **SFHA initialization** -- SFHA area share by tract, with the same share used for homeowners and renters. Initial FI rates are 30% for homeowners inside the SFHA, 3% for homeowners outside, 8% for renters inside, and 2% for renters outside. Homeowners use FI draw bounds U(0, 0.10) inside the SFHA and U(0.35, 0.55) outside; renters use U(0.70, 0.90) regardless of SFHA status.
- **Flood hazard** -- depth thresholds, event masking

The formal ensemble uses `scripts/utilities/run_mc100_local.py` to run both
scenarios with fixed settings. See the [simulation guide](docs/REPRODUCIBILITY.md).

## Tract-depth benchmark simulation flow

1. Load the model configuration and initial household inventory.
2. For each year from 2011 through 2023, sample flood depths for each
   household from its tract's depth distribution. Calculate ground-up loss
   and financial outcomes under the insurance status in effect that year.
3. In the adaptation scenario, use the tract-level GUL ratio to update TP,
   then use the behavioral model to evaluate the actions available to each
   household group. The no-adaptation scenario skips household decisions.
4. Carry the resulting insurance, first-floor height, or exposure changes
   into the next year's simulation. Save annual losses and decisions for
   the figure and table rebuilds.

## Outputs

By default, results are saved under `outputs/<model>/<scenario>/`:

| Directory | Contents |
|-----------|----------|
| `finance/` | Tract- and household-level financial summaries |
| `decisions/` | Household actions and adaptation shares by tract |
| `states/` | Year-end household state snapshots |
| `vulnerability/` | Flood damage ratio metrics |
| `visualization/` | Figures (when plotting is enabled) |

## Generate figures

The [NSI study guide](docs/WRR_NSI.md) explains how to regenerate the annual
finance, action and matched relocation data used in the current analysis.

For the earlier household-point Figure 5, run
`python -m scripts.utilities.render_wrr_household_figure5 --output Figure_05.png`.
The command uses the bundled annual aggregates. The [household-point figure
guide](docs/FIXED_POINT_SIMULATION.md#redraw-the-revised-figure-5) gives the
command for newly simulated data and the manuscript PNG hash.

### Submitted tract-depth benchmark

From a fresh clone, generate Figures 5–8 and 11 directly as PNGs from the
bundled results. The exact-render environment uses Python 3.14.0 and local
Times New Roman:

```sh
python -m pip install -r requirements-benchmark.txt -r requirements-vector-figures.txt
python scripts/utilities/render_wrr_figures.py --figure-dir ../wrr-png --figures 5 6 7 8 11
python scripts/utilities/verify_wrr_figures.py --figure-dir ../wrr-png --figures 5 6 7 8 11
```

Figure 9 and Supporting Figures S4–S6 also redraw from bundled results in
their separate pinned environment. The [figure guide](docs/WRR_FIGURE_CHECKS.md)
lists the PNG-only commands and distinguishes these plots from archive checks.
The standard workflow does not regenerate maps or manuscript illustrations
and requires no GIS software. The simulation still uses the bundled tract
flood depths and special flood hazard area (SFHA) shares.
Use the [benchmark instructions](docs/REPRODUCIBILITY.md) to rerun the underlying simulations.

> Note: the formal Monte Carlo driver requires `--out-root` to point outside the repository. Across the 50 runs, it varies the action-decision seed and Bayesian posterior draw while keeping the SFHA assignment, initial FI status, household attributes, flood sequence, and flood-depth sampling seed fixed. The posterior `.npz` files are stored in `models/baseline/`; single runs use the posterior-mean cache in `models/baseline_fast/`.

## Runtime

A single baseline run covers 2011–2023. The formal ensemble uses 50 draws per scenario (100 simulations when both baseline and worst are run); runtime depends on hardware and output mode.

## Citing

If you use FLOODABM, cite the paper and the software version you ran:

> Chiou, W., Yang, Y. C. E., Tanaka, T., Jamrussri, S., & Feng, S. (2026). Household flood adaptation and financial outcomes: A coupled human-flood modeling analysis of homeowners and renters. *Water Resources Research* (under review).

> Chiou, W., Yang, Y. C. E., Tanaka, T., Jamrussri, S., & Feng, S. (2026). *FLOODABM: A coupled agent-based and catastrophe flood modeling framework for household flood adaptation* (v1.3.0) [Software]. [GitHub release](https://github.com/WenyuChiou/FLOODABM/releases/tag/v1.3.0)

For historical runs, cite the corresponding [v1.2.0 household-point study](https://doi.org/10.5281/zenodo.24847897), [v1.1.0 tract-depth benchmark](https://doi.org/10.5281/zenodo.24451590) or [v1.0.0 original submission](https://doi.org/10.5281/zenodo.20587986).

## License

MIT License
