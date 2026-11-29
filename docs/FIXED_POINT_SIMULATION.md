# Fixed-point household simulation

The fixed-point run joins each active household's location to the source-year flood depth. The released WRR benchmark still uses the shipped grid-depth configuration and can be reproduced with [the existing commands](REPRODUCIBILITY.md).

## Run a fixed-point scenario

Copy `config/abm_params.yaml` to a separate YAML file. Keep the calibrated settings you intend to use and replace its `files` and `hazard` blocks:

```yaml
files:
  households: agent_initial_state_fixed_locations_with_fi_52141.csv
  # Optional, explicitly supplied units eligible to receive renters:
  # rental_slots: available_rental_slots.csv
hazard:
  depths_mode: fixed_point
  coverage_mode: complete_cohort
```

Relative fixed-point household and rental slot paths are resolved against the YAML's directory. Both backfill settings must be false. Use one positive, fixed increment for one-time EH. The configuration shipped for the legacy benchmark sets this increment to 5 ft. Keep the SFHA-aware decision configuration to use the geographic flag in insurance choices.

```bash
python main.py --config path/to/fixed_point.yaml --scenario baseline --decision-seed 90001 --output-mode minimal --out-root ../point-run --no-plots
python main.py --config path/to/fixed_point.yaml --scenario worst --decision-seed 90001 --output-mode minimal --out-root ../point-run --no-plots
```

Use a fresh output directory for each scenario. Run `baseline` and `worst` with the same inputs and seed when comparing them. Fixed-point `--wrr-flood-order` replays the source-year permutation over the full 2011–2023 span. Archived S4 runs require the released benchmark configuration.

## Inputs and coverage

The household file contains stable `i`, `tract_geoid`, `group`, household asset values and behavioral initialization, `has_FI`, `eh_done`, `elev_ft_total`, longitude/latitude, `inside_SFHA`, assigned or proxy point identity, and the matching `depth_m_YYYY` and `depth_status_YYYY` columns. `valid` includes a measured zero. Blanks have an explicit nonvalid status. Each point-year can be shared by several households and must have the same depth, status and geographic attributes at that point. Support depths are meters.

`strict` requires valid depth data throughout the requested run for every household. `complete_cohort` selects one fixed set of households with data for every required source year and writes `exposure_coverage.csv` with included and excluded counts. It never substitutes zero for missing depth. A shortened run can have a different cohort. Report the actual scope recorded in the run manifest.

An optional rental slot CSV has columns `unit_id,exposure_point_id`. These entries must refer to known, covered rental points with a mapped building, and distinct units not already occupied in the full input household file. Without that set, the run starts without an assumed vacancy inventory. The initial point file includes occupied real rental units and flagged proxy locations. A proxy location supplies exposure and does not itself supply a vacant apartment.

## Within an annual step

1. Freeze current household location, elevation and insurance. Look up that point's depth for the source year and calculate gross damage. Structure loss belongs to owners and renters bear only contents loss. Prior elevation is subtracted in feet from the depth above the existing finished floor.
2. Settle insured payouts and premiums in the current event. Preserve the benchmark's insured-household OOP definition and report `uncompensated_loss_kUSD` for all households. This is gross damage less payout, with premiums recorded separately. Use the same point-based losses for the tract-scale TP signal.
3. Apply actions for the next event. Homeowner buyout removes that household with no backfill. Elevation keeps its active point. A successful rental move allocates a covered available unit and switches point, tract and SFHA. A failed move retains the prior location. Detailed decisions distinguish the proposed action and the realized action. The tract summary counts realized moves and reports relocation attempts separately. Use current-event depths for ranking, with no use of future raster depths for the ranking itself.
4. The annual FI decision becomes the policy indicator for the next event. In the existing decision tree, RL and FI are exclusive. Any insured move-year event is settled with the origin policy before the action. The no-action scenario retains the initial policies. Buyout compensation is outside the insurance ledger.

Detailed finance records include simulation year, raster-source year, point depth, SFHA and event location. Full output provides household-level diagnostics. The `exposure_manifest.json` records cohort mode, year mapping, input hashes, model and RNG settings. Keep it together with the annual finance and decision outputs.


## Compact output and plots

Use `--output-mode minimal` for repeated fixed-point runs and payout diagnostics.
It writes one cross-year table each for tract finance, damages and actions, plus
the action panel, TP, flood triggers, coverage and run manifests. The
`finance/finance_tract_all_years.csv` file includes payout, policy and claim counts
by tract and year.

The default `summary` mode additionally writes separate annual tract finance,
decision and damage files. Use `full` for household audit trails, premium
histograms and loss attribution by policy thresholds.

Output aggregation runs even with `--no-plots`. Regenerate supported figures
without rerunning the simulation:

```bash
python -m scripts.utilities.plot_fixed_point_run ../point-run/baseline/baseline
```

The compact run supports tract and tenure finance plots including payout,
premium and insured-household OOP, and the action and TP figures. Its action
panel records realized changes. The annual tract decision file also reports
attempted rental moves. The legacy reproduction utilities continue to read
their original benchmark outputs.
