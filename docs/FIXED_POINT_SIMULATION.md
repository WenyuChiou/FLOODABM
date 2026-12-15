# Fixed-point household simulation

For the 50-draw study with building-specific NSI foundation heights and
matched relocation controls, use [the NSI entry point](WRR_NSI.md).
The two-input replay below retains the original uniform floor assumption.

The fixed-point run joins each active household's location to the source-year flood depth. The released WRR benchmark still uses the shipped grid-depth configuration and can be reproduced with [the existing commands](REPRODUCIBILITY.md).

## Run a fixed-point scenario

Copy `config/abm_params.yaml` to a separate YAML file. Keep the calibrated settings you intend to use and replace its `files` and `hazard` blocks:

```yaml
files:
  households: agent_initial_state_fixed_locations_with_fi_52141.csv
  # Optional, explicitly supplied units eligible to receive renters:
  # rental_slots: available_rental_slots.csv
  # Optional, mapped rental buildings absent from the initial household file:
  # rental_destination_points: rental_destination_points.csv
hazard:
  depths_mode: fixed_point
  coverage_mode: complete_cohort
output:
  enable_plots: false
```

Relative fixed-point input paths are resolved against the YAML's directory. Both backfill settings must be false. Use one positive, fixed increment for one-time EH. The configuration shipped for the legacy benchmark sets this increment to 5 ft. Keep the SFHA-aware decision configuration to use the geographic flag in insurance choices.

```bash
python main.py --config path/to/fixed_point.yaml --scenario baseline --decision-seed 90001 --out-root ../point-run --no-plots
python main.py --config path/to/fixed_point.yaml --scenario worst --decision-seed 90001 --out-root ../point-run --no-plots
```

Use a fresh output directory for each scenario. Run `baseline` and `worst` with the same inputs and seed when comparing them. Fixed-point `--wrr-flood-order` replays the source-year permutation over the full 2011–2023 span. Archived S4 runs require the released benchmark configuration.

## Inputs and coverage

### Prepare the household locations

1. Prepare the geospatial joins locally. Assign each household a residential building or an explicitly designated proxy point. Store the resulting WGS84 longitude and latitude, 11-digit tract GEOID, and a 0/1 `inside_SFHA` flag. Derive the flag from the FEMA flood-zone layer and sample the flood-depth raster at the same point for each source year. The model consumes these prepared values from the CSV.
2. Use one row per household with a stable `i`, `group` of `owner` or `renter`, and the household's model attributes. For `position_status=assigned_building`, set `exposure_point_id` equal to `site_id`, set `location_source`, and give each occupied unit a unique `unit_id` in the form `<site_id>/<unit>`. For `position_status=proxy_exposure`, set `exposure_point_id` equal to `donor_site_id` and leave `site_id` and `unit_id` blank. A proxy supplies flood exposure only.
3. Include `depth_coverage` and one `depth_m_YYYY` and `depth_status_YYYY` pair for each source year. Use meters. A measured zero is `valid`. Leave the depth blank for `outside_extent`, `raster_nodata`, or `invalid_raster_value`. Households sharing a point must agree on tract, tenure, coordinates, SFHA, and all point-year depths and statuses.
4. Keep the model attributes and initialization in the household CSV, including `rcv_kUSD`, `contents_kUSD`, `has_FI`, `eh_done` and `elev_ft_total`. Point `files.households` in the YAML at this CSV and set `hazard.depths_mode: fixed_point`. The runner looks up the active household's `exposure_point_id` and uses its depth for the event's source year.

The source archive includes the configuration and CSV input contract for this mode. The original NSI building inventory, FEMA layers, study flood-depth rasters, and prepared study point files are kept in the local research archive.

`strict` requires valid depth data throughout the requested run for every household. `complete_cohort` selects one fixed set of households with data for every required source year and writes `exposure_coverage.csv` with included and excluded counts. It never substitutes zero for missing depth. A shortened run can have a different cohort. Report the actual scope recorded in the run manifest.

An optional rental slot CSV has columns `unit_id,exposure_point_id`. These entries must refer to known, covered rental points with a mapped building, and distinct units not already occupied in the full input household file. Without that set, the run starts without an assumed vacancy inventory. The initial point file includes occupied real rental units and flagged proxy locations. A proxy location supplies exposure and does not itself supply a vacant apartment.

Use the optional rental destination points CSV to register mapped rental buildings in study tracts that are absent from the initial point file. Supply `exposure_point_id,site_id,tract_geoid,longitude,latitude,inside_SFHA,location_source` and one `depth_m_YYYY` column for every requested source year. Assign each building the same value for its point and site IDs, use WGS84 coordinates, and supply a 0/1 SFHA flag. Extract the depths in meters from the same rasters used for the initial exposure points. Every requested depth must be finite and nonnegative. For additional units at an existing mapped rental point, use that point's ID in the slots CSV. A newly registered building becomes a candidate once the slots CSV lists a unit there. The destination file adds no households or units on its own.

## Replay the WRR household-point experiment

The household-point experiment uses event depth and SFHA status at each
residential point. The household TP ratio is gross loss before insurance
divided by building plus contents replacement value for owners and contents
replacement value for renters. The annual SFHA owner FI threshold is 35–45%.
Initial policies come from the household input. The 2011–2023 complete-depth
cohort contains 33,129 households in 27 tracts and starts with 1,422 policies.

| Source version | Reproduction route |
| --- | --- |
| Submitted WRR tract-depth benchmark | Check out `v1.1.0` and use [the original paired-draw commands](REPRODUCIBILITY.md). This route retains the submitted inputs, results, and historical Figure 5 series. |
| Native household-point TP before optimization | Check out `d1ee16e13e1cb44049369f7332df3ef634b7120c` and use the household-point YAML, inputs, and draw settings below. Copy the YAML into the input directory before checking out the baseline. |
| Household-point TP with the finance and output refactor | Check out the exact refactor commit recorded in the run's `exposure_manifest.json`. Use the same household-point YAML, inputs, and draw settings. |

Both inputs are supplied separately from the source checkout. The household
CSV is the inventory named in the run manifests of
`20261201_native_household_tp_baseline`. The rental CSV is stored under
`20261204_native_household_tp_refactor/inputs`. The generic
`config/households_for_abm_sfha.csv` belongs to the tract-depth benchmark.

| Required input | SHA-256 |
| --- | --- |
| `agent_initial_state_fixed_locations_with_fi_52141.csv` | `3d23dcd3bbe11c28ddffaa2af01e0a4c3d26f08e40f2f491041f68a6cb920bd1` |
| `assumed_shared_rental_slots.csv` | `83e0229e8e98b941a610d736c0c6f5a288c6b75c508ba6f108c4c7b0d0263b3e` |

The rental file encodes 256 additional slots at each of the 1,483 covered
starting rental points. The engine uses the fitted files in `models/baseline`.
Use a clean CPython 3.14.0 environment and set `INPUTS` to a local copy of the
research inputs and `RUNS` to a fresh results directory. The commands below
use Bash. On PowerShell set `$env:FLOODABM_POSTERIOR_IDX` to the listed value
before each corresponding run.

```bash
python -m pip install -r requirements-benchmark.txt
cp config/wrr_household_tp_35_45.yaml "$INPUTS/"
sha256sum "$INPUTS/agent_initial_state_fixed_locations_with_fi_52141.csv" "$INPUTS/assumed_shared_rental_slots.csv"
config="$INPUTS/wrr_household_tp_35_45.yaml"
FLOODABM_POSTERIOR_IDX=0 python -X utf8 main.py --config "$config" --scenario baseline --decision-seed 90001 --output-mode minimal --no-plots --out-root "$RUNS/draw_01"
FLOODABM_POSTERIOR_IDX=96 python -X utf8 main.py --config "$config" --scenario baseline --decision-seed 90038 --output-mode minimal --no-plots --out-root "$RUNS/draw_02"
FLOODABM_POSTERIOR_IDX=4704 python -X utf8 main.py --config "$config" --scenario baseline --decision-seed 91814 --output-mode minimal --no-plots --out-root "$RUNS/draw_50"
FLOODABM_POSTERIOR_IDX=0 python -X utf8 main.py --config "$config" --scenario worst --decision-seed 90001 --output-mode minimal --no-plots --out-root "$RUNS/no_adaptation"
python -m scripts.utilities.plot_fixed_point_run "$RUNS/draw_01/baseline/baseline" --profile all
```

Check each run's manifest for the source revision, both input hashes, 33,129
initial households, the 2011–2023 source-year mapping, depth seed 90334, and
the listed draw settings. Compare these files against the matching run in
the research outcome bundle:

- `finance/finance_tract_all_years.csv`
- `vulnerability/flood_damage/flood_damage_tract_ALL_years.csv`
- `decisions/action_share_owner_renter_tract_all_years.csv`
- `decisions/action_panel_counts.csv`
- `tp_traj.csv` and `flood_years_by_tract.csv`

In `20261204_native_household_tp_refactor`, find the complete engine outputs
under `before/audit/<case>/baseline/<scenario>` for the pre-optimization
reference and `final/audit/<case>/baseline/<scenario>` for the optimized
reference. The original study comparisons are archived in
`20261201_native_household_tp_baseline`. Match tract and year keys and compare
counts exactly. For floating-point
values use relative tolerance `1e-12` and absolute tolerance `1e-9` in the
table's units. The matched tenure/SFHA tables and archived OpenFEMA series
support the NFIP and Figure 5 checks. The fixed-point
plot command renders from the model's aggregate outputs. Use `full` to trace
household payouts, event policies, or move destinations. Use `summary` for
readers that require an annual tract-finance file.

## Code map

| Function | Role in the annual run |
| --- | --- |
| [run_single_scenario](../main.py) | Loads the scenario and sequences flood, finance, TP, actions, and outputs. |
| [load_fixed_exposure](../modules/fixed_exposure.py) | Validates the inventory and point-year depths and selects the fixed cohort and eligible rental stock. |
| [compute_fixed_point_losses](../modules/actions/vuln_for_tp.py) | Applies depth–damage curves at the event point using current assets and elevation. Returns household loss in kUSD and a tract loss ratio. |
| [run_finance_for_year](../modules/finance/runner.py) and [apply_financials](../modules/finance/core.py) | Settle event finance with the policy in force. Gross loss less payout gives `uncompensated_loss_kUSD` for all households. OOP retains the insured-household convention. |
| [aggregate_by_tract](../modules/finance/aggregation.py) | Summarizes gross loss, payouts, premiums, OOP, policies, and claims using the shared schema. |
| [household_event_loss_ratios and update_household_tp](../modules/actions/tp.py) | Build event loss ratios, align them by household ID, and apply shocks, decay, and flood clocks. |
| [run_household_decisions_for_year](../modules/actions/pipeline.py) and [apply_fixed_point_actions](../modules/actions/fixed_point.py) | Apply decisions to the next state and allocate rental units against live vacancy. |
| [handle_no_action_year](../utils/main_helpers.py) and [save_tract_year_tables](../utils/finalize.py) | Carry policies through the control scenario and write summaries for plots and analysis. |

### Redraw the revised Figure 5

The primary 12-tract figure in the second-round response shows annual payouts,
paid claims and policies in force. The plotted series are available as a small
aggregate table. With the benchmark requirements installed, run
`python -m scripts.utilities.render_wrr_household_figure5 --output Figure_05.png`.
To redraw directly from a fresh four-case reviewer replay, add
`--annual path/to/manuscript_figure5/nfip_annual.csv`. Use a new PNG path.
To generate this table, unpack the study's separately supplied
`FLOODABM_second_round_reviewer_20261208.zip`, install its
`requirements-reviewer.txt`, and run the following from the kit directory.

```sh
python replay_reviewer.py --source /path/to/FLOODABM --households /study/agent_initial_state_fixed_locations_with_fi_52141.csv --rentals /study/assumed_shared_rental_slots.csv --output /study/new-replay --jobs 1
```

The runner pools the three adaptation draws, joins the observed tract-year
series, and writes `new-replay/manuscript_figure5/nfip_annual.csv`.
The earlier reviewer kit prints scores on its primary diagnostic. The current
response places the statistics in the accompanying analysis.

On Windows with the pinned dependencies and Times New Roman, the current Word
image is 3600 × 1590 pixels with PNG SHA-256
`c06f06af4d8e01b894360edd6e0aa64b47f30aff6d90cf85a34465ddad3031ac`.

## Within an annual step

1. Freeze current household location, elevation and insurance. Look up that point's depth for the source year and calculate gross damage. Structure loss belongs to owners and renters bear only contents loss. Prior elevation is subtracted in feet from the depth above the existing finished floor.
2. Settle insured payouts and premiums in the current event. Preserve the benchmark's insured-household OOP definition and report `uncompensated_loss_kUSD` for all households. This is gross damage less payout, with premiums recorded separately. The tract-scale TP option uses the corresponding tract gross-loss ratio. The household option divides each household's event gross loss by its exposed assets.
3. Apply actions for the next event. Homeowner buyout removes that household with no backfill. Elevation keeps its active point. A successful rental move allocates a covered available unit and switches point, tract and SFHA. A failed move retains the prior location. Detailed decisions distinguish the proposed action and the realized action. The tract summary counts realized moves and reports relocation attempts separately. Use current-event depths for ranking, with no use of future raster depths for the ranking itself.
4. The annual FI decision becomes the policy indicator for the next event. In the existing decision tree, RL and FI are exclusive. Any insured move-year event is settled with the origin policy before the action. The no-action scenario retains the initial policies. Buyout compensation is outside the insurance ledger.

Detailed finance records include simulation year, raster-source year, point depth, SFHA and event location. Full output provides household-level diagnostics. The `exposure_manifest.json` records cohort mode, year mapping, input hashes, model and RNG settings. Keep it together with the annual finance and decision outputs.


## Output, plots and archives

Fixed-point runs default to `minimal`. Each run writes one tract-year table for
finance, damage and actions, plus annual action counts, TP, flood triggers,
coverage and two run metadata files. The finance table includes payout, policy
and claim counts by tract and year. Action tables record realized actions and
relocation attempts. `summary` also writes annual tract finance, action shares
and loss totals by tenure. Use `full` for household audits and annual
structure-and-contents damage breakdowns. Grid-depth defaults retain the
legacy reproduction layout.

Keep plots off for sweeps using output.enable_plots in the YAML or --no-plots.
--plots explicitly enables plotting. With minimal output it renders cumulative
payout and annual total gross flood damage. The replot command can regenerate
these figures from an existing run or an extracted archive. The optional all
profile also exports its derived analysis CSVs into analysis/ under the figure
directory. Reusing the same destination replaces the same named files.

```bash
python -m scripts.utilities.plot_fixed_point_run ../point-run/baseline/baseline
python -m scripts.utilities.plot_fixed_point_run ../point-run/baseline/baseline --profile all --out-dir ../figures/review
```

Archive a completed scenario using the same aggregate table names. The ZIP
records dates through the year mapping, seeds, code revision when available,
file roles and SHA-256 hashes. The optional --plots-from flag adds the two
diagnostic PNGs and their source record. ZIP verification checks that the
figures were rendered from the archived finance table and manifest. The
extracted folder supports replotting and aggregate analysis. A simulation replay
requires the original inputs referenced by the run metadata. Store archives
with the research data because that metadata can name local input paths.

```bash
python -m scripts.utilities.archive_fixed_point_run create ../point-run/baseline/baseline ../archives/baseline.zip
python -m scripts.utilities.archive_fixed_point_run verify ../archives/baseline.zip
```

Existing archive destinations and incomplete runs are rejected. Archives retain
the original run files in place. With --plots-from, point to a figure directory
produced by the diagnostic profile.
