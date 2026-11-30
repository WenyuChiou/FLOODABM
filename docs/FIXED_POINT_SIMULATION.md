# Fixed-point household simulation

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

The household file contains stable `i`, `tract_geoid`, `group`, household asset values and behavioral initialization, `has_FI`, `eh_done`, `elev_ft_total`, longitude/latitude, `inside_SFHA`, assigned or proxy point identity, and the matching `depth_m_YYYY` and `depth_status_YYYY` columns. `valid` includes a measured zero. Blanks have an explicit nonvalid status. Each point-year can be shared by several households and must have the same depth, status and geographic attributes at that point. Support depths are meters.

`strict` requires valid depth data throughout the requested run for every household. `complete_cohort` selects one fixed set of households with data for every required source year and writes `exposure_coverage.csv` with included and excluded counts. It never substitutes zero for missing depth. A shortened run can have a different cohort. Report the actual scope recorded in the run manifest.

An optional rental slot CSV has columns `unit_id,exposure_point_id`. These entries must refer to known, covered rental points with a mapped building, and distinct units not already occupied in the full input household file. Without that set, the run starts without an assumed vacancy inventory. The initial point file includes occupied real rental units and flagged proxy locations. A proxy location supplies exposure and does not itself supply a vacant apartment.

Use the optional rental destination points CSV to register mapped rental buildings in study tracts that are absent from the initial point file. Supply `exposure_point_id,site_id,tract_geoid,longitude,latitude,inside_SFHA,location_source` and one `depth_m_YYYY` column for every requested source year. Assign each building the same value for its point and site IDs, use WGS84 coordinates, and supply a 0/1 SFHA flag. Extract the depths in meters from the same rasters used for the initial exposure points. Every requested depth must be finite and nonnegative. For additional units at an existing mapped rental point, use that point's ID in the slots CSV. A newly registered building becomes a candidate once the slots CSV lists a unit there. The destination file adds no households or units on its own.

## Within an annual step

1. Freeze current household location, elevation and insurance. Look up that point's depth for the source year and calculate gross damage. Structure loss belongs to owners and renters bear only contents loss. Prior elevation is subtracted in feet from the depth above the existing finished floor.
2. Settle insured payouts and premiums in the current event. Preserve the benchmark's insured-household OOP definition and report `uncompensated_loss_kUSD` for all households. This is gross damage less payout, with premiums recorded separately. Use the same point-based losses for the tract-scale TP signal.
3. Apply actions for the next event. Homeowner buyout removes that household with no backfill. Elevation keeps its active point. A successful rental move allocates a covered available unit and switches point, tract and SFHA. A failed move retains the prior location. Detailed decisions distinguish the proposed action and the realized action. The tract summary counts realized moves and reports relocation attempts separately. Use current-event depths for ranking, with no use of future raster depths for the ranking itself.
4. The annual FI decision becomes the policy indicator for the next event. In the existing decision tree, RL and FI are exclusive. Any insured move-year event is settled with the origin policy before the action. The no-action scenario retains the initial policies. Buyout compensation is outside the insurance ledger.

Detailed finance records include simulation year, raster-source year, point depth, SFHA and event location. Full output provides household-level diagnostics. The `exposure_manifest.json` records cohort mode, year mapping, input hashes, model and RNG settings. Keep it together with the annual finance and decision outputs.


## Output, plots and archives

Fixed-point runs default to `minimal`. Each run writes one tract-year table for
finance, damage and actions, plus annual action counts, TP, flood triggers,
coverage and two run metadata files. The finance table includes payout, policy
and claim counts by tract and year. Action tables record realized actions and
relocation attempts. `summary` also writes individual annual tables. Use
`full` for household audits and detailed reports. Grid-depth defaults retain the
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
