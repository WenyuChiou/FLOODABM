# WRR household study with NSI foundation heights

This working specification reproduces the December 2026 NSI experiment.
Use the [two-input household replay](FIXED_POINT_SIMULATION.md#replay-the-wrr-household-point-experiment)
for the earlier uniform-floor study and [the public benchmark](REPRODUCIBILITY.md)
for the submitted tract-depth model. The default simulation is unchanged.

## Inputs

Use a clean checkout, CPython 3.14.0 and `requirements-benchmark.txt`.
Keep inputs and outputs outside the checkout. The public repository contains
the model and test fixtures. Exact study replay requires all three external
inputs from the research archive.

1. Use the [household inventory and rental slots with the published SHA-256 values](FIXED_POINT_SIMULATION.md#replay-the-wrr-household-point-experiment).
   The inventory supplies the initial attributes, assets, insurance, point
   assignments, mapped SFHA and annual depth samples. See the
   [location contract](FIXED_POINT_SIMULATION.md#prepare-the-household-locations).
2. Supply `lookup.csv`, SHA-256
   `d9f3e42979f397898960fa2aba8b76d4b3297926c3a0819e7620d77890a80b2a`.
   A local ZIP with that exact root member also works. The runner reads only
   that member. It does not read any simulation results from the ZIP.
   The table has one row per exposure point (25,376 rows). The columns are
   `exposure_point_id`, `always` and `ft`. Direct NSI points use the key
   `NSI26:<fd_id>` and the inventory's `found_ht` in feet above ground.
   The diagnostic `always` is true if the point's sampled depth exceeds
   0.3048 m in every year from 2011 through 2023. Missing heights are
   permitted only where no directly assigned NSI building needs them.

The source inventory, FEMA layers, rasters, household positions, rental slots,
lookup and buyer locations remain local. The public CI tests use synthetic
data for this profile. They cannot establish agreement with the study runs.

## Replay and check

Run from the checkout root in PowerShell. Set the paths to your prepared
inputs and a new output location. Each case runs in a separate process.
The runner refuses an existing case directory. A partial case has no
`complete.json` and cannot pass verification.

```powershell
python -m pip install -r requirements-benchmark.txt
if ($LASTEXITCODE -ne 0) { throw "Installation failed" }
$inputs = "D:\research\wrr-inputs"
$runs = "D:\research\wrr-nsi-sample"
$common = @("--households", (Join-Path $inputs "agent_initial_state_fixed_locations_with_fi_52141.csv"),
            "--rental-slots", (Join-Path $inputs "assumed_shared_rental_slots.csv"),
            "--lookup", (Join-Path $inputs "lookup.csv"), "--out-root", $runs)
python -m scripts.utilities.run_wrr_nsi @common --arm none --draw 0
if ($LASTEXITCODE -ne 0) { throw "Control failed" }
foreach ($draw in 1,2,50) {
    foreach ($arm in "base","stay") {
        python -m scripts.utilities.run_wrr_nsi @common --arm $arm --draw $draw
        if ($LASTEXITCODE -ne 0) { throw "Failed $arm draw $draw" }
    }
}
python -m scripts.utilities.verify_wrr_nsi --out-root $runs --sample --tables (Join-Path $runs "tables")
if ($LASTEXITCODE -ne 0) { throw "Verification failed" }
```

For the full ensemble, start with a fresh output directory, replace
`1,2,50` with `1..50` and omit `--sample`. The sample is a regression
check. Use all 50 draws for study statistics. To reconstruct spatial buyer
counts, add `--include-buyers` to every **base** run and to the verification
command. These optional tables contain point identifiers.

The verifier compares file bytes, seeds, posterior indices and 2021 pairing
fingerprints against independent records from the archived NSI MC50 runs
on engine `44fedaa70a56b952b20976e7804645f5e0c73900`. The CSV writer uses
CRLF for the archived output format. A full run without buyer exports checks
301 CSVs. Enabling buyers checks 351. A mismatch stops table generation.
The engine's `native/` folder and local `case.yaml` support diagnostics and
are outside that CSV comparison.

## What changes in the model

- The 2011–2023 complete cohort starts with 33,129 households in 27 tracts.
  At each event, directly assigned NSI buildings use their foundation
  height as a first-floor proxy. Other assignments, including proxies with
  NSI donors, use 1 ft. Initial counts are 27,930 and 5,199 respectively.
  The model resolves the current point each year and adds modeled elevation
  exactly once. Water above the effective floor is a diagnostic. The loss
  curves can still yield damage at positive depths below that floor.
- Household TP uses event GUL before insurance divided by exposed replacement
  value (building plus contents for owners, contents for renters). Initial
  insurance comes from the inventory. The 35–45% annual FI threshold for
  SFHA owners is a decision parameter. Annual FI choices take effect the
  following year. Policies in force at the event reflect earlier choices.
- The reporting ledger scales structural damage by the US Census national
  single-family construction price index relative to 2022 before applying
  existing deductibles and limits. The 13 factors in `modules/nsi_study.py`
  preserve the US rows of `RCV_Annual_Price_Index_Factors.csv`
  (SHA-256 `322ba722db5e6922c04deba834acdf336afc8c66fcc0d9a41499810ab9263603`).
  Contents retain their original values. The 80% payment assumption scales
  eligible dollars and expected paid counts. Both adjustments are confined
  to reporting. They leave TP, premiums and the decision model unchanged.
- Draw `d` uses decision seed `90001 + 37 * (d - 1)` and posterior index
  `96 * (d - 1)`. The control labeled 00 uses seed 90001 and index 0.
  The stay arm blocks 2021 relocation, suppresses a repeat relocation
  choice only for that cohort in 2022, and resumes normal decisions in
  2023. The same renters therefore face the 2023 event at their original
  points. The comparison describes that modeled cohort.

## Reading the results

Each case is under `<root>/<arm>/<draw>/`. The top-level
`finance_DD.csv` contains USD by year, tract and tenure. It records eligible
positive payments as `construction_claims`, expected payout as `payout`
and insured residual loss as `oop`. Baseline columns and `native/` retain
the engine values with NSI heights before the reporting adjustments.
The optional `--tables` directory contains the following verified derivatives.

| File | Interpretation |
| --- | --- |
| `annual.csv` | Tenure-year totals for 2012–2023. Actual loss equals GUL less expected payout for all households. Expected paid count is 0.8 times eligible positive payments and can be fractional. The common control is repeated for pairing. Summarize financial outcomes with the mean and interquartile range across draws. |
| `actions.csv` | Annual decision rates in percent. FI uses all active households in the tenure and SFHA stratum. Other actions use the non-FI denominator. Relocation uses the initial SFHA group. The other actions use the current group. Summarize FI rates by median and interquartile range. |
| `paired.csv` | Matched 2021 relocation choices followed through 2023. Compare within each draw for the full cohort or separately above and at/below the 2021 effective floor. `stay_minus_move_pp` is in percentage points. |

These tables supply the numerical series for the current financial, action
and relocation analyses. The bundled historical Figure 5 renderer uses
its own earlier aggregates. The NSI study does not include the separate
sensitivity experiment that imposed a strict floor cutoff and changed limits.
