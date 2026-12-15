# WRR household study with NSI foundation heights

The target is the December 2026 NSI MC50 experiment. Figure numbers below are the archived
study labels. Final manuscript numbering may change.

## Reviewer replay

Use Windows with CPython 3.14.0. Unpack the separately supplied private input archive to
`D:\research\inputs`, with the files below directly inside it. Use new output folders.
The full illustrated replay requires the Windows Times New Roman fonts, including
`times.ttf` and `timesbd.ttf`. Keep point identifiers, native outputs and maps local.

```powershell
python -m pip install -r requirements-figures.txt
if ($LASTEXITCODE -ne 0) { throw "Installation failed" }
python -m scripts.utilities.reproduce_wrr_nsi --inputs D:\research\inputs --output D:\research\sample
if ($LASTEXITCODE -ne 0) { throw "Sample failed" }
python -m scripts.utilities.reproduce_wrr_nsi --inputs D:\research\inputs --output D:\research\full --full --figures --check-pixels
if ($LASTEXITCODE -ne 0) { throw "Full replay failed" }
```

The runner launches each case through `main.py`, verifies the files under `runs/` and then
writes `tables/`. Use `--full` alone for the 301-file numerical comparison without point exports.
The illustrated replay checks all 351 files. The RGB check compares each reconstructed study
PNG with the independent reference. For a font or renderer mismatch, compare the numerical
series separately and record the difference. The payout chart is a separate visualization
of the three 12-year series. Its PowerPoint layout is outside the pixel check.

## External inputs

The first three files are required for simulation. SHA-256 covers the original bytes.

| File | SHA-256 |
| --- | --- |
| `01_location_and_occupancy/agent_initial_state_fixed_locations_with_fi_52141.csv` | `3d23dcd3bbe11c28ddffaa2af01e0a4c3d26f08e40f2f491041f68a6cb920bd1` |
| `assumed_shared_rental_slots.csv` | `83e0229e8e98b941a610d736c0c6f5a288c6b75c508ba6f108c4c7b0d0263b3e` |
| `lookup.csv` | `d9f3e42979f397898960fa2aba8b76d4b3297926c3a0819e7620d77890a80b2a` |

Prepare residential locations outside the engine. Use a stable household ID `i`, tenure,
initial replacement values in thousands of USD, `has_FI`, and the five initial scores
`TP_init`, `CP_init`, `SP_init`, `SC_init` and `PA_init`. For an assigned building,
`exposure_point_id` equals `site_id` and each occupied unit has a unique `<site_id>/<unit>`.
A proxy uses its donor point and has no occupied unit. The rental table identifies available
units at mapped points. Neither simulated moves nor buyouts create new households.

Use the same WGS84 point to determine the 11-digit tract GEOID, FEMA `inside_SFHA` flag and
each annual `depth_m_YYYY` in meters. Record coverage and `depth_status_YYYY`. Zero is a valid
measurement. A missing sample does not represent zero. Only households with 13 valid years
enter the study. A realized relocation changes next year's depth, SFHA and foundation lookup.
The prepared assignment and original initial values are required for exact replay.
The engine does not regenerate the geospatial joins or resample initial attributes.

A ZIP with a root member named `lookup.csv` can replace the CSV in the single-case command.
The table has one row per exposure point (25,376 rows). The columns are
   `exposure_point_id`, `always` and `ft`. Direct NSI points use the key
   `NSI26:<fd_id>` and the inventory's `found_ht` in feet above ground.
   The diagnostic `always` is true if the point's sampled depth exceeds
   0.3048 m in every year from 2011 through 2023. Missing heights are
   permitted only where no directly assigned NSI building needs them.

The source inventory, FEMA layers, rasters, household positions, rental slots,
lookup and buyer locations remain local. The public CI tests use synthetic
data for this profile. They cannot establish agreement with the study runs.

## Single-case interface and manual verification

Run from the checkout root in PowerShell. Set the paths to your prepared
inputs and a new output location. Each case runs in a separate process.
The runner refuses an existing case directory. A partial case has no
`complete.json` and cannot pass verification.

```powershell
python -m pip install -r requirements-benchmark.txt
if ($LASTEXITCODE -ne 0) { throw "Installation failed" }
$inputs = "D:\research\inputs"
$runs = "D:\research\wrr-nsi-sample"
$common = @("--households", (Join-Path $inputs "01_location_and_occupancy/agent_initial_state_fixed_locations_with_fi_52141.csv"),
            "--rental-slots", (Join-Path $inputs "assumed_shared_rental_slots.csv"),
            "--lookup", (Join-Path $inputs "lookup.csv"), "--out-root", $runs)
python main.py @common --arm none --draw 0
if ($LASTEXITCODE -ne 0) { throw "Control failed" }
foreach ($draw in 1,2,50) {
    foreach ($arm in "base","stay") {
        python main.py @common --arm $arm --draw $draw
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

## Figure inputs and outputs

The full illustrated command writes `figures/figures.json` last. It records the ensemble
digest, map source hashes, comparison hash and file checksums. To rerender independently
from verified buyer-enabled runs use the following command.

```powershell
python -m scripts.utilities.render_wrr_nsi --out-root D:\research\full\runs --figures D:\research\replot --include-buyers --exposure D:\research\inputs --rental-slots D:\research\inputs\assumed_shared_rental_slots.csv --lookup D:\research\inputs\lookup.csv --comparison D:\research\inputs\payout_comparison.csv --check-pixels
```

| Output | Source and interpretation |
| --- | --- |
| `payout_comparison.png` | Annual adjusted payout averaged over the 50 adaptation runs plus a separate 12-row CSV with year, reference_usd and observed_usd. The reference is the matched historical unadjusted annual mean, not the native ledger of this run. Observations sum three OpenFEMA counties. Their footprints differ from the 27 modeled tracts. |
| `Figure_06.png` | Mean and interquartile range of cumulative losses per starting household (27,318 owners and 5,811 renters), annual premium, insured OOP and payout per active household. |
| `Figure_07.png` | Annual loss per household, ranked within each draw before averaging equal ranks. |
| `Figure_08.png` | Median and interquartile range of action rates by SFHA and tenure. |
| `Figure_09.png` | Annual buyer counts averaged across draws on a 1 km grid by 2020 FI status. The map uses the initial floor for a fixed exposure reference. Dynamic losses use the current floor. |
| `Figure_10.png` | The Figure 7 series divided by the study's median incomes of USD 148,097 and USD 63,699 for owner and renter households. The archive calls the CSV Figure 11. |

The payout comparison uses `payout_comparison.csv` (SHA-256
`81e6515cfec694344ab83be20f4523dc78668781e7b3c3092064f07e91525aa4`).
Its historical series was aggregated from the 50 `baseline_payout` ledgers in
`figure_ensemble_evidence.zip` (SHA-256 `a406deb680c462889926b08f2ceadcd37df2e5af02b9a202f60b64824c4b39e9`).
The observed series uses `OpenFEMA_County_Annual_Claims.csv`
(SHA-256 `29fc6cef709aa06518f7e1bf6b29d807af655e01ea949e8cd098f61da9c9bf85`).
The current run regenerates the adjusted line. The comparison file supplies only the other two lines.

For the map, keep the following paths below the same input root. The renderer checks
the vector and metadata hashes, verifies each raster against the metadata and compares
the sampled depths against all 33,129 locations in each of the four years.

- `01_location_and_occupancy/study_tracts_svi.gpkg`
- `03_flood_depth/coverage_map_20261129/major_rivers_nhd.geojson`
- `03_flood_depth/coverage_map_20261129/coverage_map_provenance.json`
- `03_flood_depth/prb_grids/maxDepthYYYY.asc` for 2020–2023

## Model provenance and verification boundaries

`models/household_posterior.npz` (SHA-256
`be75f3ce9a698a8848d0be4739ef052de7cc1e1daf137eea2484f4b2e43ac5a2`)
stores five verified fits. Each has 4,800 rows of float32 coefficients in the order
intercept, TP, CP, SP. The fitted transformations are beta for owner FI and BP,
Platt for owner elevation and renter relocation, and temperature scaling for renter FI.
These are the same fitted values used for the archived study. Simulation requires no training
observations, fitting code or model cache. To audit the conversion, compare columns with
`posterior_beta_0`, `posterior_beta_tp`, `posterior_beta_cp` and `posterior_beta_sp` and compare
each corresponding transformation with its [frozen source](https://github.com/WenyuChiou/FLOODABM/tree/v1.3.0/models/baseline).

The full study checks 2,400 finance rows, 6,000 action rows and 450 mover comparisons
against the independent archive during release validation. The command verifies the
underlying case files before it derives these tables. For 2012–2023 cumulative actual loss,
the reduction relative to the shared control is 38.38% for owners and 77.57% for renters.
The strict floor-cutoff and alternative-limit experiment is a separate sensitivity case.
Historical workflows remain available through the [v1.3.0 snapshot](https://github.com/WenyuChiou/FLOODABM/tree/v1.3.0).
