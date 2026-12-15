# FLOODABM v2.0.0

FLOODABM simulates household flood losses and adaptation in the Passaic River Basin, New Jersey.
This checkout runs the 2011–2023 residential-point study. The reporting window is 2012–2023.
The study starts with 33,129 households in 27 tracts. Fifty adaptation runs share a no-adaptation
control. Fifty matched stay runs isolate the 2021 relocation choice.

## Public tests

Use CPython 3.14.0 from the repository root.

```powershell
python -m pip install -r requirements-benchmark.txt pytest==9.0.3
python -m pytest -q
python main.py --help
```

The public replay evaluates all five fitted predictors, then fixes the choices in a small
synthetic cohort to exercise a known 2021 move. Other tests cover policy timing, losses,
archives, plotting and failure checks. They require no research data.

## Reproduce the study

Read the [input contract and replay guide](docs/WRR_NSI.md) for file names, checksums and assumptions.
The inventory, rental slots, location lookup, map sources and payout comparison are supplied separately.
A public checkout alone cannot reproduce empirical estimates.

```powershell
python -m pip install -r requirements-figures.txt
python -m scripts.utilities.reproduce_wrr_nsi --inputs D:\research\inputs --output D:\research\sample
python -m scripts.utilities.reproduce_wrr_nsi --inputs D:\research\inputs --output D:\research\full --full --figures --check-pixels
```

The sample checks draws 01, 02 and 50 plus their shared control. The full command validates 101 cases,
writes annual finance, action and paired relocation tables, and reconstructs the five study images
and the payout comparison. The map requires local point-level buyer exports. Omit both figure flags
for a full numerical replay without buyer locations.

Version 2 replaces the earlier command-line interface. Use the
[v1.3.0 checkout](https://github.com/WenyuChiou/FLOODABM/tree/v1.3.0) for the previous
commands and benchmarks. Match the version to the experiment before comparing results.
