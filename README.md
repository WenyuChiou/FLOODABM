# FLOODABM

FLOODABM couples a catastrophe (CAT) flood model with an agent-based model (ABM)
to simulate how homeowners and renters adapt to repeated floods and how their
decisions shape long-term flood risk and financial losses.

Each year, flood damage at a household’s current home influences its decisions.
Owners and renters can buy insurance. Owners can also elevate their homes or
accept a buyout, while renters can relocate. These choices affect how much
households lose in future floods.

[![The CAT–ABM framework links flood damage to household decisions that change future exposure, vulnerability, and insurance coverage.](docs/floodabm-framework.png)](docs/floodabm-framework.png)

## Quick start

Use PowerShell on Windows with **Python 3.14.0**. This example runs a small
simulation with synthetic households and requires no research data.

```powershell
git clone --branch v2.0.0 --depth 1 https://github.com/WenyuChiou/FLOODABM.git
cd FLOODABM
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-benchmark.txt pytest==9.0.3
& $python -m pytest -q tests/test_synthetic_replay.py
```

## Run the model

To simulate the Passaic River Basin study, you need the separately supplied
[household, rental, and foundation-height inputs](docs/WRR_NSI.md#external-inputs).
In the same PowerShell session, set the input path and choose a new output
folder. Keep both directories outside the repository.

```powershell
$inputs = "..\study-inputs"
$output = "..\study-results"
& $python -m scripts.utilities.reproduce_wrr_nsi --inputs $inputs --output $output
```

This runs a sample. Add `--full` to run the complete study. Results appear
under `runs/` and `tables/` in the output folder. See the
[study guide](docs/WRR_NSI.md) for single runs, figures, and output definitions.

## Citation

> Chiou, W., Yang, Y. C. E., Tanaka, T., Jamrussri, S., & Feng, S. (2026).
> *FLOODABM: A coupled agent-based and catastrophe flood modeling framework for household flood adaptation*
> (Version 2.0.0) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25258122](https://doi.org/10.5281/zenodo.25258122)

[Citation metadata](CITATION.cff)

## License

[MIT License](https://opensource.org/licenses/MIT)
