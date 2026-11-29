import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.utilities.archive_fixed_point_run import TABLE_SCHEMAS, create_archive, verify_archive
from utils.fixed_point_outputs import ACTIONS, DAMAGE, FINANCE, DIAGNOSTIC_PROVENANCE


@pytest.fixture
def completed_run(tmp_path: Path) -> Path:
    run = tmp_path / "scenario"
    for name, headers in TABLE_SCHEMAS.items():
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=sorted(headers))
            writer.writeheader()
            years = (2011,) if "year" not in headers else (2011, 2012)
            for year in years:
                row = dict.fromkeys(headers, 0)
                row.update({key: value for key, value in {
                    "year": year, "tract_geoid": "09001000100", "group": "owner",
                    "households": 4, "owner_n": 3, "renter_n": 1, "full": 4, "included": 4,
                    "payout_total_usd": 1000, "gross_total_usd": 3000,
                }.items() if key in headers})
                writer.writerow(row)
    (run / "output_summary.json").write_text('{"mode": "minimal"}', encoding="utf8")
    (run / "exposure_manifest.json").write_text(json.dumps({
        "hazard_mode": "fixed_point", "schema_version": 1, "output_mode": "minimal",
        "scenario": "baseline", "decision_seed": 17, "initial_households": 4,
        "source_year_by_year": {"2011": 2012, "2012": 2011},
    }), encoding="utf8")
    (run / "states").mkdir()
    (run / "states/state_for_vuln_2011.csv").write_text("private detail", encoding="utf8")
    return run


def test_archive_keeps_exact_aggregates_and_leaves_source(completed_run, tmp_path):
    run = completed_run
    before = {path: sha256(path.read_bytes()).hexdigest() for path in run.rglob("*") if path.is_file()}
    output = tmp_path / "archive/results.zip"
    report = create_archive(run, output)
    assert verify_archive(output) == report
    assert report["run"]["decision_seed"] == 17
    assert set(report["files"]) == {*TABLE_SCHEMAS, "exposure_manifest.json", "output_summary.json"}
    assert before == {path: sha256(path.read_bytes()).hexdigest() for path in before}
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        create_archive(run, output)
    assert output.read_bytes() == original


@pytest.mark.parametrize("damage", ["missing", "household", "tampered", "truncated"])
def test_archive_rejects_incomplete_or_unverified_payload(completed_run, tmp_path, damage):
    run = completed_run
    output = tmp_path / "results.zip"
    if damage == "tampered":
        create_archive(run, output)
        copy = tmp_path / "modified.zip"
        with ZipFile(output) as original, ZipFile(copy, "w") as altered:
            for name in original.namelist():
                content = original.read(name)
                altered.writestr(name, content + b"\n" if name == FINANCE else content)
        with pytest.raises(ValueError, match="hash or size"):
            verify_archive(copy)
        return

    if damage == "missing":
        (run / "output_summary.json").unlink()
        with pytest.raises(FileNotFoundError, match="output_summary"):
            create_archive(run, output)
    elif damage == "truncated":
        path = run / FINANCE
        path.write_text(path.read_text(encoding="utf8").partition("\n")[0] + "\n", encoding="utf8")
        with pytest.raises(ValueError, match="annual active population"):
            create_archive(run, output)
    else:
        path = run / FINANCE
        path.write_text("household_id," + path.read_text(encoding="utf8"), encoding="utf8")
        with pytest.raises(ValueError, match="aggregate CSV schema"):
            create_archive(run, output)
    assert not output.exists()


def test_archive_preserves_valid_empty_year_after_buyout(completed_run, tmp_path):
    run = completed_run
    panel = run / "decisions/action_panel_counts.csv"
    header, first_year, second_year = panel.read_text().splitlines()
    values = dict(zip(header.split(","), second_year.split(","), strict=True))
    values.update(owner_n="0", renter_n="0")
    panel.write_text("\n".join((header, first_year, ",".join(values.values()))) + "\n", encoding="utf8")
    for name in (FINANCE, ACTIONS, DAMAGE):
        path = run / name
        path.write_text("\n".join(path.read_text().splitlines()[:2]) + "\n", encoding="utf8")
    report = create_archive(run, tmp_path / "terminal.zip")
    assert report["run"]["source_year_by_year"] == {"2011": 2012, "2012": 2011}


def test_diagnostic_replot_and_archive_bind_to_the_same_run(completed_run, tmp_path, monkeypatch):
    from scripts.utilities.plot_fixed_point_run import main
    from utils import plots
    from utils.fixed_point_outputs import DIAGNOSTIC_PLOTS

    run = completed_run
    figures = tmp_path / "report"
    original = plots.plot_cumulative_payout_from_tract
    marks = []

    def plot_payout(finance_dir, figure_dir, severe_years, **kwargs):
        marks.append(severe_years)
        return original(finance_dir, figure_dir, severe_years, **kwargs)

    monkeypatch.setattr(plots, "plot_cumulative_payout_from_tract", plot_payout)
    main([str(run), "--out-dir", str(figures)])
    assert marks == [(2012,)]
    before = {p.relative_to(figures).as_posix(): p.read_bytes() for p in figures.rglob("*") if p.is_file()}
    assert set(before) == {*DIAGNOSTIC_PLOTS, DIAGNOSTIC_PROVENANCE}
    assert not (run / "visualization").exists()
    assert len(create_archive(run, tmp_path / "with_figures.zip", plots_from=figures)["files"]) == 12

    finance = run / FINANCE
    finance.write_text(finance.read_text() + "\n", encoding="utf8")
    monkeypatch.setattr(plots, "plot_cumulative_payout_from_tract", lambda *args, **kwargs: None)
    with pytest.raises(FileNotFoundError, match="cumulative_payout"):
        main([str(run), "--out-dir", str(figures)])
    assert before == {name: (figures / name).read_bytes() for name in before}
    with pytest.raises(ValueError, match="figures do not match"):
        create_archive(run, tmp_path / "wrong.zip", plots_from=figures)
    assert not (tmp_path / "wrong.zip").exists()
