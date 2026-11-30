"""Package and verify fixed-point tract results without changing the source run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from utils.fixed_point_outputs import ACTIONS, DAMAGE, DIAGNOSTIC_PLOTS, DIAGNOSTIC_PROVENANCE, FINANCE

RUN_METADATA = ("exposure_manifest.json", "output_summary.json")
TABLE_SCHEMAS = {
    FINANCE: {"year", "tract_geoid", "households", "gross_total_usd", "payout_total_usd", "policyholders", "claims"},
    DAMAGE: {"year", "tract_geoid", "owner_usd", "renter_usd", "both_usd"},
    ACTIONS: {"year", "tract_geoid", "owner_N_total", "renter_N_total"},
    "decisions/action_panel_counts.csv": {"year", "owner_n", "renter_n"},
    "exposure_coverage.csv": {"tract_geoid", "group", "full", "included", "excluded"},
    "tp_traj.csv": {"year", "tract_geoid", "TP_owner", "TP_renter"},
    "flood_years_by_tract.csv": {"year", "tract_geoid", "ratio", "depth_m"},
}
HOUSEHOLD_COLUMNS = {
    "i", "i_orig", "household_id", "agent_id", "site_id", "unit_id", "exposure_point_id",
    "latitude", "longitude", "address",
}
MANIFEST = "archive_manifest.json"
PLOT_MEMBERS = {f"visualization/{name}" for name in DIAGNOSTIC_PLOTS}
PLOT_RECORD = f"visualization/{DIAGNOSTIC_PROVENANCE}"


def _metadata(archive: ZipFile) -> dict:
    run = json.loads(archive.read(RUN_METADATA[0]))
    summary = json.loads(archive.read(RUN_METADATA[1]))
    if (not isinstance(run, dict) or not isinstance(summary, dict)
            or run.get("hazard_mode") != "fixed_point" or run.get("schema_version") != 1
            or run.get("scenario") not in {"baseline", "worst"}
            or run.get("output_mode") not in {"minimal", "summary", "full"}
            or run.get("output_mode") != summary.get("mode")
            or not run.get("source_year_by_year") or "decision_seed" not in run
            or type(run.get("initial_households")) is not int or run["initial_households"] < 1):
        raise ValueError("Expected a completed fixed-point run with matching manifests")
    metadata = {
        key: run.get(key) for key in (
            "model", "scenario", "output_mode", "source_revision", "decision_seed",
            "decision_seed_mode", "depth_seed",
            "posterior_index", "source_year_by_year", "initial_households",
            "households_sha256", "rental_slots_sha256",
        )
    }
    if "rental_destination_points_sha256" in run:
        metadata["rental_destination_points_sha256"] = run["rental_destination_points_sha256"]
    return metadata


def _aggregate_rows(archive: ZipFile, name: str):
    with io.TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        columns = set(header)
        if not TABLE_SCHEMAS[name] <= columns or len(columns) != len(header) or columns & HOUSEHOLD_COLUMNS:
            raise ValueError(f"Unexpected aggregate CSV schema: {name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Unexpected aggregate CSV row width: {name}")
            yield row


def _check_payload(archive: ZipFile, names: set[str], run: dict) -> None:
    years = set(run["source_year_by_year"])
    counts = {}
    for row in _aggregate_rows(archive, "decisions/action_panel_counts.csv"):
        year = row["year"]
        if year in counts or min(int(row["owner_n"]), int(row["renter_n"])) < 0:
            raise ValueError("Invalid annual action counts")
        counts[year] = int(row["owner_n"]) + int(row["renter_n"])
    initial = run["initial_households"]
    if counts.keys() != years or counts[min(years)] != initial:
        raise ValueError("Annual action counts do not cover the simulation years and initial population")

    included = sum(int(row["included"]) for row in _aggregate_rows(archive, "exposure_coverage.csv"))
    if included != initial:
        raise ValueError("Exposure coverage does not match the initial population")

    balance = counts.copy()
    finance_keys = set()
    for row in _aggregate_rows(archive, FINANCE):
        key = row["year"], row["tract_geoid"]
        households = int(row["households"])
        if key in finance_keys or key[0] not in years or not key[1] or households <= 0:
            raise ValueError("Invalid tract-year finance counts")
        finance_keys.add(key)
        balance[key[0]] -= households
    if any(balance.values()):
        raise ValueError("Tract finance does not match the annual active population")

    for name in (DAMAGE, ACTIONS):
        keys = [(row["year"], row["tract_geoid"]) for row in _aggregate_rows(archive, name)]
        if len(keys) != len(finance_keys) or set(keys) != finance_keys:
            raise ValueError(f"Aggregate CSV does not cover the finance tract-years: {name}")
    if {row["year"] for row in _aggregate_rows(archive, "flood_years_by_tract.csv")} != years:
        raise ValueError("Flood bookkeeping does not cover the simulation years")
    tp_years = {row["year"] for row in _aggregate_rows(archive, "tp_traj.csv")}
    expected_tp = {year for year, count in counts.items() if count} if run["scenario"] == "baseline" else set()
    if not expected_tp <= tp_years or not tp_years <= years:
        raise ValueError("TP trajectory does not cover the simulation's active years")

    for name in names & PLOT_MEMBERS:
        with archive.open(name) as source:
            if source.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Invalid diagnostic PNG: {name}")
            source.seek(-12, os.SEEK_END)
            if source.read(12) != b"\x00\x00\x00\x00IEND\xaeB\x60\x82":
                raise ValueError(f"Incomplete diagnostic PNG: {name}")


def _file_record(archive: ZipFile, name: str) -> dict:
    with archive.open(name) as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    role = "aggregate_data"
    if name in PLOT_MEMBERS:
        role = "derived_figure"
    elif name == PLOT_RECORD or name in RUN_METADATA:
        role = "provenance"
    return {"role": role, "bytes": archive.getinfo(name).file_size, "sha256": digest}


def verify_archive(path: Path) -> dict:
    """Verify the exact member list and hashes before the ZIP is used."""
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        required = {*TABLE_SCHEMAS, *RUN_METADATA, MANIFEST}
        if (len(names) != len(archive.namelist()) or not required <= names
                or names - required not in (set(), PLOT_MEMBERS | {PLOT_RECORD})):
            raise ValueError("Unexpected or missing archive members")
        manifest = json.loads(archive.read(MANIFEST))
        run = _metadata(archive)
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or manifest.get("run") != run:
            raise ValueError("Archive metadata mismatch")
        members = names - {MANIFEST}
        _check_payload(archive, members, run)
        files = {name: _file_record(archive, name) for name in members}
        if manifest.get("files") != files:
            raise ValueError("Archive hash or size mismatch")
        if PLOT_RECORD in members:
            expected = {
                "sources": {name: files[name]["sha256"] for name in (FINANCE, RUN_METADATA[0])},
                "figures": {name: files[f"visualization/{name}"]["sha256"] for name in DIAGNOSTIC_PLOTS},
            }
            if json.loads(archive.read(PLOT_RECORD)) != expected:
                raise ValueError("Diagnostic figures do not match the archived run")
        return manifest


def create_archive(run_dir: Path, output: Path, *, plots_from: Path | None = None) -> dict:
    """Publish one verified ZIP atomically. Refuse to overwrite an existing archive."""
    if output.suffix.lower() != ".zip":
        raise ValueError("Archive destination must end in .zip")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)

    sources = {name: run_dir / name for name in (*RUN_METADATA, *TABLE_SCHEMAS)}
    if plots_from is not None:
        sources.update({
            f"visualization/{name}": plots_from / name for name in (*DIAGNOSTIC_PLOTS, DIAGNOSTIC_PROVENANCE)
        })
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(f"Required run artifact is missing: {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".floodabm-archive-", dir=output.parent) as temp_dir:
        staged = Path(temp_dir) / "run.zip"
        with ZipFile(staged, "w", ZIP_DEFLATED) as archive:
            for name, source in sorted(sources.items()):
                archive.write(source, name)
        with ZipFile(staged, "a", ZIP_DEFLATED) as archive:
            manifest = {
                "schema_version": 1,
                "run": _metadata(archive),
                "files": {name: _file_record(archive, name) for name in sorted(sources)},
            }
            archive.writestr(MANIFEST, json.dumps(manifest, indent=2) + "\n")
        verified = verify_archive(staged)
        # The same-directory hard link publishes atomically and fails if another writer got there first.
        os.link(staged, output)
    return verified


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("run_dir", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument("--plots-from", type=Path, help="Include the two named diagnostic PNGs from this folder")
    verify = commands.add_parser("verify")
    verify.add_argument("archive", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            path = args.output
            result = create_archive(args.run_dir, path, plots_from=args.plots_from)
        else:
            path = args.archive
            result = verify_archive(path)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {len(result['files'])} artifacts in {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
