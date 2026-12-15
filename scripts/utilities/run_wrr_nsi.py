"""Run one matched WRR NSI case with external, checksum-verified inputs."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import yaml

from main import ROOT, run_single_scenario
from modules.nsi_study import NSIStudy
from scripts.utilities.run_mc100_local import decision_seed, posterior_index
from utils.fixed_point_outputs import file_sha256, source_revision

CONFIG = ROOT / "config" / "wrr_household_tp_35_45.yaml"
HASHES = {
    "households": "3d23dcd3bbe11c28ddffaa2af01e0a4c3d26f08e40f2f491041f68a6cb920bd1",
    "rental_slots": "83e0229e8e98b941a610d736c0c6f5a288c6b75c508ba6f108c4c7b0d0263b3e",
    "lookup": "d9f3e42979f397898960fa2aba8b76d4b3297926c3a0819e7620d77890a80b2a",
    "config_lf": "5f3b58ff815e4d2f4677a8c5effeb38da158853286a1cd41e711689b4e3a74ea",
}


def inputs(households, rental_slots, lookup):
    """Check original bytes before parsing. Read only lookup.csv from an archive."""
    config = CONFIG.read_text(encoding="utf-8")
    if lookup.suffix.lower() == ".zip":
        with ZipFile(lookup) as archive:
            data = archive.read("lookup.csv")
    else:
        data = lookup.read_bytes()
    actual = dict(households=file_sha256(households), rental_slots=file_sha256(rental_slots),
                  lookup=sha256(data).hexdigest(), config_lf=sha256(config.encode()).hexdigest())
    for name, digest in actual.items():
        if digest != HASHES[name]:
            raise ValueError(f"WRR NSI input checksum mismatch for {name}")
    cfg = yaml.safe_load(config)
    cfg["files"].update(households=str(households.resolve()), rental_slots=str(rental_slots.resolve()))
    return cfg, pd.read_csv(BytesIO(data))


def main(argv=None):
    """Write the completion record last so interrupted runs cannot count as evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("households", "rental-slots", "lookup", "out-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=("base", "stay", "none"), required=True)
    parser.add_argument("--draw", type=int, required=True)
    parser.add_argument("--include-buyers", action="store_true",
                        help="Write sensitive point-level purchase counts locally for the base arm")
    args = parser.parse_args(argv)
    if not (args.draw == 0 if args.arm == "none" else 1 <= args.draw <= 50):
        parser.error("Use draw 0 for none, or draws 1 through 50 for base and stay")
    if args.include_buyers and args.arm != "base":
        parser.error("--include-buyers applies only to the base arm")
    root = args.out_root.resolve()
    if root.is_relative_to(ROOT):
        parser.error("Keep all study outputs outside the source checkout")
    cfg, lookup = inputs(args.households, args.rental_slots, args.lookup)
    study = NSIStudy(lookup, args.arm, args.draw, buyers=args.include_buyers)
    study.settings["inputs_sha256"] = HASHES
    # The shared no-adaptation control uses draw 1's actual stream, with label 00.
    number = args.draw or 1
    seed, posterior = decision_seed(number), posterior_index(number)
    dest = root / args.arm / f"{args.draw:02d}"
    if dest.resolve().is_relative_to(ROOT):
        parser.error("Study directory resolves into the checkout")
    dest.mkdir(parents=True, exist_ok=False)
    config = dest / "case.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    original = os.environ.get("FLOODABM_POSTERIOR_IDX")
    os.environ["FLOODABM_POSTERIOR_IDX"] = str(posterior)
    try:
        run_single_scenario([
            "--config", str(config), "--scenario", "worst" if args.arm == "none" else "baseline",
            "--decision-seed", str(seed), "--years", "13", "--out-root", str(dest / "native"),
            "--output-mode", "minimal", "--no-plots",
        ], nsi_study=study)
    finally:
        if original is None:
            os.environ.pop("FLOODABM_POSTERIOR_IDX", None)
        else:
            os.environ["FLOODABM_POSTERIOR_IDX"] = original
    if study.direct_counts[0] != 27930 or study.finance[0].households.sum() != 33129:
        raise ValueError("Unexpected initial NSI assignment")
    report = dict(**study.settings, source=source_revision(ROOT), decision_seed=seed,
                  posterior=posterior, tokens=study.tokens, direct_counts=study.direct_counts, files={})
    for name, table in study.tables():
        path = dest / f"{name}_{args.draw:02d}.csv"
        table.to_csv(path, index=False, lineterminator="\r\n")
        report["files"][path.name] = file_sha256(path)
    pending = dest / "complete.tmp"
    pending.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pending.replace(dest / "complete.json")
    print(f"Completed {dest}")


if __name__ == "__main__":
    main()
