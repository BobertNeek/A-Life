"""Reopen a Standard2048 ridge cohort for independent transfer probes.

The parent stays immutable. Use the original executable and the driver's
ordinary copied-save procedure. A blocked edit remains a reported outcome.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import analyze_environment_learning as analysis
import run_environment_learning as learning
from run_environment_learning import check, digest, inventory, plan, read, running, write

MODES = ("appearance", "moved")


def base_design(source):
    protocol = read(source / "protocol.json")
    check(protocol["design"] == plan("ridge"), "need the full ridge assignment")
    check("disposable_decoder" not in protocol, "disposable trials have no reusable saves")
    check(protocol["analyzer"] == digest(Path(analysis.__file__))
          and protocol["driver"] == digest(Path(learning.__file__)), "parent scripts changed")
    return protocol


def binding(source):
    protocol = base_design(source)
    return dict(schema=1, modes=list(MODES), binary=protocol["binary"],
                parent=digest(source / "protocol.json"), observations=digest(source / "report.json"),
                transfer=digest(Path(__file__)))


def distinct(source, target):
    source = source.resolve()
    target = target.resolve()
    check(not source.is_relative_to(target) and not target.is_relative_to(source),
          "use separate source and transfer folders")


def parent_inputs(folder, spec):
    check(read(folder / "spec.json") == spec, "assignment changed")
    life = folder / "life"
    if not (life / "boundary.json").exists():
        check(not (folder / "inventory.json").exists(), "missing parent boundary")
        return None
    files = read(folder / "inventory.json")
    check(files == inventory(life), "changed parent assets")
    return files


def run(source, target, exe, stop):
    distinct(source, target)
    check(stop.is_absolute() and stop.parent.is_dir(), "need an absolute STOP-LAB path")
    running(stop)
    protocol = binding(source)
    check(exe.is_file() and digest(exe) == protocol["binary"], "use the original executable")
    target.mkdir(parents=True)
    write(target / "protocol.json", protocol)
    for i, spec in enumerate(plan("ridge")["specs"]):
        running(stop)
        original, dest = [root / f"{i:03}" for root in (source, target)]
        dest.mkdir()
        write(dest / "spec.json", spec)
        files = parent_inputs(original, spec)
        if files is None:
            continue
        write(dest / "parent.json", files)
        for mode in MODES:
            running(stop)
            print(i, mode, flush=True)
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                copy = shutil.copytree(original / "life", Path(tmp) / "copy")
                check(inventory(copy) == files, "inexact copy")
                learning.launch(exe, dict(protocol, stop=str(stop)), dest, copy, mode)
        check(inventory(original / "life") == files, "changed parent")
    check(binding(source) == protocol, "source changed during measurements")


def adjudicate(mode, spec, original, meta, rows):
    check(mode in MODES and len(rows) == spec["probe"], "wrong transfer length")
    check(all(row["phase"] == mode and row["lead"] is None for row in rows), "guided probe")
    first = rows[0]["before"]
    analysis.validate_layout(original, first, mode, meta["pieces"])
    check(first["fire"] == original["fire"], "hearth moved")
    for role in ("learner", "peer"):
        before, after = original[role], first[role]
        check((before is None) == (after is None), "participant changed")
        if before is not None:
            check(before["entity"] == after["entity"] and before["pos"] == after["pos"],
                  "Shaper displaced participant")
    for row in rows:
        analysis.validate_ridge_heat(row["before"], spec["focus"])
    result = analysis.summarize(rows)
    if mode == "appearance":
        check(any(original["toy"]["physical"][k] != first["toy"]["physical"][k]
                  for k in ("color", "material", "shape")), "unchanged instrument")
    return result


def review(source, target):
    distinct(source, target)
    check(read(target / "protocol.json") == binding(source), "transfer binding changed")
    report = analysis.audit(source)
    check(report == read(source / "report.json"), "parent no longer verifies")
    design = plan("ridge")
    for i, (spec, entry) in enumerate(zip(design["specs"], report["lives"], strict=True)):
        original, dest = [root / f"{i:03}" for root in (source, target)]
        check(read(dest / "spec.json") == spec, "wrong transfer assignment")
        files = parent_inputs(original, spec)
        if files is None:
            check("learn" in entry["blocked"] and {f.name for f in dest.iterdir()} == {"spec.json"},
                  "unexpected branch on uncommitted life")
            continue
        check(files == read(dest / "parent.json"), "parent inventory differs")
        boundary = read(original / "life" / "boundary.json")
        retained, baseline = analysis.trace(original, "retained")
        check(retained["start"] == boundary and baseline, "changed retained branch")
        for mode in MODES:
            meta, rows = analysis.trace(dest, mode)
            check(meta["start"] == boundary and analysis.hardware(meta) == entry["hardware"]
                  and meta["source"] == entry["source"], "changed restart, device or founder")
            if "blocked" in meta:
                check(not rows and meta["end"] == boundary["tick"], "partial blocked edit")
                entry["blocked"][mode] = meta["blocked"]
            else:
                entry["phases"][mode] = adjudicate(mode, spec, baseline[0]["before"], meta, rows)
    return analysis.compare(report["lives"], [*design["modes"], *MODES])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--stop", type=Path)
    args = parser.parse_args()
    if args.exe or args.stop:
        check(args.exe and args.stop, "choose both --exe and --stop to execute")
        run(args.source.resolve(), args.out.resolve(), args.exe.resolve(), args.stop)
    result = review(args.source.resolve(), args.out.resolve())
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
