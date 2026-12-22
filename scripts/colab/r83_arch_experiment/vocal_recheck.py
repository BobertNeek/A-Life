"""Isolated controlled paired follow-up harness for the R83 Vocal-channel speech fix.

Runs and analyzes an independent 18,000-tick controlled-GPU (`controlled_gpu_time_ns=0`,
ATP on, 4 juvenile founders, natural supplies, mutations disabled) follow-up on the six
original Stage 2A matched seeds for the audited Vocal-channel settings (all 8 settings with
`'Vocal'` in `realized.factorized_motor_channels`, including clamp alias, plus unmodified
`control_r83`).

Design and safety boundaries:
  - Completely separate from the main Stage 2A/2B/2C/3 campaign: uses an explicit separate
    session state path outside `target/r83-arch-experiment`, a distinct output directory,
    a pinned `_recheck_manifest.json` (binary compressed + uncompressed SHA-256, checkpoint
    SHA-256, audit SHA-256, protocol, filename tag, remote stage name), and read-only access
    to archived pre-fix Stage 2A JSONs.
  - Connects ONLY to an already-initialized compatible separate Colab GPU session; VM start,
    stop, and Linux binary build remain under supervisor control via `colab_ops.py`.
  - Fails closed on path overlap, stale/mismatched binary or checkpoint hashes, unmanifested
    or mixed directories, foreign variants, corrupt/partial/errored/conflicting trials,
    missing or unpaired seeds, ATP/telemetry violations, non-vocal baseline violations,
    control pre-vs-post biological outcome mismatches, and clamp-alias divergence.
  - Produces compact verified descriptive paired statistics (post-vs-control and same-seed
    post-vs-pre) with no policy or causal overclaims and strict separation from Stage 2B/2C/3.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import colab_ops  # noqa: E402
import run_experiment  # noqa: E402

MANIFEST_FILENAME = "_recheck_manifest.json"
MANIFEST_SCHEMA = "alife.r83_vocal_recheck_manifest.v1"
SUMMARY_SCHEMA = "alife.r83_vocal_recheck_summary.v1"
CONTROL_ID = "control_r83"

TICKS_REQUIRED = 18000
CONTROLLED_GPU_TIME_NS = 0
FOUNDERS_REQUIRED = 4
DEFAULT_WORKERS = 16
STAGE2A_SEEDS = list(run_experiment.STAGE2A_SEEDS)
SNAPSHOTS_18K = list(run_experiment.SNAPSHOTS_18K)

DEFAULT_STATE_PATH = colab_ops.ROOT / "target" / "r83-vocal-recheck" / "recheck_session.json"
DEFAULT_OUT_DIR = colab_ops.DEFAULT_LAB_DIR.parent / "R83-vocal-recheck-20261222"
DEFAULT_PRE_DIR = colab_ops.DEFAULT_LAB_DIR / "stage2a"
DEFAULT_LAB_AUDIT_PATH = colab_ops.DEFAULT_LAB_DIR / "variant_audit.json"

CORE_RECHECK_METRICS = (
    "rejected_decision_rate",
    "total_rejected_actions",
    "organism_decision_ticks",
    "meals_eaten",
    "starvation_deaths",
    "extinct",
    "graduation_passed",
    "gen2_born",
    "gen3_born",
    "alive_at_end",
)

LOWER_IS_BETTER_RECHECK = {
    "rejected_decision_rate",
    "total_rejected_actions",
    "starvation_deaths",
    "extinct",
}

SCOPE_NOTE = (
    "Independent controlled 18,000-tick GPU follow-up (controlled_gpu_time_ns=0, ATP on, "
    "4 juvenile founders, natural supplies, mutations disabled) on the original Stage 2A "
    "matched seeds for the audited Vocal-channel settings plus unmodified control_r83. "
    "Strictly separate from original Stages 2B, 2C, and 3; outputs must not be merged into "
    "main campaign raw directories or pooled into Stage 2B/2C/3 confirmation statistics. "
    "Results are compact verified descriptive paired statistics on n<=6 matched seeds only "
    "and do not support out-of-sample generalization, 30k-tick durability, normal-GPU-timing "
    "equivalence, or policy/causal overclaims."
)


class VocalRecheckError(RuntimeError):
    """Base error for fail-closed vocal recheck checks."""


class VocalRecheckValidationError(VocalRecheckError):
    """Raised when inputs, paths, manifests, remote artifacts, or trials fail validation."""


class VocalRecheckBlockingError(VocalRecheckError):
    """Raised when blocking scientific/integrity gates fail (e.g. control pre/post mismatch)."""


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def default_audit_path() -> Path:
    if DEFAULT_LAB_AUDIT_PATH.exists():
        return DEFAULT_LAB_AUDIT_PATH
    return run_experiment.AUDIT_DEFAULT


def _norm_path(p: Path) -> Path:
    return Path(os.path.normcase(str(p.resolve())))


def _paths_overlap(a: Path, b: Path) -> bool:
    na = _norm_path(a)
    nb = _norm_path(b)
    if na == nb:
        return True
    try:
        na.relative_to(nb)
        return True
    except ValueError:
        pass
    try:
        nb.relative_to(na)
        return True
    except ValueError:
        return False


def validate_isolation_paths(
    *,
    out_dir: Path,
    state_file: Path | None = None,
    pre_dir: Path | None = None,
    main_lab_dir: Path = colab_ops.DEFAULT_LAB_DIR,
    main_exp_dir: Path = colab_ops.DEFAULT_EXP_DIR,
) -> None:
    """Enforce strict separation from original campaign directories and state files."""
    if _paths_overlap(out_dir, main_lab_dir):
        raise VocalRecheckValidationError(
            f"out_dir ({out_dir.resolve()}) overlaps main campaign lab dir ({main_lab_dir.resolve()}); "
            "refusing to mix recheck outputs with the main campaign."
        )
    if _paths_overlap(out_dir, main_exp_dir):
        raise VocalRecheckValidationError(
            f"out_dir ({out_dir.resolve()}) overlaps main experiment state dir ({main_exp_dir.resolve()})."
        )
    if pre_dir is not None and _paths_overlap(out_dir, pre_dir):
        raise VocalRecheckValidationError(
            f"out_dir ({out_dir.resolve()}) overlaps read-only pre_dir ({pre_dir.resolve()}); "
            "refusing to write into or mix with pre-fix results."
        )
    if state_file is not None:
        if _paths_overlap(state_file, main_exp_dir) or _norm_path(state_file) == _norm_path(run_experiment.STATE_DEFAULT):
            raise VocalRecheckValidationError(
                f"state_file ({state_file.resolve()}) is inside or matches original experiment state dir "
                f"({main_exp_dir.resolve()}); use a separate explicit state path."
            )
        if _paths_overlap(state_file, main_lab_dir):
            raise VocalRecheckValidationError(
                f"state_file ({state_file.resolve()}) overlaps main campaign lab dir ({main_lab_dir.resolve()})."
            )
        if pre_dir is not None and _paths_overlap(state_file, pre_dir):
            raise VocalRecheckValidationError(
                f"state_file ({state_file.resolve()}) overlaps read-only pre_dir ({pre_dir.resolve()})."
            )
        if _paths_overlap(state_file, out_dir):
            raise VocalRecheckValidationError(
                f"state_file ({state_file.resolve()}) must be outside out_dir ({out_dir.resolve()}) "
                "so session JSON never mixes with trial outputs."
            )


def parse_motor_channels(raw: Any) -> list[str]:
    """Parse realized.factorized_motor_channels from either a Rust debug string or JSON list."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1]
        if not s.strip():
            return []
        return [tok.strip().strip("'\"") for tok in s.split(",") if tok.strip().strip("'\"")]
    return []


def parse_seeds_arg(seeds_arg: str | list[int] | None) -> list[int]:
    """Parse and validate a non-empty subset of the 6 original Stage 2A matched seeds."""
    if seeds_arg is None or (isinstance(seeds_arg, str) and not seeds_arg.strip()):
        return list(STAGE2A_SEEDS)
    raw_items: list[Any]
    if isinstance(seeds_arg, str):
        raw_items = [x.strip() for x in seeds_arg.split(",") if x.strip()]
    else:
        raw_items = list(seeds_arg)
    if not raw_items:
        raise VocalRecheckValidationError("Seed subset cannot be empty.")
    allowed = set(STAGE2A_SEEDS)
    out: list[int] = []
    seen: set[int] = set()
    for item in raw_items:
        if isinstance(item, bool):
            raise VocalRecheckValidationError(f"Invalid seed value: {item!r}")
        try:
            s = int(item)
        except (TypeError, ValueError) as exc:
            raise VocalRecheckValidationError(f"Invalid integer seed: {item!r}") from exc
        if s not in allowed:
            raise VocalRecheckValidationError(
                f"Seed {s} is not one of the 6 original Stage 2A matched seeds {STAGE2A_SEEDS}."
            )
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def discover_vocal_cohort(
    audit_path: Path,
    *,
    skip_alias: bool = False,
    control_id: str = CONTROL_ID,
) -> dict[str, Any]:
    """Auto-identify all audited runnable variants with 'Vocal' in realized.factorized_motor_channels
    (including clamp aliases) plus the unmodified non-vocal R83 control."""
    if not audit_path.is_file():
        raise VocalRecheckValidationError(f"variant_audit.json not found: {audit_path}")
    raw_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    ckpt = raw_audit.get("checkpoint_sha256")
    if ckpt is not None and ckpt != analyze.EXPECTED_R83_SHA256:
        raise VocalRecheckValidationError(
            f"variant_audit.json checkpoint_sha256={ckpt} != expected {analyze.EXPECTED_R83_SHA256}"
        )

    audit_by_id = analyze.load_variant_audit_index(audit_path)
    by_id, runnable_specs = run_experiment.load_audited_variants(audit_path)

    ctrl_row = audit_by_id.get(control_id)
    if ctrl_row is None or control_id not in by_id:
        raise VocalRecheckValidationError(f"Required control '{control_id}' missing from {audit_path}")
    if ctrl_row.get("status") != "control":
        raise VocalRecheckValidationError(f"Control '{control_id}' has invalid audit status={ctrl_row.get('status')}")
    ctrl_channels = parse_motor_channels((ctrl_row.get("realized") or {}).get("factorized_motor_channels"))
    if "Vocal" in ctrl_channels:
        raise VocalRecheckValidationError(
            f"Non-vocal baseline check failed: control '{control_id}' unexpectedly has Vocal channel ({ctrl_channels})"
        )

    all_vocal_specs: list[dict[str, Any]] = []
    channels_by_id: dict[str, list[str]] = {control_id: ctrl_channels}
    phash_to_vids: dict[str, list[str]] = defaultdict(list)

    for spec in runnable_specs:
        vid = spec["id"]
        if vid == control_id:
            continue
        row = audit_by_id[vid]
        ch = parse_motor_channels((row.get("realized") or {}).get("factorized_motor_channels"))
        if "Vocal" not in ch:
            continue
        all_vocal_specs.append(spec)
        channels_by_id[vid] = ch
        ph = (row.get("realized") or {}).get("phenotype_hash")
        if isinstance(ph, str) and ph.strip():
            phash_to_vids[ph].append(vid)

    if not all_vocal_specs:
        raise VocalRecheckValidationError(f"No audited runnable Vocal variants found in {audit_path}")

    # Detect clamp/phenotype aliases with the exact same canonicalization rule as analyze.py.
    clamp_aliases: dict[str, str] = {}
    for ph, vids in sorted(phash_to_vids.items()):
        if len(vids) <= 1:
            continue
        ordered = sorted(
            vids,
            key=lambda x: (1 if audit_by_id[x].get("status") == "clamped_expressed" else 0, x),
        )
        canon = ordered[0]
        for dup in ordered[1:]:
            clamp_aliases[dup] = canon

    selected_vocal_specs = [
        spec for spec in all_vocal_specs if not (skip_alias and spec["id"] in clamp_aliases)
    ]
    included_clamp_aliases = {
        alias: canon for alias, canon in clamp_aliases.items() if any(s["id"] == alias for s in selected_vocal_specs)
    }
    skipped_clamp_aliases = {
        alias: canon for alias, canon in clamp_aliases.items() if alias not in included_clamp_aliases
    }
    control_spec = by_id[control_id]
    selected_specs = [control_spec] + selected_vocal_specs
    return {
        "audit_path": str(audit_path.resolve()),
        "audit_sha256": colab_ops.sha256_file(audit_path),
        "audit_by_id": audit_by_id,
        "control_id": control_id,
        "control_spec": control_spec,
        "all_vocal_specs": all_vocal_specs,
        "all_vocal_ids": [s["id"] for s in all_vocal_specs],
        "selected_vocal_specs": selected_vocal_specs,
        "selected_vocal_ids": [s["id"] for s in selected_vocal_specs],
        "selected_specs": selected_specs,
        "selected_variant_ids": [s["id"] for s in selected_specs],
        "independent_vocal_ids": [s["id"] for s in selected_vocal_specs if s["id"] not in clamp_aliases],
        "clamp_aliases": clamp_aliases,
        "included_clamp_aliases": included_clamp_aliases,
        "skipped_clamp_aliases": skipped_clamp_aliases,
        "skip_alias": bool(skip_alias),
        "channels_by_id": channels_by_id,
        "non_vocal_baseline_check": {
            "control_id": control_id,
            "factorized_motor_channels": ctrl_channels,
            "has_vocal_channel": "Vocal" in ctrl_channels,
            "passed": "Vocal" not in ctrl_channels,
        },
    }


def make_filename_tag(binary_gz_sha256: str) -> str:
    return f"vocal_recheck_{binary_gz_sha256[:8]}"


def make_remote_stage_name(binary_gz_sha256: str) -> str:
    return f"vocal_recheck_{binary_gz_sha256[:8]}"


def build_ordered_jobs(
    selected_specs: list[dict[str, Any]],
    seeds: list[int],
    *,
    tag: str,
) -> list[dict[str, Any]]:
    """Build jobs ordered by seed (control first, then vocal variants per seed) for early paired recovery."""
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for spec in selected_specs:
            job = run_experiment.make_job(
                spec,
                seed,
                TICKS_REQUIRED,
                CONTROLLED_GPU_TIME_NS,
                SNAPSHOTS_18K,
                tag,
            )
            if (
                job.get("founders") != FOUNDERS_REQUIRED
                or job.get("mutations_disabled") is not True
                or job.get("ticks") != TICKS_REQUIRED
                or job.get("controlled_gpu_time_ns") != CONTROLLED_GPU_TIME_NS
            ):
                raise VocalRecheckValidationError(f"Generated job violated recheck protocol: {job}")
            jobs.append(job)
    return jobs


def order_pending_jobs_by_seed(
    pending_jobs: list[dict[str, Any]],
    seeds: list[int],
    variant_order: list[str],
    *,
    control_id: str = CONTROL_ID,
) -> list[dict[str, Any]]:
    """Order pending jobs by seed (control first, then vocal variants) regardless of worker count."""
    seed_rank = {s: idx for idx, s in enumerate(seeds)}
    var_rank = {vid: idx for idx, vid in enumerate(variant_order)}
    return sorted(
        pending_jobs,
        key=lambda j: (
            seed_rank.get(int(j["seed"]), len(seed_rank)),
            0 if j["variant"]["id"] == control_id else 1,
            var_rank.get(j["variant"]["id"], len(var_rank)),
        ),
    )


def compute_binary_hashes(binary_gz: Path) -> tuple[str, str]:
    """Compute (compressed_gz_sha256, uncompressed_binary_sha256) and verify valid non-empty gzip."""
    if not binary_gz.is_file():
        raise VocalRecheckValidationError(f"Pinned binary archive not found: {binary_gz}")
    if binary_gz.stat().st_size == 0:
        raise VocalRecheckValidationError(f"Pinned binary archive is empty: {binary_gz}")
    gz_sha = colab_ops.sha256_file(binary_gz)
    h_raw = hashlib.sha256()
    total_bytes = 0
    try:
        with gzip.open(binary_gz, "rb") as fh:
            while chunk := fh.read(1024 * 1024):
                h_raw.update(chunk)
                total_bytes += len(chunk)
    except (OSError, EOFError, gzip.BadGzipFile) as exc:
        raise VocalRecheckValidationError(f"Pinned binary archive is not a valid gzip file ({binary_gz}): {exc}") from exc
    if total_bytes == 0:
        raise VocalRecheckValidationError(f"Decompressed binary is empty: {binary_gz}")
    return gz_sha, h_raw.hexdigest()


def guard_against_pre_fix_binary(
    binary_gz: Path,
    binary_gz_sha256: str,
    pre_dir: Path | None,
    *,
    allow_same_binary: bool = False,
) -> dict[str, Any]:
    """Read-only check against sibling experiment_meta.json to block accidental reuse of pre-fix binary."""
    info: dict[str, Any] = {
        "pre_meta_path": None,
        "pre_binary_gz": None,
        "pre_binary_gz_sha256": None,
        "matches_pre_binary": False,
    }
    if pre_dir is None:
        return info
    meta_path = pre_dir.parent / "experiment_meta.json"
    if not meta_path.is_file():
        return info
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return info
    pre_bin_str = meta.get("binary_gz")
    info["pre_meta_path"] = str(meta_path.resolve())
    info["pre_binary_gz"] = pre_bin_str
    if not isinstance(pre_bin_str, str) or not pre_bin_str.strip():
        return info
    pre_bin_path = Path(pre_bin_str)
    same_path = _norm_path(binary_gz) == _norm_path(pre_bin_path)
    same_sha = False
    if pre_bin_path.is_file():
        try:
            pre_sha = colab_ops.sha256_file(pre_bin_path)
            info["pre_binary_gz_sha256"] = pre_sha
            same_sha = pre_sha == binary_gz_sha256
        except Exception:
            pass
    info["matches_pre_binary"] = bool(same_path or same_sha)
    if info["matches_pre_binary"] and not allow_same_binary:
        raise VocalRecheckValidationError(
            f"Refusing to run vocal recheck with the same binary as pre-fix experiment_meta.json "
            f"({pre_bin_str}, sha256={binary_gz_sha256}). Build/point to the corrected Linux binary "
            "or pass --allow-same-binary only for explicit diagnostics."
        )
    return info


def validate_recheck_trial_extras(
    report: dict[str, Any],
    *,
    allowed_variant_ids: set[str],
    allowed_seeds: set[int] | None = None,
) -> tuple[bool, str]:
    """Enforce vocal-recheck-specific protocol invariants beyond analyze.validate_trial_report."""
    vid = report.get("variant_id")
    if vid not in allowed_variant_ids:
        return False, f"foreign_variant: '{vid}' is not in vocal recheck cohort"
    surv = report.get("survivor") or {}
    tele = report.get("gpu_telemetry") or {}
    audit = report.get("audit") or {}
    realized = audit.get("realized") or {}

    seed = surv.get("seed")
    if allowed_seeds is not None and seed not in allowed_seeds:
        return False, f"unexpected_seed: seed={seed} not in expected vocal recheck seeds"
    if surv.get("ticks_requested") != TICKS_REQUIRED:
        return False, f"ticks_mismatch: ticks_requested={surv.get('ticks_requested')}, expected {TICKS_REQUIRED}"
    if tele.get("controlled_gpu_time_ns") != CONTROLLED_GPU_TIME_NS or tele.get("normal_gpu_timing") is not False:
        return False, (
            f"pressure_mismatch: controlled_gpu_time_ns={tele.get('controlled_gpu_time_ns')}, "
            f"normal_gpu_timing={tele.get('normal_gpu_timing')}"
        )

    rej = tele.get("total_rejected_actions")
    dec = tele.get("organism_decision_ticks")
    if not analyze._is_strict_int(rej) or rej < 0:
        return False, f"telemetry_violation: invalid total_rejected_actions={rej}"
    if not analyze._is_strict_int(dec) or dec <= 0:
        return False, f"telemetry_violation: invalid organism_decision_ticks={dec}"
    if rej > dec:
        return False, f"telemetry_violation: total_rejected_actions ({rej}) > organism_decision_ticks ({dec})"

    # Verify ATP accounting is active (ATP on).
    mean_debit = tele.get("mean_atp_debit")
    mean_before = tele.get("mean_atp_before")
    min_before = tele.get("min_atp_before")
    atp_nz = tele.get("atp_bucket_nonzero_count")
    if not analyze._is_finite_number(mean_debit) or float(mean_debit) <= 0.0:
        return False, f"atp_violation: mean_atp_debit={mean_debit} must be > 0 with ATP enabled"
    if not analyze._is_finite_number(mean_before) or float(mean_before) < 0.0:
        return False, f"atp_violation: invalid mean_atp_before={mean_before}"
    if not analyze._is_finite_number(min_before) or float(min_before) < 0.0:
        return False, f"atp_violation: invalid min_atp_before={min_before}"
    if not analyze._is_strict_int(atp_nz) or atp_nz < 0:
        return False, f"atp_violation: invalid atp_bucket_nonzero_count={atp_nz}"
    vnext_cfg = realized.get("vnext_config")
    if isinstance(vnext_cfg, dict) and vnext_cfg.get("gated_only_dendritic_atp") is not True:
        return False, f"atp_violation: vnext_config.gated_only_dendritic_atp={vnext_cfg.get('gated_only_dendritic_atp')}"

    return True, "ok"


def _expected_protocol_dict() -> dict[str, Any]:
    return {
        "ticks": TICKS_REQUIRED,
        "snapshot_ticks": list(SNAPSHOTS_18K),
        "controlled_gpu_time_ns": CONTROLLED_GPU_TIME_NS,
        "founders": FOUNDERS_REQUIRED,
        "adult_founders": False,
        "mutations_disabled": True,
        "natural_supplies": True,
        "atp_enabled": True,
    }


def _audit_post_dir_files(
    out_dir: Path,
    *,
    expected_tag: str,
    audit_by_id: dict[str, dict[str, Any]],
    allowed_variant_ids: set[str],
    allowed_seeds: set[int] | None = None,
) -> dict[str, Any]:
    """Strictly validate every non-underscore JSON file in out_dir. Fails closed on any anomaly."""
    if not out_dir.exists():
        return {"files_checked": 0, "issues": [], "valid_reports": []}
    issues: list[dict[str, Any]] = []
    valid_reports: list[tuple[Path, dict[str, Any]]] = []
    suffix = f"__{expected_tag}.json"
    json_files = sorted(f for f in out_dir.glob("*.json") if not f.name.startswith("_"))
    for f in json_files:
        if not f.name.endswith(suffix):
            issues.append({
                "file": str(f),
                "reason": f"mixed_or_foreign_filename_tag: expected suffix '{suffix}', got '{f.name}'",
            })
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append({"file": str(f), "reason": f"json_parse_error: {exc}"})
            continue
        ok, reason = analyze.validate_trial_report(
            data,
            expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
            expected_audit_by_id=audit_by_id,
            control_id=CONTROL_ID,
        )
        if not ok:
            issues.append({"file": str(f), "reason": reason})
            continue
        ok_extra, reason_extra = validate_recheck_trial_extras(
            data,
            allowed_variant_ids=allowed_variant_ids,
            allowed_seeds=allowed_seeds,
        )
        if not ok_extra:
            issues.append({"file": str(f), "reason": reason_extra})
            continue
        valid_reports.append((f, data))
    return {"files_checked": len(json_files), "issues": issues, "valid_reports": valid_reports}


def load_manifest(out_dir: Path) -> dict[str, Any]:
    manifest_path = out_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise VocalRecheckValidationError(
            f"Missing required {MANIFEST_FILENAME} in {out_dir}; refusing to analyze or resume unmanifested directory."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise VocalRecheckValidationError(f"Corrupt {MANIFEST_FILENAME} in {out_dir}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise VocalRecheckValidationError(
            f"Invalid manifest schema in {manifest_path}: {manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__}"
        )
    if manifest.get("checkpoint_sha256") != analyze.EXPECTED_R83_SHA256:
        raise VocalRecheckValidationError(
            f"Manifest checkpoint_sha256={manifest.get('checkpoint_sha256')} != expected {analyze.EXPECTED_R83_SHA256}"
        )
    for key in ("binary_gz_path", "binary_gz_sha256", "binary_uncompressed_sha256", "filename_tag", "remote_stage_name"):
        val = manifest.get(key)
        if not isinstance(val, str) or not val.strip():
            raise VocalRecheckValidationError(f"Manifest missing required pinned field '{key}': {manifest_path}")
    if manifest.get("filename_tag") != make_filename_tag(manifest["binary_gz_sha256"]):
        raise VocalRecheckValidationError(
            f"Manifest filename_tag={manifest.get('filename_tag')} does not match binary_gz_sha256={manifest['binary_gz_sha256']}"
        )
    if manifest.get("protocol") != _expected_protocol_dict():
        raise VocalRecheckValidationError(
            f"Manifest protocol mismatch in {manifest_path}: got {manifest.get('protocol')}, expected {_expected_protocol_dict()}"
        )
    return manifest


def verify_or_init_manifest(
    out_dir: Path,
    *,
    binary_gz: Path,
    binary_gz_sha256: str,
    binary_uncompressed_sha256: str,
    cohort: dict[str, Any],
    seeds: list[int],
    skip_alias: bool,
    pre_dir: Path | None,
    pre_binary_info: dict[str, Any] | None = None,
    session_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create or verify pinned `_recheck_manifest.json`, blocking stale resume or mixed outputs."""
    manifest_path = out_dir / MANIFEST_FILENAME
    tag = make_filename_tag(binary_gz_sha256)
    remote_stage_name = make_remote_stage_name(binary_gz_sha256)
    allowed_all = {CONTROL_ID} | set(cohort["all_vocal_ids"])

    if not manifest_path.exists():
        if out_dir.exists():
            stray = sorted(f.name for f in out_dir.glob("*.json") if not f.name.startswith("_"))
            if stray:
                raise VocalRecheckValidationError(
                    f"Output directory {out_dir} already contains {len(stray)} trial JSON file(s) "
                    f"(e.g. {stray[:3]}) without {MANIFEST_FILENAME}; refusing to mix or resume unmanifested outputs."
                )
        out_dir.mkdir(parents=True, exist_ok=True)
        now = utc_now_iso()
        manifest: dict[str, Any] = {
            "schema": MANIFEST_SCHEMA,
            "schema_version": 1,
            "created_utc": now,
            "updated_utc": now,
            "cohort_kind": "vocal_speech_fix_controlled_recheck",
            "distinct_from_main_stages": ["stage2b", "stage2c", "stage3"],
            "scope_note": SCOPE_NOTE,
            "binary_gz_path": str(binary_gz.resolve()),
            "binary_gz_sha256": binary_gz_sha256,
            "binary_uncompressed_sha256": binary_uncompressed_sha256,
            "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
            "audit_path": cohort["audit_path"],
            "audit_sha256": cohort["audit_sha256"],
            "pre_dir": str(pre_dir.resolve()) if pre_dir is not None else None,
            "pre_binary_reference": pre_binary_info or {},
            "filename_tag": tag,
            "remote_stage_name": remote_stage_name,
            "protocol": _expected_protocol_dict(),
            "selected_variant_ids": list(cohort["selected_variant_ids"]),
            "selected_seeds": list(seeds),
            "skip_alias": bool(skip_alias),
            "clamp_aliases": dict(cohort["clamp_aliases"]),
            "session_history": [session_record] if session_record else [],
        }
        colab_ops._atomic_write_json(manifest_path, manifest)
        return manifest

    manifest = load_manifest(out_dir)
    if manifest["binary_gz_sha256"] != binary_gz_sha256:
        raise VocalRecheckValidationError(
            f"Stale/mixed resume blocked: {manifest_path} is pinned to binary_gz_sha256="
            f"{manifest['binary_gz_sha256']}, but current binary has {binary_gz_sha256}. "
            "Use a new distinct output directory for a different binary."
        )
    if manifest["binary_uncompressed_sha256"] != binary_uncompressed_sha256:
        raise VocalRecheckValidationError(
            f"Stale/mixed resume blocked: uncompressed binary SHA-256 mismatch "
            f"({manifest['binary_uncompressed_sha256']} vs {binary_uncompressed_sha256})."
        )
    if manifest.get("audit_sha256") != cohort["audit_sha256"]:
        raise VocalRecheckValidationError(
            f"Stale/mixed resume blocked: variant_audit.json SHA-256 changed "
            f"({manifest.get('audit_sha256')} vs {cohort['audit_sha256']})."
        )

    audit_check = _audit_post_dir_files(
        out_dir,
        expected_tag=manifest["filename_tag"],
        audit_by_id=cohort["audit_by_id"],
        allowed_variant_ids=allowed_all,
    )
    if audit_check["issues"]:
        sample = audit_check["issues"][:5]
        raise VocalRecheckValidationError(
            f"Refusing to resume over {len(audit_check['issues'])} invalid/corrupt/mixed file(s) in {out_dir}: {sample}"
        )
    _, diag = analyze.load_trials_with_diagnostics([out_dir], expected_audit_by_id=cohort["audit_by_id"])
    if diag["key_conflict_count"] > 0:
        raise VocalRecheckValidationError(
            f"Refusing to resume over {diag['key_conflict_count']} conflicting duplicate(s) in {out_dir}."
        )

    # Record expanded seed/variant union (preserving original order) and session provenance.
    merged_seeds = list(manifest.get("selected_seeds", []))
    for s in seeds:
        if s not in merged_seeds:
            merged_seeds.append(s)
    merged_variants = list(manifest.get("selected_variant_ids", []))
    for vid in cohort["selected_variant_ids"]:
        if vid not in merged_variants:
            merged_variants.append(vid)
    manifest["selected_seeds"] = merged_seeds
    manifest["selected_variant_ids"] = merged_variants
    manifest["skip_alias"] = not any(alias in merged_variants for alias in cohort["clamp_aliases"])
    manifest["updated_utc"] = utc_now_iso()
    if session_record is not None:
        hist = list(manifest.get("session_history", []))
        hist.append(session_record)
        manifest["session_history"] = hist
    colab_ops._atomic_write_json(manifest_path, manifest)
    return manifest


def validate_session_state(state_file: Path, *, binary_gz: Path | None) -> tuple[dict[str, Any], Path]:
    """Validate an already-initialized separate Colab session state JSON."""
    if not state_file.is_file():
        raise VocalRecheckValidationError(
            f"Session state file not found: {state_file}. "
            "Initialize a separate GPU session first with colab_ops.py start-gpu --state <separate_state.json>."
        )
    try:
        info = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise VocalRecheckValidationError(f"Unreadable session state file {state_file}: {exc}") from exc
    if not isinstance(info, dict):
        raise VocalRecheckValidationError(f"Invalid session state JSON root in {state_file}")
    for req in ("session", "key", "checkpoint_sha256"):
        val = info.get(req)
        if not isinstance(val, str) or not val.strip():
            raise VocalRecheckValidationError(f"Session state {state_file} missing required field '{req}'")
    if info["checkpoint_sha256"] != analyze.EXPECTED_R83_SHA256:
        raise VocalRecheckValidationError(
            f"Session state checkpoint_sha256={info['checkpoint_sha256']} != expected {analyze.EXPECTED_R83_SHA256}"
        )

    state_bin_str = info.get("binary_gz")
    if binary_gz is None:
        if not isinstance(state_bin_str, str) or not state_bin_str.strip():
            raise VocalRecheckValidationError(
                "No --binary-gz provided and session state lacks 'binary_gz'; pass --binary-gz explicitly."
            )
        resolved_bin = Path(state_bin_str)
    else:
        resolved_bin = binary_gz
        if isinstance(state_bin_str, str) and state_bin_str.strip():
            state_bin_path = Path(state_bin_str)
            if _norm_path(state_bin_path) != _norm_path(resolved_bin):
                if state_bin_path.is_file() and resolved_bin.is_file():
                    if colab_ops.sha256_file(state_bin_path) != colab_ops.sha256_file(resolved_bin):
                        raise VocalRecheckValidationError(
                            f"Session state was initialized with binary_gz={state_bin_path}, whose SHA-256 "
                            f"does not match --binary-gz={resolved_bin}."
                        )
                else:
                    raise VocalRecheckValidationError(
                        f"Session state binary_gz ({state_bin_path}) differs from --binary-gz ({resolved_bin}) "
                        "and could not be verified equal by SHA-256."
                    )
    return info, resolved_bin


def verify_remote_session_artifacts(
    session_name: str,
    key_path: Path,
    *,
    expected_binary_uncompressed_sha256: str,
    expected_checkpoint_sha256: str,
    remote_stage_name: str,
) -> dict[str, Any]:
    """Verify remote binary SHA-256, checkpoint SHA-256, and that no other experiment is running on the VM."""
    cmd = (
        "bin_sha=$(sha256sum /content/work/r83_arch_experiment 2>/dev/null | awk '{print $1}'); "
        "ckpt_sha=$(sha256sum /dev/shm/r83.alife-checkpoint 2>/dev/null | awk '{print $1}'); "
        f"my_pid=$(cat /content/work/logs/{remote_stage_name}/driver.pid 2>/dev/null || echo 0); "
        "my_alive=0; if [ \"$my_pid\" -gt 0 ] && kill -0 \"$my_pid\" 2>/dev/null; then my_alive=1; fi; "
        "active_procs=$(pgrep -fc '/content/work/r83_arch_experiment' 2>/dev/null || echo 0); "
        "echo \"BIN_SHA256=$bin_sha\"; "
        "echo \"CKPT_SHA256=$ckpt_sha\"; "
        "echo \"MY_STAGE_ALIVE=$my_alive\"; "
        "echo \"ACTIVE_PROCS=$active_procs\""
    )
    res = colab_ops.run_ssh(session_name, key_path, cmd, capture=True, retries=3, timeout=60)
    kv: dict[str, str] = {}
    for line in res.stdout.decode("utf-8", errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

    remote_bin_sha = kv.get("BIN_SHA256", "")
    remote_ckpt_sha = kv.get("CKPT_SHA256", "")
    my_stage_alive = kv.get("MY_STAGE_ALIVE") == "1"
    active_procs = int(kv.get("ACTIVE_PROCS", "0") or 0)

    if remote_bin_sha != expected_binary_uncompressed_sha256:
        raise VocalRecheckValidationError(
            f"Remote binary SHA-256 mismatch on {session_name}: got {remote_bin_sha or '<missing>'}, "
            f"expected {expected_binary_uncompressed_sha256}. Refusing to run against stale/wrong binary."
        )
    if remote_ckpt_sha != expected_checkpoint_sha256:
        raise VocalRecheckValidationError(
            f"Remote checkpoint SHA-256 mismatch on {session_name}: got {remote_ckpt_sha or '<missing>'}, "
            f"expected {expected_checkpoint_sha256}. R83 checkpoint must remain unmodified."
        )
    if (not my_stage_alive) and active_procs > 0:
        raise VocalRecheckValidationError(
            f"Session {session_name} already has {active_procs} active r83_arch_experiment process(es) "
            f"outside stage '{remote_stage_name}'; refusing to interfere with another running experiment."
        )
    return {
        "remote_binary_sha256": remote_bin_sha,
        "remote_checkpoint_sha256": remote_ckpt_sha,
        "my_stage_alive": my_stage_alive,
        "active_procs": active_procs,
    }


def extract_vocal_trial_record(report: dict[str, Any], *, source_file: str) -> dict[str, Any]:
    """Augment analyze.extract_trial_metrics with rejected-decision, extinction, and deterministic signature."""
    rec = analyze.extract_trial_metrics(report, source_file=source_file)
    tele = report["gpu_telemetry"]
    surv = report["survivor"]
    rej = int(tele["total_rejected_actions"])
    dec = int(tele["organism_decision_ticks"])
    rec["total_rejected_actions"] = float(rej)
    rec["organism_decision_ticks"] = float(dec)
    rec["rejected_decision_rate"] = float(rej) / float(dec)
    rec["extinct"] = 1.0 if surv.get("extinct_at_tick") is not None else 0.0
    rec["factorized_motor_channels"] = parse_motor_channels(
        ((report.get("audit") or {}).get("realized") or {}).get("factorized_motor_channels")
    )
    rec["_signature"] = analyze.deterministic_outcome_signature(report)
    return rec


def _load_post_cohort_strict(
    post_dir: Path,
    *,
    cohort: dict[str, Any],
    seeds: list[int],
    expected_variant_ids: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    manifest = load_manifest(post_dir)
    if manifest.get("audit_sha256") and manifest["audit_sha256"] != cohort["audit_sha256"]:
        raise VocalRecheckValidationError(
            f"Audit hash mismatch: manifest in {post_dir} pinned audit_sha256={manifest['audit_sha256']}, "
            f"but supplied variant_audit.json has {cohort['audit_sha256']}."
        )
    allowed_all = {CONTROL_ID} | set(cohort["all_vocal_ids"])
    file_audit = _audit_post_dir_files(
        post_dir,
        expected_tag=manifest["filename_tag"],
        audit_by_id=cohort["audit_by_id"],
        allowed_variant_ids=allowed_all,
        allowed_seeds=set(STAGE2A_SEEDS),
    )
    if file_audit["issues"]:
        raise VocalRecheckValidationError(
            f"Post directory {post_dir} failed strict file validation ({len(file_audit['issues'])} issue(s)): "
            f"{file_audit['issues'][:5]}"
        )

    rows, diag = analyze.load_trials_with_diagnostics(
        [post_dir],
        expected_audit_by_id=cohort["audit_by_id"],
        control_id=CONTROL_ID,
    )
    cov = analyze.validate_stage_coverage(
        [post_dir],
        expected_variant_ids=expected_variant_ids,
        expected_seeds=seeds,
        expected_ticks=TICKS_REQUIRED,
        expected_controlled_gpu_time_ns=CONTROLLED_GPU_TIME_NS,
        control_id=CONTROL_ID,
        expected_audit_by_id=cohort["audit_by_id"],
    )
    if not cov["complete"]:
        raise VocalRecheckValidationError(
            f"Post directory {post_dir} failed strict completeness/integrity check: {json.dumps(cov, indent=2)}"
        )

    # Map source_file -> enriched record so exact duplicate deduplication matches load_trials_with_diagnostics.
    report_by_file = {str(p): data for p, data in file_audit["valid_reports"]}
    enriched: list[dict[str, Any]] = []
    for r in rows:
        sf = r["source_file"]
        if sf not in report_by_file:
            raise VocalRecheckValidationError(f"Internal inconsistency: loaded file missing from audited set: {sf}")
        enriched.append(extract_vocal_trial_record(report_by_file[sf], source_file=sf))

    return manifest, enriched, diag, cov


def _load_pre_cohort_strict(
    pre_dir: Path,
    *,
    cohort: dict[str, Any],
    seeds: list[int],
    expected_variant_ids: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read-only strict loader for pre-fix archived trials matching expected_variant_ids and seeds.

    Allows unrelated non-target variants in a shared Stage 2A archive (never writes to pre_dir),
    while failing closed on ANY corrupt, invalid, errored, partial, failed-birth, conflicting,
    missing, or unpaired trial belonging to our target variants + control.
    """
    if not pre_dir.is_dir():
        raise VocalRecheckValidationError(f"Pre-fix directory not found: {pre_dir}")
    target_set = set(expected_variant_ids)
    seed_set = set(seeds)
    audit_by_id = cohort["audit_by_id"]
    known_variant_prefixes = tuple(f"{vid}__" for vid in audit_by_id)
    target_prefixes = tuple(f"{vid}__" for vid in target_set)

    issues: list[dict[str, Any]] = []
    key_conflicts: list[dict[str, Any]] = []
    seen_by_slot: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    records: list[dict[str, Any]] = []
    files_scanned = 0
    target_files_scanned = 0

    for f in sorted(pre_dir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        files_scanned += 1
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            # Fail closed if this unparseable file targets our cohort OR does not belong to another known variant.
            if f.name.startswith(target_prefixes) or not f.name.startswith(known_variant_prefixes):
                issues.append({"file": str(f), "reason": f"json_parse_error: {exc}"})
            continue
        if not isinstance(data, dict):
            if f.name.startswith(target_prefixes) or not f.name.startswith(known_variant_prefixes):
                issues.append({"file": str(f), "reason": "non_object_json"})
            continue

        vid = data.get("variant_id")
        if vid not in target_set:
            continue
        surv = data.get("survivor") if isinstance(data.get("survivor"), dict) else {}
        if surv.get("seed") not in seed_set:
            continue
        target_files_scanned += 1

        ok, reason = analyze.validate_trial_report(
            data,
            expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
            expected_audit_by_id=audit_by_id,
            control_id=CONTROL_ID,
        )
        if not ok:
            issues.append({"file": str(f), "variant_id": vid, "seed": surv.get("seed"), "reason": reason})
            continue
        ok_extra, reason_extra = validate_recheck_trial_extras(
            data,
            allowed_variant_ids=target_set,
            allowed_seeds=seed_set,
        )
        if not ok_extra:
            issues.append({"file": str(f), "variant_id": vid, "seed": surv.get("seed"), "reason": reason_extra})
            continue

        rec = extract_vocal_trial_record(data, source_file=str(f))
        slot = analyze.trial_slot_key(data)
        sig = rec["_signature"]
        if slot in seen_by_slot:
            prev_rec, prev_sig = seen_by_slot[slot]
            if not analyze._values_match_float_tol(prev_sig, sig, tol=1e-6):
                diff_fields = sorted(
                    k for k in set(prev_sig) | set(sig)
                    if not analyze._values_match_float_tol(prev_sig.get(k), sig.get(k), tol=1e-6)
                )
                key_conflicts.append({
                    "file": str(f),
                    "first_file": prev_rec["source_file"],
                    "variant_id": vid,
                    "seed": rec["seed"],
                    "adapter_name": rec["adapter_name"],
                    "diff_fields": diff_fields,
                })
            continue
        seen_by_slot[slot] = (rec, sig)
        records.append(rec)

    if issues or key_conflicts:
        raise VocalRecheckValidationError(
            f"Pre-fix directory {pre_dir} failed strict target validation "
            f"(issues={len(issues)}, key_conflicts={len(key_conflicts)}): "
            f"issues={issues[:5]}, conflicts={key_conflicts[:5]}"
        )

    # Verify complete within-device coverage in pre_dir for all requested (variant, seed) pairs.
    ctrl_devs: dict[int, set[str]] = defaultdict(set)
    var_devs: dict[tuple[str, int], set[str]] = defaultdict(set)
    for r in records:
        if r["variant_id"] == CONTROL_ID:
            ctrl_devs[r["seed"]].add(r["adapter_name"])
        else:
            var_devs[(r["variant_id"], r["seed"])].add(r["adapter_name"])

    missing_controls = [s for s in seeds if not ctrl_devs.get(s)]
    missing_pairs: list[list[Any]] = []
    unpaired_pairs: list[list[Any]] = []
    for vid in expected_variant_ids:
        if vid == CONTROL_ID:
            continue
        for s in seeds:
            vds = var_devs.get((vid, s), set())
            cds = ctrl_devs.get(s, set())
            if vds & cds:
                continue
            elif vds:
                unpaired_pairs.append([vid, s])
            else:
                missing_pairs.append([vid, s])

    pre_cov = {
        "complete": (not missing_controls and not missing_pairs and not unpaired_pairs),
        "files_scanned": files_scanned,
        "target_files_scanned": target_files_scanned,
        "target_valid_records": len(records),
        "missing_control_seeds": missing_controls,
        "missing_pair_count": len(missing_pairs),
        "missing_pairs_sample": missing_pairs[:20],
        "unpaired_pair_count": len(unpaired_pairs),
        "unpaired_pairs_sample": unpaired_pairs[:20],
    }
    if not pre_cov["complete"]:
        raise VocalRecheckValidationError(
            f"Pre-fix directory {pre_dir} has incomplete or unpaired target coverage for seeds={seeds}: "
            f"{json.dumps(pre_cov, indent=2)}"
        )
    return records, pre_cov


def _signature_diffs(
    sig_a: dict[str, Any],
    sig_b: dict[str, Any],
    *,
    ignore_keys: set[str] | None = None,
    tol: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Compare two deterministic_outcome_signature dicts (which already exclude elapsed & hardware)."""
    ignored = ignore_keys or set()
    keys = sorted((set(sig_a.keys()) | set(sig_b.keys())) - ignored)
    diff_fields = [k for k in keys if not analyze._values_match_float_tol(sig_a.get(k), sig_b.get(k), tol=tol)]
    return (len(diff_fields) == 0), diff_fields


def _index_by_variant_seed(records: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, dict[str, Any]]]:
    idx: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        idx[(r["variant_id"], int(r["seed"]))][r["adapter_name"]] = r
    return idx


def _select_matched_row(
    by_adapter: dict[str, dict[str, Any]],
    preferred_adapter: str | None = None,
) -> dict[str, Any]:
    if preferred_adapter and preferred_adapter in by_adapter:
        return by_adapter[preferred_adapter]
    return by_adapter[sorted(by_adapter.keys())[0]]


def _compact_trial_snapshot(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "adapter_name": r["adapter_name"],
        "total_rejected_actions": int(round(r["total_rejected_actions"])),
        "organism_decision_ticks": int(round(r["organism_decision_ticks"])),
        "rejected_decision_rate": round(r["rejected_decision_rate"], 6),
        "meals_eaten": int(round(r["meals_eaten"])),
        "starvation_deaths": int(round(r["starvation_deaths"])),
        "extinct": bool(r["extinct"] > 0.5),
        "extinct_at_tick": r["extinct_at_tick"],
        "graduation_passed": bool(r["graduation_passed"] > 0.5),
        "gen2_born": int(round(r["gen2_born"])),
        "gen3_born": int(round(r["gen3_born"])),
        "alive_at_end": int(round(r["alive_at_end"])),
    }


def _summarize_group_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    tot_rej = sum(int(round(r["total_rejected_actions"])) for r in rows)
    tot_dec = sum(int(round(r["organism_decision_ticks"])) for r in rows)
    rates = [r["rejected_decision_rate"] for r in rows]
    extinct_ticks = [r["extinct_at_tick"] for r in rows if r["extinct_at_tick"] is not None]
    return {
        "n_seeds": n,
        "rejected_decisions": {
            "total_rejected_actions": tot_rej,
            "total_organism_decision_ticks": tot_dec,
            "pooled_rate": round(tot_rej / tot_dec, 6) if tot_dec > 0 else 0.0,
            "mean_rate": round(sum(rates) / n, 6),
            "min_rate": round(min(rates), 6),
            "max_rate": round(max(rates), 6),
        },
        "meals_mean": round(sum(r["meals_eaten"] for r in rows) / n, 3),
        "meals_total": int(round(sum(r["meals_eaten"] for r in rows))),
        "starvation_mean": round(sum(r["starvation_deaths"] for r in rows) / n, 3),
        "starvation_total": int(round(sum(r["starvation_deaths"] for r in rows))),
        "extinct_count": int(round(sum(r["extinct"] for r in rows))),
        "extinct_rate": round(sum(r["extinct"] for r in rows) / n, 4),
        "extinct_at_ticks": extinct_ticks,
        "graduation_passes": int(round(sum(r["graduation_passed"] for r in rows))),
        "graduation_rate": round(sum(r["graduation_passed"] for r in rows) / n, 4),
        "gen2_mean": round(sum(r["gen2_born"] for r in rows) / n, 3),
        "gen2_total": int(round(sum(r["gen2_born"] for r in rows))),
        "gen3_mean": round(sum(r["gen3_born"] for r in rows) / n, 3),
        "gen3_total": int(round(sum(r["gen3_born"] for r in rows))),
        "alive_mean": round(sum(r["alive_at_end"] for r in rows) / n, 3),
        "alive_total": int(round(sum(r["alive_at_end"] for r in rows))),
    }


def _summarize_paired_core(
    a_rows: list[dict[str, Any]],
    b_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in CORE_RECHECK_METRICS:
        a_vals = [float(r[m]) for r in a_rows]
        b_vals = [float(r[m]) for r in b_rows]
        diffs = [a - b for a, b in zip(a_vals, b_vals)]
        stat = analyze.summarize_paired_metric(
            a_vals,
            b_vals,
            higher_is_better=(m not in LOWER_IS_BETTER_RECHECK),
        )
        stat["min_diff"] = round(min(diffs), 6)
        stat["max_diff"] = round(max(diffs), 6)
        stat["a_total"] = round(sum(a_vals), 4)
        stat["b_total"] = round(sum(b_vals), 4)
        stat["delta_total"] = round(sum(diffs), 4)
        out[m] = stat
    a_rej = sum(r["total_rejected_actions"] for r in a_rows)
    a_dec = sum(r["organism_decision_ticks"] for r in a_rows)
    b_rej = sum(r["total_rejected_actions"] for r in b_rows)
    b_dec = sum(r["organism_decision_ticks"] for r in b_rows)
    out["pooled_rejected_rate"] = {
        "a_rate": round(a_rej / a_dec, 6) if a_dec > 0 else 0.0,
        "b_rate": round(b_rej / b_dec, 6) if b_dec > 0 else 0.0,
        "delta": round((a_rej / a_dec) - (b_rej / b_dec), 6) if (a_dec > 0 and b_dec > 0) else 0.0,
    }
    return out


def analyze_vocal_recheck(
    post_dir: Path,
    pre_dir: Path,
    *,
    audit_path: Path | None = None,
    seeds: list[int] | None = None,
    skip_alias: bool | None = None,
    require_same_adapter_pre_post: bool = False,
    out_json: Path | None = None,
    out_md: Path | None = None,
    fail_on_blocking: bool = False,
) -> dict[str, Any]:
    """Run strict offline verification and paired descriptive analysis on pre vs post vocal recheck."""
    eff_audit = audit_path if audit_path is not None else default_audit_path()
    validate_isolation_paths(out_dir=post_dir, pre_dir=pre_dir)

    manifest_preview = load_manifest(post_dir)
    eff_skip_alias = bool(manifest_preview.get("skip_alias", False)) if skip_alias is None else bool(skip_alias)
    if skip_alias is False and manifest_preview.get("skip_alias") is True:
        # Caller explicitly asked to include alias even though manifest recorded skip_alias=True;
        # coverage check below will naturally fail closed if alias files are absent.
        pass
    eff_seeds = (
        parse_seeds_arg(seeds)
        if seeds is not None
        else parse_seeds_arg(manifest_preview.get("selected_seeds"))
    )

    cohort = discover_vocal_cohort(eff_audit, skip_alias=eff_skip_alias)
    expected_variant_ids = cohort["selected_variant_ids"]

    manifest, post_records, post_diag, post_cov = _load_post_cohort_strict(
        post_dir,
        cohort=cohort,
        seeds=eff_seeds,
        expected_variant_ids=expected_variant_ids,
    )
    pre_records, pre_cov = _load_pre_cohort_strict(
        pre_dir,
        cohort=cohort,
        seeds=eff_seeds,
        expected_variant_ids=expected_variant_ids,
    )

    # Full post-fix paired cohort via existing analyze.analyze_paired_cohort (strict within-device).
    post_rows_for_analyze = [{k: v for k, v in r.items() if not k.startswith("_")} for r in post_records]
    post_paired_cohort = analyze.analyze_paired_cohort(
        post_rows_for_analyze,
        diagnostics=post_diag,
        control_id=CONTROL_ID,
        expected_ticks=TICKS_REQUIRED,
        expected_controlled_gpu_time_ns=CONTROLLED_GPU_TIME_NS,
        require_within_device=True,
        seed_subset=set(eff_seeds),
        fail_on_key_conflicts=True,
    )

    post_idx = _index_by_variant_seed(post_records)
    pre_idx = _index_by_variant_seed(pre_records)

    blocking_issues: list[dict[str, Any]] = []

    # 1. Non-vocal baseline check on observed trials (control_r83 must NOT have Vocal channel).
    ctrl_channels_observed: set[tuple[str, ...]] = set()
    for s in eff_seeds:
        for r in list(post_idx[(CONTROL_ID, s)].values()) + list(pre_idx[(CONTROL_ID, s)].values()):
            ctrl_channels_observed.add(tuple(r["factorized_motor_channels"]))
    non_vocal_ok = all("Vocal" not in ch for ch in ctrl_channels_observed) and cohort["non_vocal_baseline_check"]["passed"]
    non_vocal_baseline_check = {
        "control_id": CONTROL_ID,
        "observed_motor_channels": [list(ch) for ch in sorted(ctrl_channels_observed)],
        "has_vocal_channel": any("Vocal" in ch for ch in ctrl_channels_observed),
        "passed": non_vocal_ok,
        "blocking": not non_vocal_ok,
    }
    if not non_vocal_ok:
        blocking_issues.append({
            "kind": "non_vocal_baseline_violation",
            "message": f"Control '{CONTROL_ID}' unexpectedly includes Vocal motor channel.",
            "details": non_vocal_baseline_check,
        })

    # 2. Control pre-vs-post biological outcome identity check (excluding elapsed & hardware).
    control_per_seed: list[dict[str, Any]] = []
    control_all_match = True
    control_all_exact = True
    pre_ctrl_rows: list[dict[str, Any]] = []
    post_ctrl_rows: list[dict[str, Any]] = []

    for s in eff_seeds:
        post_ctrl_map = post_idx[(CONTROL_ID, s)]
        pre_ctrl_map = pre_idx[(CONTROL_ID, s)]

        # Check within-cohort multi-adapter agreement first (if multiple devices exist on a seed).
        post_adapters = sorted(post_ctrl_map.keys())
        pre_adapters = sorted(pre_ctrl_map.keys())
        post_ctrl = post_ctrl_map[post_adapters[0]]
        for extra_dev in post_adapters[1:]:
            ok_dev, diffs_dev = _signature_diffs(post_ctrl["_signature"], post_ctrl_map[extra_dev]["_signature"])
            if not ok_dev:
                control_all_match = False
                blocking_issues.append({
                    "kind": "control_post_cross_device_mismatch",
                    "seed": s,
                    "adapters": [post_adapters[0], extra_dev],
                    "diff_fields": diffs_dev,
                })

        pre_ctrl = _select_matched_row(pre_ctrl_map, preferred_adapter=post_ctrl["adapter_name"])
        for extra_dev in pre_adapters:
            if extra_dev == pre_ctrl["adapter_name"]:
                continue
            ok_dev, diffs_dev = _signature_diffs(pre_ctrl["_signature"], pre_ctrl_map[extra_dev]["_signature"])
            if not ok_dev:
                control_all_match = False
                blocking_issues.append({
                    "kind": "control_pre_cross_device_mismatch",
                    "seed": s,
                    "adapters": [pre_ctrl["adapter_name"], extra_dev],
                    "diff_fields": diffs_dev,
                })

        ok_ctrl, diff_fields = _signature_diffs(pre_ctrl["_signature"], post_ctrl["_signature"], tol=1e-6)
        exact_match = pre_ctrl["_signature"] == post_ctrl["_signature"]
        if not ok_ctrl:
            control_all_match = False
        if not exact_match:
            control_all_exact = False

        rec_ctrl = {
            "seed": s,
            "pre_adapter": pre_ctrl["adapter_name"],
            "post_adapter": post_ctrl["adapter_name"],
            "same_adapter": pre_ctrl["adapter_name"] == post_ctrl["adapter_name"],
            "biological_outcomes_match": ok_ctrl,
            "exact_signature_match": exact_match,
            "diff_fields": diff_fields,
            "pre": _compact_trial_snapshot(pre_ctrl),
            "post": _compact_trial_snapshot(post_ctrl),
        }
        control_per_seed.append(rec_ctrl)
        pre_ctrl_rows.append(pre_ctrl)
        post_ctrl_rows.append(post_ctrl)

        if not ok_ctrl:
            blocking_issues.append({
                "kind": "control_pre_post_mismatch",
                "seed": s,
                "pre_adapter": pre_ctrl["adapter_name"],
                "post_adapter": post_ctrl["adapter_name"],
                "diff_fields": diff_fields,
                "pre": rec_ctrl["pre"],
                "post": rec_ctrl["post"],
                "message": (
                    f"BLOCKING: control_r83 seed {s} biological outcomes diverged between pre and post "
                    f"(excluding elapsed & hardware): diff_fields={diff_fields}"
                ),
            })

    control_identity_check = {
        "passed": control_all_match,
        "blocking": not control_all_match,
        "n_seeds_checked": len(eff_seeds),
        "all_exact_match": control_all_exact,
        "excluded_fields": ["survivor.elapsed_seconds", "gpu_telemetry.ticks_per_second", "survivor.hardware", "paths"],
        "per_seed": control_per_seed,
    }

    # 3. Clamp alias equivalence checks (post and pre).
    alias_post_checks: list[dict[str, Any]] = []
    alias_pre_checks: list[dict[str, Any]] = []
    alias_ok = True
    if cohort["included_clamp_aliases"]:
        for alias_id, canon_id in sorted(cohort["included_clamp_aliases"].items()):
            for label, idx_map, out_list in [
                ("post", post_idx, alias_post_checks),
                ("pre", pre_idx, alias_pre_checks),
            ]:
                per_seed_alias = []
                all_match = True
                for s in eff_seeds:
                    a_row = _select_matched_row(idx_map[(alias_id, s)])
                    c_row = _select_matched_row(idx_map[(canon_id, s)], preferred_adapter=a_row["adapter_name"])
                    ph_match = a_row.get("phenotype_hash") == c_row.get("phenotype_hash")
                    sig_match, diffs = _signature_diffs(
                        a_row["_signature"],
                        c_row["_signature"],
                        ignore_keys={"variant_id", "edits", "audit_status"},
                        tol=1e-6,
                    )
                    seed_ok = ph_match and sig_match
                    if not seed_ok:
                        all_match = False
                        alias_ok = False
                        blocking_issues.append({
                            "kind": f"alias_equivalence_mismatch_{label}",
                            "alias_variant_id": alias_id,
                            "canonical_variant_id": canon_id,
                            "seed": s,
                            "phenotype_hash_match": ph_match,
                            "diff_fields": diffs,
                            "message": (
                                f"BLOCKING: clamp alias '{alias_id}' diverged from canonical '{canon_id}' "
                                f"in {label} on seed {s}: diff_fields={diffs}"
                            ),
                        })
                    per_seed_alias.append({
                        "seed": s,
                        "alias_adapter": a_row["adapter_name"],
                        "canonical_adapter": c_row["adapter_name"],
                        "phenotype_hash_match": ph_match,
                        "outcomes_match": sig_match,
                        "diff_fields": diffs,
                    })
                out_list.append({
                    "cohort": label,
                    "alias_variant_id": alias_id,
                    "canonical_variant_id": canon_id,
                    "n_seeds": len(eff_seeds),
                    "all_matched": all_match,
                    "excluded_from_independent_aggregate": True,
                    "per_seed": per_seed_alias,
                })
        alias_status = "checked"
    else:
        alias_status = "skipped_by_request"

    alias_equivalence_checks = {
        "status": alias_status,
        "passed": alias_ok,
        "blocking": not alias_ok,
        "included_aliases": dict(cohort["included_clamp_aliases"]),
        "skipped_aliases": dict(cohort["skipped_clamp_aliases"]),
        "post_checks": alias_post_checks,
        "pre_checks": alias_pre_checks,
    }

    # 4. Per-setting paired descriptive stats (post-vs-pre AND post-vs-post-control AND pre-vs-pre-control).
    per_setting: dict[str, Any] = {}
    cross_adapter_pre_post_pairs: list[dict[str, Any]] = []

    for spec in cohort["selected_vocal_specs"]:
        vid = spec["id"]
        is_alias = vid in cohort["clamp_aliases"]
        canon_id = cohort["clamp_aliases"].get(vid)

        v_post_rows: list[dict[str, Any]] = []
        c_post_rows: list[dict[str, Any]] = []
        v_pre_rows: list[dict[str, Any]] = []
        c_pre_rows: list[dict[str, Any]] = []
        per_seed_rows: list[dict[str, Any]] = []

        for s in eff_seeds:
            # Post: strictly within-device pair with post control_r83
            post_v_map = post_idx[(vid, s)]
            post_c_map = post_idx[(CONTROL_ID, s)]
            shared_post_devs = sorted(set(post_v_map.keys()) & set(post_c_map.keys()))
            if not shared_post_devs:
                raise VocalRecheckValidationError(
                    f"Post variant '{vid}' seed {s} has no within-device matched control_r83."
                )
            post_dev = shared_post_devs[0]
            pv = post_v_map[post_dev]
            pc = post_c_map[post_dev]

            # Pre: strictly within-device pair with pre control_r83; prefer same adapter as post if present
            pre_v_map = pre_idx[(vid, s)]
            pre_c_map = pre_idx[(CONTROL_ID, s)]
            shared_pre_devs = sorted(set(pre_v_map.keys()) & set(pre_c_map.keys()))
            if not shared_pre_devs:
                raise VocalRecheckValidationError(
                    f"Pre variant '{vid}' seed {s} has no within-device matched control_r83."
                )
            pre_dev = post_dev if post_dev in shared_pre_devs else shared_pre_devs[0]
            rv = pre_v_map[pre_dev]
            rc = pre_c_map[pre_dev]

            same_adapter = pre_dev == post_dev
            if not same_adapter:
                cross_adapter_pre_post_pairs.append({
                    "variant_id": vid,
                    "seed": s,
                    "pre_adapter": pre_dev,
                    "post_adapter": post_dev,
                })

            v_post_rows.append(pv)
            c_post_rows.append(pc)
            v_pre_rows.append(rv)
            c_pre_rows.append(rc)

            per_seed_rows.append({
                "seed": s,
                "pre_adapter": pre_dev,
                "post_adapter": post_dev,
                "same_adapter": same_adapter,
                "pre": _compact_trial_snapshot(rv),
                "post": _compact_trial_snapshot(pv),
                "post_control": _compact_trial_snapshot(pc),
                "delta_post_minus_pre": {
                    "rejected_decision_rate": round(pv["rejected_decision_rate"] - rv["rejected_decision_rate"], 6),
                    "total_rejected_actions": int(round(pv["total_rejected_actions"] - rv["total_rejected_actions"])),
                    "organism_decision_ticks": int(round(pv["organism_decision_ticks"] - rv["organism_decision_ticks"])),
                    "meals_eaten": int(round(pv["meals_eaten"] - rv["meals_eaten"])),
                    "starvation_deaths": int(round(pv["starvation_deaths"] - rv["starvation_deaths"])),
                    "extinct": int(round(pv["extinct"] - rv["extinct"])),
                    "graduation_passed": int(round(pv["graduation_passed"] - rv["graduation_passed"])),
                    "gen2_born": int(round(pv["gen2_born"] - rv["gen2_born"])),
                    "gen3_born": int(round(pv["gen3_born"] - rv["gen3_born"])),
                    "alive_at_end": int(round(pv["alive_at_end"] - rv["alive_at_end"])),
                },
                "delta_post_minus_post_control": {
                    "rejected_decision_rate": round(pv["rejected_decision_rate"] - pc["rejected_decision_rate"], 6),
                    "total_rejected_actions": int(round(pv["total_rejected_actions"] - pc["total_rejected_actions"])),
                    "organism_decision_ticks": int(round(pv["organism_decision_ticks"] - pc["organism_decision_ticks"])),
                    "meals_eaten": int(round(pv["meals_eaten"] - pc["meals_eaten"])),
                    "starvation_deaths": int(round(pv["starvation_deaths"] - pc["starvation_deaths"])),
                    "extinct": int(round(pv["extinct"] - pc["extinct"])),
                    "graduation_passed": int(round(pv["graduation_passed"] - pc["graduation_passed"])),
                    "gen2_born": int(round(pv["gen2_born"] - pc["gen2_born"])),
                    "gen3_born": int(round(pv["gen3_born"] - pc["gen3_born"])),
                    "alive_at_end": int(round(pv["alive_at_end"] - pc["alive_at_end"])),
                },
            })

        per_setting[vid] = {
            "variant_id": vid,
            "domain": spec["domain"],
            "group": spec["group"],
            "edits": spec["edits"],
            "factorized_motor_channels": cohort["channels_by_id"][vid],
            "audit_status": cohort["audit_by_id"][vid].get("status"),
            "phenotype_hash": (cohort["audit_by_id"][vid].get("realized") or {}).get("phenotype_hash"),
            "is_phenotype_duplicate": is_alias,
            "phenotype_canonical_id": canon_id,
            "counted_as_independent_evidence": not is_alias,
            "n_seeds": len(eff_seeds),
            "seeds": list(eff_seeds),
            "pre_adapters": sorted({r["adapter_name"] for r in v_pre_rows}),
            "post_adapters": sorted({r["adapter_name"] for r in v_post_rows}),
            "all_same_adapter_pre_post": all(row["same_adapter"] for row in per_seed_rows),
            "pre_summary": _summarize_group_rows(v_pre_rows),
            "post_summary": _summarize_group_rows(v_post_rows),
            "post_minus_pre": _summarize_paired_core(v_post_rows, v_pre_rows),
            "post_minus_post_control": _summarize_paired_core(v_post_rows, c_post_rows),
            "pre_minus_pre_control": _summarize_paired_core(v_pre_rows, c_pre_rows),
            "per_seed": per_seed_rows,
        }

    if require_same_adapter_pre_post and cross_adapter_pre_post_pairs:
        blocking_issues.append({
            "kind": "pre_post_adapter_mismatch",
            "count": len(cross_adapter_pre_post_pairs),
            "pairs": cross_adapter_pre_post_pairs[:20],
            "message": (
                f"BLOCKING: --require-same-adapter-pre-post set, but {len(cross_adapter_pre_post_pairs)} "
                "pre-vs-post pair(s) used differing GPU adapters."
            ),
        })

    # Compact aggregate across independent vocal variants (never double-counting clamp alias!).
    indep_vids = [vid for vid, entry in per_setting.items() if entry["counted_as_independent_evidence"]]
    def _agg_stat(fn) -> dict[str, Any]:
        vals = [float(fn(per_setting[v])) for v in indep_vids]
        if not vals:
            return {"n_independent_settings": 0}
        sv = sorted(vals)
        mid = len(sv) // 2
        med = sv[mid] if len(sv) % 2 == 1 else 0.5 * (sv[mid - 1] + sv[mid])
        return {
            "n_independent_settings": len(vals),
            "mean": round(sum(vals) / len(vals), 4),
            "median": round(med, 4),
            "min": round(sv[0], 4),
            "max": round(sv[-1], 4),
        }

    aggregate_independent_vocal = {
        "independent_variant_ids": indep_vids,
        "excluded_alias_ids": [vid for vid, e in per_setting.items() if not e["counted_as_independent_evidence"]],
        "pre_pooled_rejected_rate": _agg_stat(lambda e: e["pre_summary"]["rejected_decisions"]["pooled_rate"]),
        "post_pooled_rejected_rate": _agg_stat(lambda e: e["post_summary"]["rejected_decisions"]["pooled_rate"]),
        "delta_rejected_decision_rate": _agg_stat(lambda e: e["post_minus_pre"]["rejected_decision_rate"]["mean_diff"]),
        "delta_meals_eaten": _agg_stat(lambda e: e["post_minus_pre"]["meals_eaten"]["mean_diff"]),
        "delta_starvation_deaths": _agg_stat(lambda e: e["post_minus_pre"]["starvation_deaths"]["mean_diff"]),
        "pre_total_extinctions": sum(per_setting[v]["pre_summary"]["extinct_count"] for v in indep_vids),
        "post_total_extinctions": sum(per_setting[v]["post_summary"]["extinct_count"] for v in indep_vids),
        "pre_total_graduations": sum(per_setting[v]["pre_summary"]["graduation_passes"] for v in indep_vids),
        "post_total_graduations": sum(per_setting[v]["post_summary"]["graduation_passes"] for v in indep_vids),
        "delta_gen2_born": _agg_stat(lambda e: e["post_minus_pre"]["gen2_born"]["mean_diff"]),
        "delta_gen3_born": _agg_stat(lambda e: e["post_minus_pre"]["gen3_born"]["mean_diff"]),
        "delta_alive_at_end": _agg_stat(lambda e: e["post_minus_pre"]["alive_at_end"]["mean_diff"]),
    }

    passed = len(blocking_issues) == 0
    result: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "schema_version": 1,
        "generated_utc": utc_now_iso(),
        "cohort_kind": "vocal_speech_fix_controlled_recheck",
        "distinct_from_main_stages": ["stage2b", "stage2c", "stage3"],
        "scope_note": SCOPE_NOTE,
        "status": "OK" if passed else "BLOCKED",
        "passed": passed,
        "blocking_issue_count": len(blocking_issues),
        "blocking_issues": blocking_issues,
        "paths": {
            "post_dir": str(post_dir.resolve()),
            "pre_dir": str(pre_dir.resolve()),
            "audit_path": cohort["audit_path"],
        },
        "manifest": {
            "binary_gz_path": manifest["binary_gz_path"],
            "binary_gz_sha256": manifest["binary_gz_sha256"],
            "binary_uncompressed_sha256": manifest["binary_uncompressed_sha256"],
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "filename_tag": manifest["filename_tag"],
            "remote_stage_name": manifest["remote_stage_name"],
            "protocol": manifest["protocol"],
        },
        "selection": {
            "control_id": CONTROL_ID,
            "expected_variant_ids": expected_variant_ids,
            "vocal_variant_ids": cohort["selected_vocal_ids"],
            "independent_vocal_variant_ids": cohort["independent_vocal_ids"],
            "clamp_aliases": cohort["clamp_aliases"],
            "included_clamp_aliases": cohort["included_clamp_aliases"],
            "skipped_clamp_aliases": cohort["skipped_clamp_aliases"],
            "skip_alias": eff_skip_alias,
            "expected_seeds": eff_seeds,
        },
        "integrity": {
            "post_coverage": post_cov,
            "pre_coverage": pre_cov,
            "cross_adapter_pre_post_pair_count": len(cross_adapter_pre_post_pairs),
            "cross_adapter_pre_post_pairs": cross_adapter_pre_post_pairs,
        },
        "non_vocal_baseline_check": non_vocal_baseline_check,
        "control_pre_post_identity_check": control_identity_check,
        "alias_equivalence_checks": alias_equivalence_checks,
        "control_summary": {
            "pre": _summarize_group_rows(pre_ctrl_rows),
            "post": _summarize_group_rows(post_ctrl_rows),
            "post_minus_pre": _summarize_paired_core(post_ctrl_rows, pre_ctrl_rows),
        },
        "aggregate_independent_vocal": aggregate_independent_vocal,
        "per_setting": per_setting,
        "post_paired_cohort": post_paired_cohort,
    }

    if out_json is not None:
        colab_ops._atomic_write_json(out_json, result)
    if out_md is not None:
        md_text = render_markdown_report(result)
        colab_ops._atomic_write_bytes(out_md, md_text.encode("utf-8"))

    if fail_on_blocking and not passed:
        raise VocalRecheckBlockingError(
            f"Vocal recheck BLOCKED with {len(blocking_issues)} blocking issue(s): "
            + "; ".join(str(b.get("message") or b.get("kind")) for b in blocking_issues[:3])
        )
    return result


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a compact, verified descriptive Markdown report with zero policy/causal overclaims."""
    lines: list[str] = []
    status = summary["status"]
    manifest = summary["manifest"]
    sel = summary["selection"]
    ctrl_chk = summary["control_pre_post_identity_check"]
    nv_chk = summary["non_vocal_baseline_check"]
    al_chk = summary["alias_equivalence_checks"]

    lines.append(f"# R83 Vocal-Channel Speech-Fix Controlled Recheck — Status: {status}")
    lines.append("")
    lines.append(f"- Generated (UTC): `{summary['generated_utc']}`")
    lines.append(f"- Cohort Kind: `{summary['cohort_kind']}` (distinct from original Stages 2B, 2C, and 3)")
    lines.append(f"- Pinned Post Binary: `{manifest['binary_gz_path']}`")
    lines.append(f"- Binary GZ SHA-256: `{manifest['binary_gz_sha256']}`")
    lines.append(f"- Binary Uncompressed SHA-256: `{manifest['binary_uncompressed_sha256']}`")
    lines.append(f"- Checkpoint SHA-256 (unmodified R83): `{manifest['checkpoint_sha256']}`")
    lines.append(
        f"- Protocol: `ticks={manifest['protocol']['ticks']}`, "
        f"`controlled_gpu_time_ns={manifest['protocol']['controlled_gpu_time_ns']}`, "
        f"`founders={manifest['protocol']['founders']}` (juveniles), "
        f"`mutations_disabled={manifest['protocol']['mutations_disabled']}`, "
        f"`natural_supplies={manifest['protocol']['natural_supplies']}`, "
        f"`atp_enabled={manifest['protocol']['atp_enabled']}`"
    )
    lines.append(f"- Matched Seeds ({len(sel['expected_seeds'])}): `{sel['expected_seeds']}`")
    lines.append(f"- Scope Note: {summary['scope_note']}")
    lines.append("")

    if summary["blocking_issues"]:
        lines.append("## BLOCKING ISSUES")
        lines.append("")
        for issue in summary["blocking_issues"]:
            lines.append(f"- **{issue.get('kind')}**: {issue.get('message') or json.dumps(issue)}")
        lines.append("")

    lines.append("## Verification Gates")
    lines.append("")
    lines.append("| Gate | Status | Detail |")
    lines.append("| --- | --- | --- |")
    lines.append(
        f"| Non-vocal baseline (`control_r83`) | {'PASS' if nv_chk['passed'] else 'BLOCKED'} | "
        f"channels={nv_chk['observed_motor_channels']} |"
    )
    lines.append(
        f"| Control pre vs post identity (excl. elapsed & hardware) | {'PASS' if ctrl_chk['passed'] else 'BLOCKED'} | "
        f"seeds_checked={ctrl_chk['n_seeds_checked']}, all_exact={ctrl_chk['all_exact_match']} |"
    )
    lines.append(
        f"| Clamp alias equivalence | {al_chk['status']} ({'PASS' if al_chk['passed'] else 'BLOCKED'}) | "
        f"included={al_chk['included_aliases']}, skipped={al_chk['skipped_aliases']} |"
    )
    lines.append(
        f"| Post coverage & integrity | PASS | "
        f"pairs={summary['integrity']['post_coverage']['completed_paired']}/{summary['integrity']['post_coverage']['expected_pairs']} |"
    )
    lines.append(
        f"| Pre target coverage & integrity | PASS | "
        f"records={summary['integrity']['pre_coverage']['target_valid_records']} |"
    )
    lines.append("")

    # Control baseline summary
    cs_pre = summary["control_summary"]["pre"]
    cs_post = summary["control_summary"]["post"]
    lines.append("## Control Baseline (`control_r83`, non-vocal)")
    lines.append("")
    lines.append("| Cohort | Rejected Decisions (Pooled) | Meals Mean | Starv Mean | Extinct | Grad | G2 Mean | G3 Mean | Alive Mean |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lbl, cs in [("Pre-fix", cs_pre), ("Post-fix", cs_post)]:
        rd = cs["rejected_decisions"]
        lines.append(
            f"| {lbl} | {rd['total_rejected_actions']}/{rd['total_organism_decision_ticks']} "
            f"({rd['pooled_rate']*100:.2f}%) | {cs['meals_mean']:.2f} | {cs['starvation_mean']:.2f} | "
            f"{cs['extinct_count']}/{cs['n_seeds']} | {cs['graduation_passes']}/{cs['n_seeds']} | "
            f"{cs['gen2_mean']:.2f} | {cs['gen3_mean']:.2f} | {cs['alive_mean']:.2f} |"
        )
    lines.append("")

    # Same-seed Post minus Pre per Vocal setting
    lines.append("## Same-Seed Pre vs Post per Vocal Setting (Descriptive)")
    lines.append("")
    lines.append(
        "| Setting | Indep | Pre Rej% -> Post Rej% (Δpp) | ΔMeals | ΔStarv | Extinct (Pre->Post) | "
        "Grad (Pre->Post) | ΔG2 | ΔG3 | ΔAlive |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |")
    for vid in sel["vocal_variant_ids"]:
        e = summary["per_setting"][vid]
        pre_s = e["pre_summary"]
        post_s = e["post_summary"]
        d = e["post_minus_pre"]
        pre_r = pre_s["rejected_decisions"]["pooled_rate"] * 100.0
        post_r = post_s["rejected_decisions"]["pooled_rate"] * 100.0
        indep_lbl = "yes" if e["counted_as_independent_evidence"] else f"alias->{e['phenotype_canonical_id']}"
        lines.append(
            f"| `{vid}` | {indep_lbl} | {pre_r:.1f}% -> {post_r:.1f}% ({post_r - pre_r:+.1f}pp) | "
            f"{d['meals_eaten']['mean_diff']:+.2f} | {d['starvation_deaths']['mean_diff']:+.2f} | "
            f"{pre_s['extinct_count']}/{pre_s['n_seeds']} -> {post_s['extinct_count']}/{post_s['n_seeds']} | "
            f"{pre_s['graduation_passes']}/{pre_s['n_seeds']} -> {post_s['graduation_passes']}/{post_s['n_seeds']} | "
            f"{d['gen2_born']['mean_diff']:+.2f} | {d['gen3_born']['mean_diff']:+.2f} | "
            f"{d['alive_at_end']['mean_diff']:+.2f} |"
        )
    lines.append("")

    # Post-fix Variant vs Matched Post Control
    lines.append("## Post-Fix Vocal Setting vs Matched Post `control_r83` (Within-Device Paired)")
    lines.append("")
    lines.append("| Setting | Post Rej% (Δpp vs Ctrl) | ΔMeals | ΔStarv | ΔExtinct | ΔGrad | ΔG2 | ΔG3 | ΔAlive |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for vid in sel["vocal_variant_ids"]:
        e = summary["per_setting"][vid]
        d = e["post_minus_post_control"]
        post_r = e["post_summary"]["rejected_decisions"]["pooled_rate"] * 100.0
        d_pp = d["pooled_rejected_rate"]["delta"] * 100.0
        lines.append(
            f"| `{vid}` | {post_r:.1f}% ({d_pp:+.1f}pp) | "
            f"{d['meals_eaten']['mean_diff']:+.2f} | {d['starvation_deaths']['mean_diff']:+.2f} | "
            f"{d['extinct']['mean_diff']:+.2f} | {d['graduation_passed']['mean_diff']:+.2f} | "
            f"{d['gen2_born']['mean_diff']:+.2f} | {d['gen3_born']['mean_diff']:+.2f} | "
            f"{d['alive_at_end']['mean_diff']:+.2f} |"
        )
    lines.append("")

    return "\n".join(lines) + "\n"


def run_vocal_recheck(
    *,
    state_file: Path,
    out_dir: Path,
    pre_dir: Path | None,
    audit_path: Path,
    binary_gz: Path | None = None,
    workers: int = DEFAULT_WORKERS,
    seeds: list[int] | None = None,
    skip_alias: bool = False,
    expected_adapter: str | None = None,
    poll_gpu_secs: int = 10,
    sync_interval_secs: int = 120,
    allow_same_binary: bool = False,
    run_analysis: bool = True,
    require_same_adapter_pre_post: bool = False,
) -> dict[str, Any]:
    """Run controlled vocal recheck as a single seed-ordered remote batch on an already-initialized session.

    Never starts, stops, or builds VMs (supervisor owns VM lifecycle via colab_ops.py).
    """
    if workers < 1:
        raise VocalRecheckValidationError(f"workers must be >= 1, got {workers}")
    validate_isolation_paths(out_dir=out_dir, state_file=state_file, pre_dir=pre_dir)

    eff_seeds = parse_seeds_arg(seeds)
    cohort = discover_vocal_cohort(audit_path, skip_alias=skip_alias)

    state_info, resolved_bin = validate_session_state(state_file, binary_gz=binary_gz)
    bin_gz_sha, bin_raw_sha = compute_binary_hashes(resolved_bin)
    pre_bin_info = guard_against_pre_fix_binary(
        resolved_bin,
        bin_gz_sha,
        pre_dir,
        allow_same_binary=allow_same_binary,
    )

    alive, live_info = colab_ops.check_session_alive(state_file)
    if not alive:
        raise VocalRecheckValidationError(
            f"Colab session in {state_file} is not alive or is missing binary/checkpoint. "
            "Start/initialize a separate session via colab_ops.py start-gpu first."
        )

    remote_stage_name = make_remote_stage_name(bin_gz_sha)
    remote_check = verify_remote_session_artifacts(
        live_info["session"],
        Path(live_info["key"]),
        expected_binary_uncompressed_sha256=bin_raw_sha,
        expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
        remote_stage_name=remote_stage_name,
    )

    adapter, slug = run_experiment.current_session_adapter(state_file)
    if expected_adapter is not None and adapter != expected_adapter:
        raise VocalRecheckValidationError(
            f"Session adapter '{adapter}' != expected_adapter '{expected_adapter}'."
        )

    session_record = {
        "recorded_utc": utc_now_iso(),
        "session": live_info["session"],
        "gpu": live_info.get("gpu"),
        "adapter_name": adapter,
        "adapter_slug": slug,
        "workers": workers,
        "remote_binary_sha256": remote_check["remote_binary_sha256"],
        "remote_checkpoint_sha256": remote_check["remote_checkpoint_sha256"],
    }
    manifest = verify_or_init_manifest(
        out_dir,
        binary_gz=resolved_bin,
        binary_gz_sha256=bin_gz_sha,
        binary_uncompressed_sha256=bin_raw_sha,
        cohort=cohort,
        seeds=eff_seeds,
        skip_alias=skip_alias,
        pre_dir=pre_dir,
        pre_binary_info=pre_bin_info,
        session_record=session_record,
    )

    all_jobs = build_ordered_jobs(cohort["selected_specs"], eff_seeds, tag=manifest["filename_tag"])
    pending_raw, already_done = run_experiment.filter_pending_jobs_within_device(
        all_jobs,
        out_dir,
        adapter,
        control_id=CONTROL_ID,
        expected_audit_by_id=cohort["audit_by_id"],
    )
    pending_jobs = order_pending_jobs_by_seed(
        pending_raw,
        eff_seeds,
        cohort["selected_variant_ids"],
        control_id=CONTROL_ID,
    )

    print(
        f"[vocal_recheck] session={live_info['session']} adapter={adapter} workers={workers} "
        f"total={len(all_jobs)} already_done={already_done} pending={len(pending_jobs)} "
        f"stage={remote_stage_name} out_dir={out_dir}",
        flush=True,
    )

    if pending_jobs:
        colab_ops.run_remote_stage(
            state_file,
            remote_stage_name,
            pending_jobs,
            workers=workers,
            local_out_dir=out_dir,
            poll_gpu_secs=poll_gpu_secs,
            sync_interval_secs=sync_interval_secs,
            expected_adapter=adapter,
        )

    # Strict post-run validation (always fail closed if incomplete/corrupt/mixed).
    _, _, _, post_cov = _load_post_cohort_strict(
        out_dir,
        cohort=cohort,
        seeds=eff_seeds,
        expected_variant_ids=cohort["selected_variant_ids"],
    )

    analysis_result = None
    if run_analysis and pre_dir is not None:
        analysis_result = analyze_vocal_recheck(
            out_dir,
            pre_dir,
            audit_path=audit_path,
            seeds=eff_seeds,
            skip_alias=skip_alias,
            require_same_adapter_pre_post=require_same_adapter_pre_post,
            out_json=out_dir / "_vocal_recheck_summary.json",
            out_md=out_dir / "_vocal_recheck_report.md",
            fail_on_blocking=False,
        )

    print(
        f"[vocal_recheck] Batch complete and verified ({post_cov['completed_paired']}/{post_cov['expected_pairs']} pairs). "
        f"Supervisor owns VM lifecycle; stop session when done with: "
        f"python scripts/colab/r83_arch_experiment/colab_ops.py stop-gpu --state \"{state_file}\"",
        flush=True,
    )
    return {
        "manifest": manifest,
        "adapter": adapter,
        "dispatched_jobs": len(pending_jobs),
        "total_jobs": len(all_jobs),
        "post_coverage": post_cov,
        "analysis": analysis_result,
    }


def build_plan_summary(
    *,
    audit_path: Path,
    out_dir: Path,
    state_file: Path,
    pre_dir: Path | None,
    seeds: list[int] | None = None,
    skip_alias: bool = False,
    workers: int = DEFAULT_WORKERS,
    binary_gz: Path | None = None,
    allow_same_binary: bool = False,
) -> dict[str, Any]:
    """Completely offline preflight & execution plan builder."""
    validate_isolation_paths(out_dir=out_dir, state_file=state_file, pre_dir=pre_dir)
    eff_seeds = parse_seeds_arg(seeds)
    cohort = discover_vocal_cohort(audit_path, skip_alias=skip_alias)

    bin_info: dict[str, Any] = {"provided": False}
    tag = "vocal_recheck_PENDING"
    remote_stage = "vocal_recheck_PENDING"
    if binary_gz is not None:
        gz_sha, raw_sha = compute_binary_hashes(binary_gz)
        pre_bin_info = guard_against_pre_fix_binary(
            binary_gz,
            gz_sha,
            pre_dir,
            allow_same_binary=allow_same_binary,
        )
        tag = make_filename_tag(gz_sha)
        remote_stage = make_remote_stage_name(gz_sha)
        bin_info = {
            "provided": True,
            "binary_gz_path": str(binary_gz.resolve()),
            "binary_gz_sha256": gz_sha,
            "binary_uncompressed_sha256": raw_sha,
            "pre_binary_reference": pre_bin_info,
        }

    jobs = build_ordered_jobs(cohort["selected_specs"], eff_seeds, tag=tag)
    return {
        "cohort_kind": "vocal_speech_fix_controlled_recheck",
        "distinct_from_main_stages": ["stage2b", "stage2c", "stage3"],
        "scope_note": SCOPE_NOTE,
        "isolation_verified": True,
        "paths": {
            "state_file": str(state_file.resolve()),
            "out_dir": str(out_dir.resolve()),
            "pre_dir": str(pre_dir.resolve()) if pre_dir is not None else None,
            "audit_path": cohort["audit_path"],
        },
        "binary": bin_info,
        "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
        "protocol": _expected_protocol_dict(),
        "workers": workers,
        "remote_stage_name": remote_stage,
        "filename_tag": tag,
        "non_vocal_baseline_check": cohort["non_vocal_baseline_check"],
        "selected_variant_ids": cohort["selected_variant_ids"],
        "vocal_variant_ids": cohort["selected_vocal_ids"],
        "independent_vocal_variant_ids": cohort["independent_vocal_ids"],
        "included_clamp_aliases": cohort["included_clamp_aliases"],
        "skipped_clamp_aliases": cohort["skipped_clamp_aliases"],
        "selected_seeds": eff_seeds,
        "total_jobs": len(jobs),
        "first_wave_order_preview": [
            {"index": i, "seed": j["seed"], "variant_id": j["variant"]["id"], "out_path": j["out_path"]}
            for i, j in enumerate(jobs[: min(len(jobs), max(workers, len(cohort["selected_variant_ids"])))])
        ],
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="Offline preflight and seed-ordered job plan (no Colab calls)")
    pl.add_argument("--audit", type=Path, default=default_audit_path())
    pl.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    pl.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    pl.add_argument("--pre-dir", type=Path, default=DEFAULT_PRE_DIR)
    pl.add_argument("--binary-gz", type=Path, default=None)
    pl.add_argument("--seeds", type=str, default=None, help="Comma-separated subset of Stage 2A seeds")
    pl.add_argument("--skip-alias", action="store_true", help="Skip clamp alias (int_motor_4h_w224_clamped)")
    pl.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    pl.add_argument("--allow-same-binary", action="store_true")
    pl.add_argument("--plan-out", type=Path, default=None)

    rn = sub.add_parser("run", help="Run controlled vocal recheck on an already-initialized separate session")
    rn.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    rn.add_argument("--binary-gz", type=Path, default=None)
    rn.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    rn.add_argument("--pre-dir", type=Path, default=DEFAULT_PRE_DIR)
    rn.add_argument("--audit", type=Path, default=default_audit_path())
    rn.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    rn.add_argument("--seeds", type=str, default=None, help="Comma-separated subset of Stage 2A seeds")
    rn.add_argument("--skip-alias", action="store_true", help="Skip clamp alias (int_motor_4h_w224_clamped)")
    rn.add_argument("--expected-adapter", type=str, default=None)
    rn.add_argument("--poll-gpu-secs", type=int, default=10)
    rn.add_argument("--sync-interval", type=int, default=120)
    rn.add_argument("--allow-same-binary", action="store_true")
    rn.add_argument("--no-analyze", action="store_true")
    rn.add_argument("--require-same-adapter-pre-post", action="store_true")

    an = sub.add_parser("analyze", help="Offline strict verification and paired pre-vs-post analysis")
    an.add_argument("--post-dir", type=Path, default=DEFAULT_OUT_DIR)
    an.add_argument("--pre-dir", type=Path, default=DEFAULT_PRE_DIR)
    an.add_argument("--audit", type=Path, default=default_audit_path())
    an.add_argument("--seeds", type=str, default=None, help="Comma-separated subset of Stage 2A seeds")
    an.add_argument("--skip-alias", action="store_true", default=None, help="Skip clamp alias in analysis")
    an.add_argument("--include-alias", action="store_true", help="Require clamp alias in analysis")
    an.add_argument("--out-json", type=Path, default=None)
    an.add_argument("--out-md", type=Path, default=None)
    an.add_argument("--require-same-adapter-pre-post", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        if args.cmd == "plan":
            plan = build_plan_summary(
                audit_path=args.audit,
                out_dir=args.out_dir,
                state_file=args.state,
                pre_dir=args.pre_dir,
                seeds=parse_seeds_arg(args.seeds),
                skip_alias=args.skip_alias,
                workers=args.workers,
                binary_gz=args.binary_gz,
                allow_same_binary=args.allow_same_binary,
            )
            txt = json.dumps(plan, indent=2) + "\n"
            if args.plan_out is not None:
                colab_ops._atomic_write_bytes(args.plan_out, txt.encode("utf-8"))
            print(txt, end="")
            return 0

        if args.cmd == "run":
            res = run_vocal_recheck(
                state_file=args.state,
                out_dir=args.out_dir,
                pre_dir=args.pre_dir,
                audit_path=args.audit,
                binary_gz=args.binary_gz,
                workers=args.workers,
                seeds=parse_seeds_arg(args.seeds),
                skip_alias=args.skip_alias,
                expected_adapter=args.expected_adapter,
                poll_gpu_secs=args.poll_gpu_secs,
                sync_interval_secs=args.sync_interval,
                allow_same_binary=args.allow_same_binary,
                run_analysis=not args.no_analyze,
                require_same_adapter_pre_post=args.require_same_adapter_pre_post,
            )
            if res.get("analysis") is not None and not res["analysis"]["passed"]:
                print(
                    f"[vocal_recheck] BLOCKED: {res['analysis']['blocking_issue_count']} blocking issue(s). "
                    f"See {args.out_dir / '_vocal_recheck_report.md'}",
                    file=sys.stderr,
                )
                return 2
            return 0

        if args.cmd == "analyze":
            if args.skip_alias and args.include_alias:
                raise VocalRecheckValidationError("Cannot pass both --skip-alias and --include-alias.")
            skip_alias_opt: bool | None = None
            if args.skip_alias:
                skip_alias_opt = True
            elif args.include_alias:
                skip_alias_opt = False
            out_json = args.out_json if args.out_json is not None else (args.post_dir / "_vocal_recheck_summary.json")
            out_md = args.out_md if args.out_md is not None else (args.post_dir / "_vocal_recheck_report.md")
            summary = analyze_vocal_recheck(
                args.post_dir,
                args.pre_dir,
                audit_path=args.audit,
                seeds=parse_seeds_arg(args.seeds) if args.seeds is not None else None,
                skip_alias=skip_alias_opt,
                require_same_adapter_pre_post=args.require_same_adapter_pre_post,
                out_json=out_json,
                out_md=out_md,
                fail_on_blocking=False,
            )
            print(
                f"[vocal_recheck] status={summary['status']} blocking={summary['blocking_issue_count']} "
                f"seeds={len(summary['selection']['expected_seeds'])} "
                f"vocal_variants={len(summary['selection']['vocal_variant_ids'])} "
                f"json={out_json} md={out_md}"
            )
            return 0 if summary["passed"] else 2

    except VocalRecheckError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
