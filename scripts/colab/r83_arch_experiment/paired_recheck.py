"""Compact reusable paired recheck harness for R83 controlled 18,000-tick GPU follow-ups.

Supports two strictly separated modes pinned in `_recheck_manifest.json`:
  - `--mode vocal`: Isolated speech-only + diagnostics binary vs original Stage 2A.
    Default cohort: `control_r83` + all 8 audited Vocal settings (clamp alias optional)
    + non-Vocal motor controls (`motor_width_1`, `motor_width_4`, `motor_heads_2`), or an
    explicit `--variants` subset. Requires unchanged deterministic biology on `control_r83`
    and every non-Vocal setting (excluding only newly-added observer-only `eat_failure_counts`
    and `eat_pickups` where absent in pre).
  - `--mode gameplay`: Corrected-world binary vs original Stage 2A on explicit `--variants`
    + `control_r83`. Reports pre/post changes in control and each variant with within-build
    device matching and NO unchanged-biology requirement across builds. Never labeled as
    isolated speech evidence.

Never starts/stops/builds Colab VMs; connects only to an already-initialized separate session.
Outputs omit absolute local filesystem paths and stay isolated from original Stage 2A/2B/2C/3.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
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

MODES = ("vocal", "gameplay")
MANIFEST_FILENAME = "_recheck_manifest.json"
MANIFEST_SCHEMA = "alife.r83_paired_recheck_manifest.v1"
SUMMARY_SCHEMA = "alife.r83_paired_recheck_summary.v1"
CONTROL_ID = "control_r83"
VOCAL_NON_VOCAL_CONTROLS = ("motor_width_1", "motor_width_4", "motor_heads_2")
EAT_DIAG_FIELDS = ("eat_failure_counts", "eat_pickups")

TICKS_REQUIRED = 18000
CONTROLLED_GPU_TIME_NS = 0
FOUNDERS_REQUIRED = 4
DEFAULT_WORKERS = 16
STAGE2A_SEEDS = list(run_experiment.STAGE2A_SEEDS)
SNAPSHOTS_18K = list(run_experiment.SNAPSHOTS_18K)

DEFAULT_STATE_PATH = colab_ops.ROOT / "target" / "r83-paired-recheck" / "recheck_session.json"
DEFAULT_PRE_DIR = colab_ops.DEFAULT_LAB_DIR / "stage2a"
DEFAULT_LAB_AUDIT_PATH = colab_ops.DEFAULT_LAB_DIR / "variant_audit.json"

CORE_METRICS = (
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
LOWER_IS_BETTER = {"rejected_decision_rate", "total_rejected_actions", "starvation_deaths", "extinct"}
INT_METRICS = {
    "total_rejected_actions",
    "organism_decision_ticks",
    "meals_eaten",
    "starvation_deaths",
    "extinct",
    "graduation_passed",
    "gen2_born",
    "gen3_born",
    "alive_at_end",
}

MODE_META: dict[str, dict[str, Any]] = {
    "vocal": {
        "cohort_kind": "vocal_speech_fix_controlled_recheck",
        "isolated_speech_evidence": True,
        "require_unchanged_non_vocal": True,
        "scope_note": (
            "Isolated controlled 18,000-tick GPU speech-fix + diagnostics follow-up "
            "(controlled_gpu_time_ns=0, ATP on, 4 juvenile founders, natural supplies, mutations disabled) "
            "on original Stage 2A seeds. Requires unchanged deterministic biology on control_r83 and "
            "non-Vocal controls (excluding only newly-added observer-only eat_failure_counts/eat_pickups "
            "where absent in pre). Strictly separate from Stages 2B/2C/3; descriptive paired statistics "
            "on n<=6 matched seeds only."
        ),
    },
    "gameplay": {
        "cohort_kind": "gameplay_world_fix_paired_recheck",
        "isolated_speech_evidence": False,
        "require_unchanged_non_vocal": False,
        "scope_note": (
            "Controlled 18,000-tick GPU paired pre/post comparison for a corrected-world gameplay build "
            "intended to change outcomes across builds (including control_r83) on pinned original Stage 2A "
            "seeds. Enforces within-build device matching with no cross-build unchanged-biology gate. "
            "NOT isolated speech-fix evidence and strictly separate from original Stages 2B/2C/3; "
            "descriptive paired statistics on n<=6 matched seeds only."
        ),
    },
}


class RecheckError(RuntimeError):
    """Base error for fail-closed paired recheck checks."""


class RecheckValidationError(RecheckError):
    """Raised when inputs, paths, manifests, credentials, remote artifacts, or trials fail validation."""


class RecheckBlockingError(RecheckError):
    """Raised when blocking integrity/scientific gates fail."""


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def default_audit_path() -> Path:
    return DEFAULT_LAB_AUDIT_PATH if DEFAULT_LAB_AUDIT_PATH.is_file() else run_experiment.AUDIT_DEFAULT


def _norm_path(p: Path) -> Path:
    return Path(os.path.normcase(str(p.resolve())))


def _path_fingerprint(p: Path) -> str:
    return hashlib.sha256(str(_norm_path(p)).encode("utf-8")).hexdigest()[:16]


def _paths_overlap(a: Path, b: Path) -> bool:
    na, nb = _norm_path(a), _norm_path(b)
    if na == nb:
        return True
    for x, y in ((na, nb), (nb, na)):
        try:
            x.relative_to(y)
            return True
        except ValueError:
            pass
    return False


def _validate_mode(mode: str) -> str:
    if mode not in MODES:
        raise RecheckValidationError(f"Invalid mode {mode!r}; expected one of {MODES}.")
    return mode


def _check_no_nested_experiments(path: Path, *, allow_self_manifest: bool) -> None:
    resolved = path.resolve()
    for parent in resolved.parents:
        for marker in (MANIFEST_FILENAME, "experiment_meta.json"):
            if (parent / marker).is_file():
                raise RecheckValidationError(
                    f"Nested experiment blocked: {resolved.name} lies inside directory containing {marker}."
                )
    if resolved.is_dir():
        for marker in (MANIFEST_FILENAME, "experiment_meta.json"):
            for found in resolved.rglob(marker):
                if allow_self_manifest and marker == MANIFEST_FILENAME and found.parent == resolved:
                    continue
                raise RecheckValidationError(
                    f"Nested experiment blocked: {resolved.name} contains nested {marker} at {found.relative_to(resolved)}."
                )


def _guard_output_file(path: Path | None, *, pre_dir: Path | None = None) -> None:
    if path is None:
        return
    for label, target in (
        ("main campaign lab dir", colab_ops.DEFAULT_LAB_DIR),
        ("main experiment state dir", colab_ops.DEFAULT_EXP_DIR),
    ):
        if _paths_overlap(path, target):
            raise RecheckValidationError(f"Output file '{path.name}' overlaps {label}.")
    if pre_dir is not None and _paths_overlap(path, pre_dir):
        raise RecheckValidationError(f"Output file '{path.name}' overlaps read-only pre_dir.")


def validate_isolation_paths(
    *,
    out_dir: Path,
    state_file: Path | None = None,
    pre_dir: Path | None = None,
    main_lab_dir: Path = colab_ops.DEFAULT_LAB_DIR,
    main_exp_dir: Path = colab_ops.DEFAULT_EXP_DIR,
) -> None:
    """Enforce strict separation from main campaign dirs, pre_dir, state_file, and nested experiments."""
    for label, target in (("main campaign lab dir", main_lab_dir), ("main experiment state dir", main_exp_dir)):
        if _paths_overlap(out_dir, target):
            raise RecheckValidationError(f"out_dir overlaps {label}; refusing to mix outputs.")
    if pre_dir is not None and _paths_overlap(out_dir, pre_dir):
        raise RecheckValidationError("out_dir overlaps read-only pre_dir; refusing to write into pre-fix results.")
    _check_no_nested_experiments(out_dir, allow_self_manifest=True)

    if state_file is not None:
        if _paths_overlap(state_file, main_exp_dir) or _norm_path(state_file) == _norm_path(run_experiment.STATE_DEFAULT):
            raise RecheckValidationError("state_file overlaps original experiment state dir; use a separate state path.")
        if _paths_overlap(state_file, main_lab_dir):
            raise RecheckValidationError("state_file overlaps main campaign lab dir.")
        if pre_dir is not None and _paths_overlap(state_file, pre_dir):
            raise RecheckValidationError("state_file overlaps read-only pre_dir.")
        if _paths_overlap(state_file, out_dir):
            raise RecheckValidationError("state_file must be outside out_dir.")
        _check_no_nested_experiments(state_file, allow_self_manifest=False)


def parse_motor_channels(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip().removeprefix("[").removesuffix("]").strip()
        return [tok.strip().strip("'\"") for tok in s.split(",") if tok.strip().strip("'\"")] if s else []
    return []


def parse_seeds_arg(seeds_arg: str | list[int] | None) -> list[int]:
    """Parse and validate a non-empty subset of the 6 original Stage 2A matched seeds."""
    if seeds_arg is None or (isinstance(seeds_arg, str) and not seeds_arg.strip()):
        return list(STAGE2A_SEEDS)
    raw = [x.strip() for x in seeds_arg.split(",") if x.strip()] if isinstance(seeds_arg, str) else list(seeds_arg)
    if not raw:
        raise RecheckValidationError("Seed subset cannot be empty.")
    allowed = set(STAGE2A_SEEDS)
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            raise RecheckValidationError(f"Invalid seed value: {item!r}")
        try:
            s = int(item)
        except (TypeError, ValueError) as exc:
            raise RecheckValidationError(f"Invalid integer seed: {item!r}") from exc
        if s not in allowed:
            raise RecheckValidationError(f"Seed {s} is not in original Stage 2A seeds {STAGE2A_SEEDS}.")
        if s not in out:
            out.append(s)
    return out


def parse_variants_arg(variants_arg: str | list[str] | None) -> list[str] | None:
    if variants_arg is None:
        return None
    if isinstance(variants_arg, str):
        parts = [tok.strip() for tok in variants_arg.split(",")]
        if not variants_arg.strip() or any(not p for p in parts):
            raise RecheckValidationError(f"Invalid --variants list: {variants_arg!r}")
        raw = parts
    else:
        raw = [str(tok).strip() for tok in variants_arg]
        if not raw or any(not p for p in raw):
            raise RecheckValidationError("Explicit variants list cannot be empty or contain blank IDs.")
    out: list[str] = []
    for vid in raw:
        if vid not in out:
            out.append(vid)
    return out


def select_cohort(
    audit_path: Path,
    *,
    mode: str,
    variants: str | list[str] | None = None,
    skip_alias: bool = False,
    control_id: str = CONTROL_ID,
) -> dict[str, Any]:
    """Build and validate the audited cohort for `vocal` or `gameplay` mode."""
    _validate_mode(mode)
    if not audit_path.is_file():
        raise RecheckValidationError(f"variant_audit.json not found: {audit_path}")
    raw_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    ckpt = raw_audit.get("checkpoint_sha256")
    if ckpt is not None and ckpt != analyze.EXPECTED_R83_SHA256:
        raise RecheckValidationError(
            f"variant_audit.json checkpoint_sha256={ckpt} != expected {analyze.EXPECTED_R83_SHA256}"
        )

    audit_by_id = analyze.load_variant_audit_index(audit_path)
    by_id, runnable_specs = run_experiment.load_audited_variants(audit_path)
    runnable_by_id = {s["id"]: s for s in runnable_specs}

    ctrl_row = audit_by_id.get(control_id)
    if ctrl_row is None or control_id not in runnable_by_id:
        raise RecheckValidationError(f"Required control '{control_id}' missing from {audit_path}")
    if ctrl_row.get("status") != "control":
        raise RecheckValidationError(f"Control '{control_id}' has invalid audit status={ctrl_row.get('status')}")
    ctrl_channels = parse_motor_channels((ctrl_row.get("realized") or {}).get("factorized_motor_channels"))
    if "Vocal" in ctrl_channels:
        raise RecheckValidationError(f"Non-vocal baseline failed: control '{control_id}' has Vocal ({ctrl_channels}).")

    # Detect all phenotype/clamp aliases across runnable variants (matching analyze.py rule).
    phash_to_vids: dict[str, list[str]] = defaultdict(list)
    channels_by_id: dict[str, list[str]] = {}
    all_vocal_specs: list[dict[str, Any]] = []
    for spec in runnable_specs:
        vid = spec["id"]
        row = audit_by_id[vid]
        ch = parse_motor_channels((row.get("realized") or {}).get("factorized_motor_channels"))
        channels_by_id[vid] = ch
        if vid == control_id:
            continue
        if "Vocal" in ch:
            all_vocal_specs.append(spec)
        ph = (row.get("realized") or {}).get("phenotype_hash")
        if isinstance(ph, str) and ph.strip():
            phash_to_vids[ph].append(vid)

    all_clamp_aliases: dict[str, str] = {}
    for _, vids in sorted(phash_to_vids.items()):
        if len(vids) <= 1:
            continue
        ordered = sorted(vids, key=lambda x: (1 if audit_by_id[x].get("status") == "clamped_expressed" else 0, x))
        for dup in ordered[1:]:
            all_clamp_aliases[dup] = ordered[0]

    req_variants = parse_variants_arg(variants)

    if mode == "vocal":
        if not all_vocal_specs:
            raise RecheckValidationError(f"No audited runnable Vocal variants found in {audit_path}")
        non_vocal_ctrl_specs: list[dict[str, Any]] = []
        for vid in VOCAL_NON_VOCAL_CONTROLS:
            if vid not in runnable_by_id:
                raise RecheckValidationError(f"Required vocal-mode non-Vocal control '{vid}' missing from {audit_path}")
            if "Vocal" in channels_by_id[vid]:
                raise RecheckValidationError(f"Non-Vocal control '{vid}' unexpectedly includes Vocal channel.")
            non_vocal_ctrl_specs.append(runnable_by_id[vid])

        vocal_pool_ids = {control_id} | {s["id"] for s in all_vocal_specs} | set(VOCAL_NON_VOCAL_CONTROLS)
        if req_variants is None:
            non_ctrl_specs = [
                s for s in all_vocal_specs if not (skip_alias and s["id"] in all_clamp_aliases)
            ] + non_vocal_ctrl_specs
        else:
            bad = [v for v in req_variants if v not in vocal_pool_ids]
            if bad:
                raise RecheckValidationError(
                    f"--mode vocal --variants contains setting(s) outside the vocal-recheck pool: {bad}"
                )
            non_ctrl_specs = [runnable_by_id[v] for v in req_variants if v != control_id]
    else:
        if req_variants is None:
            raise RecheckValidationError(
                "--mode gameplay requires explicit --variants (comma-separated audited variant IDs; control_r83 auto-included)."
            )
        bad = [v for v in req_variants if v not in runnable_by_id]
        if bad:
            raise RecheckValidationError(f"Unknown or non-runnable variant ID(s) in --variants: {bad}")
        non_ctrl_specs = [runnable_by_id[v] for v in req_variants if v != control_id]

    non_ctrl_ids = [s["id"] for s in non_ctrl_specs]
    non_ctrl_set = set(non_ctrl_ids)
    for vid in non_ctrl_ids:
        if vid in all_clamp_aliases:
            if skip_alias:
                raise RecheckValidationError(
                    f"Conflicting alias selection: --skip-alias cannot be combined with explicit clamp alias '{vid}'."
                )
            canon = all_clamp_aliases[vid]
            if canon not in non_ctrl_set:
                raise RecheckValidationError(
                    f"Clamp alias '{vid}' cannot be selected without its canonical variant '{canon}'."
                )

    included_aliases = {a: c for a, c in all_clamp_aliases.items() if a in non_ctrl_set}
    skipped_aliases = {
        a: c
        for a, c in all_clamp_aliases.items()
        if a not in non_ctrl_set and (mode == "vocal" and a in {s["id"] for s in all_vocal_specs})
    }

    role_by_id: dict[str, str] = {control_id: "control"}
    vocal_ids: list[str] = []
    non_vocal_ctrl_ids: list[str] = []
    for vid in non_ctrl_ids:
        if mode == "vocal":
            if "Vocal" in channels_by_id[vid]:
                role_by_id[vid] = "vocal"
                vocal_ids.append(vid)
            else:
                role_by_id[vid] = "non_vocal_control"
                non_vocal_ctrl_ids.append(vid)
        else:
            role_by_id[vid] = "mutated"

    unchanged_required_ids = ([control_id] + non_vocal_ctrl_ids) if mode == "vocal" else []
    selected_specs = [runnable_by_id[control_id]] + non_ctrl_specs
    return {
        "mode": mode,
        "audit_name": audit_path.name,
        "audit_sha256": colab_ops.sha256_file(audit_path),
        "audit_by_id": audit_by_id,
        "control_id": control_id,
        "selected_specs": selected_specs,
        "selected_variant_ids": [s["id"] for s in selected_specs],
        "non_control_specs": non_ctrl_specs,
        "non_control_ids": non_ctrl_ids,
        "vocal_variant_ids": vocal_ids,
        "non_vocal_control_ids": non_vocal_ctrl_ids,
        "unchanged_required_ids": unchanged_required_ids,
        "independent_non_control_ids": [v for v in non_ctrl_ids if v not in included_aliases],
        "role_by_id": role_by_id,
        "clamp_aliases": {a: c for a, c in all_clamp_aliases.items() if a in non_ctrl_set or a in skipped_aliases},
        "included_clamp_aliases": included_aliases,
        "skipped_clamp_aliases": skipped_aliases,
        "skip_alias": bool(skip_alias),
        "channels_by_id": {vid: channels_by_id[vid] for vid in [control_id] + non_ctrl_ids},
        "non_vocal_baseline_check": {
            "control_id": control_id,
            "factorized_motor_channels": ctrl_channels,
            "has_vocal_channel": False,
            "passed": True,
        },
    }


def make_filename_tag(mode: str, binary_gz_sha256: str) -> str:
    _validate_mode(mode)
    return f"recheck_{mode}_{binary_gz_sha256[:8]}"


def make_remote_stage_name(mode: str, binary_gz_sha256: str) -> str:
    return make_filename_tag(mode, binary_gz_sha256)


def _post_filename_regex(expected_tag: str) -> re.Pattern[str]:
    return re.compile(
        rf"^(?P<vid>[A-Za-z0-9_.-]+)__s(?P<seed>\d+)__t(?P<ticks>\d+)__ctrl(?P<ctrl>\d+)"
        rf"__{re.escape(expected_tag)}(?:_(?P<slug>[a-z0-9]+))?\.json$"
    )


def build_ordered_jobs(
    selected_specs: list[dict[str, Any]],
    seeds: list[int],
    *,
    tag: str,
    adapter_slug: str | None = None,
) -> list[dict[str, Any]]:
    """Build jobs ordered by seed (control first per seed) for early paired recovery."""
    full_tag = f"{tag}_{adapter_slug}" if adapter_slug else tag
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for spec in selected_specs:
            job = run_experiment.make_job(
                spec, seed, TICKS_REQUIRED, CONTROLLED_GPU_TIME_NS, SNAPSHOTS_18K, full_tag
            )
            if (
                job.get("founders") != FOUNDERS_REQUIRED
                or job.get("mutations_disabled") is not True
                or job.get("ticks") != TICKS_REQUIRED
                or job.get("controlled_gpu_time_ns") != CONTROLLED_GPU_TIME_NS
            ):
                raise RecheckValidationError(f"Generated job violated recheck protocol: {job}")
            jobs.append(job)
    return jobs


def order_pending_jobs_by_seed(
    pending_jobs: list[dict[str, Any]],
    seeds: list[int],
    variant_order: list[str],
    *,
    control_id: str = CONTROL_ID,
) -> list[dict[str, Any]]:
    seed_rank = {s: i for i, s in enumerate(seeds)}
    var_rank = {vid: i for i, vid in enumerate(variant_order)}
    return sorted(
        pending_jobs,
        key=lambda j: (
            seed_rank.get(int(j["seed"]), len(seed_rank)),
            0 if j["variant"]["id"] == control_id else 1,
            var_rank.get(j["variant"]["id"], len(var_rank)),
        ),
    )


def compute_binary_hashes(binary_gz: Path) -> tuple[str, str]:
    if not binary_gz.is_file() or binary_gz.stat().st_size == 0:
        raise RecheckValidationError(f"Pinned binary archive missing or empty: {binary_gz.name}")
    gz_sha = colab_ops.sha256_file(binary_gz)
    h_raw = hashlib.sha256()
    total = 0
    try:
        with gzip.open(binary_gz, "rb") as fh:
            while chunk := fh.read(1024 * 1024):
                h_raw.update(chunk)
                total += len(chunk)
    except (OSError, EOFError, gzip.BadGzipFile) as exc:
        raise RecheckValidationError(f"Invalid gzip binary archive ({binary_gz.name}): {exc}") from exc
    if total == 0:
        raise RecheckValidationError(f"Decompressed binary is empty: {binary_gz.name}")
    return gz_sha, h_raw.hexdigest()


def guard_against_pre_fix_binary(
    binary_gz: Path,
    binary_gz_sha256: str,
    pre_dir: Path | None,
    *,
    allow_same_binary: bool = False,
) -> dict[str, Any]:
    """Block accidental reuse of pre-fix Stage 2A binary unless explicitly allowed."""
    info: dict[str, Any] = {"pre_binary_gz_sha256": None, "matches_pre_binary": False}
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
    if not isinstance(pre_bin_str, str) or not pre_bin_str.strip():
        return info
    pre_bin = Path(pre_bin_str)
    same_path = _norm_path(binary_gz) == _norm_path(pre_bin)
    same_sha = False
    if pre_bin.is_file():
        try:
            pre_sha = colab_ops.sha256_file(pre_bin)
            info["pre_binary_gz_sha256"] = pre_sha
            same_sha = pre_sha == binary_gz_sha256
        except Exception:
            pass
    info["matches_pre_binary"] = bool(same_path or same_sha)
    if info["matches_pre_binary"] and not allow_same_binary:
        raise RecheckValidationError(
            f"Refusing to run recheck with the same binary as pre-fix experiment_meta.json "
            f"(sha256={binary_gz_sha256}); point to the new binary or pass --allow-same-binary."
        )
    return info


def validate_eat_diagnostics(report: dict[str, Any]) -> tuple[bool, str]:
    """Validate optional observer-only `eat_failure_counts` and `eat_pickups` when present raw."""
    inds = (report.get("survivor") or {}).get("individuals")
    if not isinstance(inds, dict):
        return False, "eat_diagnostics_violation: missing survivor.individuals"
    for ind_id, ind in inds.items():
        if not isinstance(ind, dict):
            return False, f"eat_diagnostics_violation: individual {ind_id} is not an object"
        if "eat_failure_counts" in ind:
            failed = ind.get("failed_eat_attempts")
            if not analyze._is_strict_int(failed) or failed < 0:
                return False, f"eat_diagnostics_violation: individual {ind_id} invalid failed_eat_attempts={failed!r}"
            counts = ind["eat_failure_counts"]
            if not isinstance(counts, dict):
                return False, f"eat_diagnostics_violation: individual {ind_id} eat_failure_counts must be an object"
            total = 0
            for cause, cnt in counts.items():
                if not isinstance(cause, str) or not cause.strip():
                    return False, f"eat_diagnostics_violation: individual {ind_id} invalid cause key {cause!r}"
                if not analyze._is_strict_int(cnt) or cnt < 0:
                    return False, f"eat_diagnostics_violation: individual {ind_id} invalid count {cause}={cnt!r}"
                total += cnt
            if total != failed:
                return False, (
                    f"eat_diagnostics_violation: individual {ind_id} eat_failure_counts sum ({total}) "
                    f"!= failed_eat_attempts ({failed})"
                )
        if "eat_pickups" in ind:
            pickups = ind["eat_pickups"]
            if not analyze._is_strict_int(pickups) or pickups < 0:
                return False, f"eat_diagnostics_violation: individual {ind_id} invalid eat_pickups={pickups!r}"
    return True, "ok"


def validate_recheck_trial_extras(
    report: dict[str, Any],
    *,
    allowed_variant_ids: set[str],
    allowed_seeds: set[int] | None = None,
) -> tuple[bool, str]:
    """Enforce recheck protocol invariants beyond `analyze.validate_trial_report`."""
    vid = report.get("variant_id")
    if vid not in allowed_variant_ids:
        return False, f"foreign_variant: '{vid}' is not in recheck cohort"
    surv = report.get("survivor") or {}
    tele = report.get("gpu_telemetry") or {}
    realized = (report.get("audit") or {}).get("realized") or {}

    seed = surv.get("seed")
    if allowed_seeds is not None and seed not in allowed_seeds:
        return False, f"unexpected_seed: seed={seed} not in expected seeds"
    if surv.get("ticks_requested") != TICKS_REQUIRED:
        return False, f"ticks_mismatch: ticks_requested={surv.get('ticks_requested')}, expected {TICKS_REQUIRED}"
    if tele.get("controlled_gpu_time_ns") != CONTROLLED_GPU_TIME_NS or tele.get("normal_gpu_timing") is not False:
        return False, (
            f"pressure_mismatch: controlled_gpu_time_ns={tele.get('controlled_gpu_time_ns')}, "
            f"normal_gpu_timing={tele.get('normal_gpu_timing')}"
        )

    rej, dec = tele.get("total_rejected_actions"), tele.get("organism_decision_ticks")
    if not analyze._is_strict_int(rej) or rej < 0 or not analyze._is_strict_int(dec) or dec <= 0 or rej > dec:
        return False, f"telemetry_violation: total_rejected_actions={rej}, organism_decision_ticks={dec}"

    mean_debit = tele.get("mean_atp_debit")
    if not analyze._is_finite_number(mean_debit) or float(mean_debit) <= 0.0:
        return False, f"atp_violation: mean_atp_debit={mean_debit} must be > 0 with ATP enabled"
    for k in ("mean_atp_before", "min_atp_before"):
        if not analyze._is_finite_number(tele.get(k)) or float(tele[k]) < 0.0:
            return False, f"atp_violation: invalid {k}={tele.get(k)}"
    if not analyze._is_strict_int(tele.get("atp_bucket_nonzero_count")) or tele["atp_bucket_nonzero_count"] < 0:
        return False, f"atp_violation: invalid atp_bucket_nonzero_count={tele.get('atp_bucket_nonzero_count')}"
    vnext_cfg = realized.get("vnext_config")
    if isinstance(vnext_cfg, dict) and vnext_cfg.get("gated_only_dendritic_atp") is not True:
        return False, f"atp_violation: vnext_config.gated_only_dendritic_atp={vnext_cfg.get('gated_only_dendritic_atp')}"

    return validate_eat_diagnostics(report)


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
    """Strictly validate every non-underscore JSON file and its post filename in `out_dir`."""
    if not out_dir.exists():
        return {"files_checked": 0, "issues": [], "valid_reports": []}
    issues: list[dict[str, Any]] = []
    valid_reports: list[tuple[Path, dict[str, Any]]] = []
    fname_re = _post_filename_regex(expected_tag)
    json_files = sorted(f for f in out_dir.glob("*.json") if not f.name.startswith("_"))

    for f in json_files:
        m = fname_re.match(f.name)
        if not m:
            issues.append({
                "file": f.name,
                "reason": f"mixed_or_invalid_post_filename: '{f.name}' does not match tag '{expected_tag}'",
            })
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append({"file": f.name, "reason": f"json_parse_error: {exc}"})
            continue
        ok, reason = analyze.validate_trial_report(
            data,
            expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
            expected_audit_by_id=audit_by_id,
            control_id=CONTROL_ID,
        )
        if not ok:
            issues.append({"file": f.name, "reason": reason})
            continue
        ok_extra, reason_extra = validate_recheck_trial_extras(
            data, allowed_variant_ids=allowed_variant_ids, allowed_seeds=allowed_seeds
        )
        if not ok_extra:
            issues.append({"file": f.name, "reason": reason_extra})
            continue

        # Ensure filename tokens match the verified JSON payload (prevents renamed/mismatched files).
        surv = data["survivor"]
        adapter_slug = colab_ops.adapter_slug(surv["hardware"]["adapter_name"])
        if (
            m.group("vid") != data["variant_id"]
            or int(m.group("seed")) != int(surv["seed"])
            or int(m.group("ticks")) != TICKS_REQUIRED
            or int(m.group("ctrl")) != CONTROLLED_GPU_TIME_NS
            or (m.group("slug") is not None and m.group("slug") != adapter_slug)
        ):
            issues.append({
                "file": f.name,
                "reason": (
                    f"filename_payload_mismatch: file='{f.name}' vs "
                    f"variant={data['variant_id']} seed={surv['seed']} adapter_slug={adapter_slug}"
                ),
            })
            continue
        valid_reports.append((f, data))
    return {"files_checked": len(json_files), "issues": issues, "valid_reports": valid_reports}


def load_manifest(out_dir: Path) -> dict[str, Any]:
    manifest_path = out_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise RecheckValidationError(f"Missing required {MANIFEST_FILENAME} in {out_dir.name}; unmanifested directory blocked.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RecheckValidationError(f"Corrupt {MANIFEST_FILENAME}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise RecheckValidationError(f"Invalid manifest schema: {manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__}")
    mode = manifest.get("mode")
    if mode not in MODES:
        raise RecheckValidationError(f"Invalid or missing manifest mode: {mode!r}")
    if manifest.get("checkpoint_sha256") != analyze.EXPECTED_R83_SHA256:
        raise RecheckValidationError(f"Manifest checkpoint_sha256 mismatch: {manifest.get('checkpoint_sha256')}")
    for key in ("binary_gz_name", "binary_gz_sha256", "binary_uncompressed_sha256", "filename_tag", "remote_stage_name"):
        val = manifest.get(key)
        if not isinstance(val, str) or not val.strip():
            raise RecheckValidationError(f"Manifest missing required pinned field '{key}'.")
    expected_tag = make_filename_tag(mode, manifest["binary_gz_sha256"])
    if manifest["filename_tag"] != expected_tag or manifest["remote_stage_name"] != expected_tag:
        raise RecheckValidationError(f"Manifest tag/stage mismatch for mode={mode} and binary hash.")
    if manifest.get("protocol") != _expected_protocol_dict():
        raise RecheckValidationError("Manifest protocol mismatch.")
    if not isinstance(manifest.get("selected_variant_ids"), list) or not manifest["selected_variant_ids"]:
        raise RecheckValidationError("Manifest missing non-empty selected_variant_ids.")
    if not isinstance(manifest.get("selected_seeds"), list) or not manifest["selected_seeds"]:
        raise RecheckValidationError("Manifest missing non-empty selected_seeds.")
    return manifest


def verify_or_init_manifest(
    out_dir: Path,
    *,
    mode: str,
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
    """Create or verify pinned `_recheck_manifest.json`, blocking mode/build/alias/pre-dir mixing."""
    _validate_mode(mode)
    manifest_path = out_dir / MANIFEST_FILENAME
    tag = make_filename_tag(mode, binary_gz_sha256)
    pre_fp = _path_fingerprint(pre_dir) if pre_dir is not None else None
    meta = MODE_META[mode]

    if not manifest_path.exists():
        if out_dir.exists():
            stray = sorted(f.name for f in out_dir.glob("*.json") if not f.name.startswith("_"))
            if stray:
                raise RecheckValidationError(
                    f"Output dir already contains {len(stray)} trial JSON(s) (e.g. {stray[:3]}) without {MANIFEST_FILENAME}."
                )
        out_dir.mkdir(parents=True, exist_ok=True)
        now = utc_now_iso()
        manifest: dict[str, Any] = {
            "schema": MANIFEST_SCHEMA,
            "schema_version": 1,
            "mode": mode,
            "cohort_kind": meta["cohort_kind"],
            "isolated_speech_evidence": meta["isolated_speech_evidence"],
            "distinct_from_main_stages": ["stage2b", "stage2c", "stage3"],
            "scope_note": meta["scope_note"],
            "created_utc": now,
            "updated_utc": now,
            "binary_gz_name": binary_gz.name,
            "binary_gz_sha256": binary_gz_sha256,
            "binary_uncompressed_sha256": binary_uncompressed_sha256,
            "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
            "audit_name": cohort["audit_name"],
            "audit_sha256": cohort["audit_sha256"],
            "pre_dir_name": pre_dir.name if pre_dir is not None else None,
            "pre_dir_id": pre_fp,
            "pre_binary_reference": pre_binary_info or {},
            "filename_tag": tag,
            "remote_stage_name": tag,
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
    if manifest["mode"] != mode:
        raise RecheckValidationError(
            f"Mode mixing blocked: directory is pinned to mode={manifest['mode']!r}, requested {mode!r}."
        )
    if manifest["binary_gz_sha256"] != binary_gz_sha256 or manifest["binary_uncompressed_sha256"] != binary_uncompressed_sha256:
        raise RecheckValidationError(
            "Build mixing blocked: pinned binary SHA-256 differs from current binary; use a new output directory."
        )
    if manifest.get("audit_sha256") != cohort["audit_sha256"]:
        raise RecheckValidationError("Stale/mixed resume blocked: variant_audit.json SHA-256 changed.")
    if pre_fp is not None and manifest.get("pre_dir_id") is not None and manifest["pre_dir_id"] != pre_fp:
        raise RecheckValidationError("Pre-dir mixing blocked: pinned pre_dir differs from requested pre_dir.")
    if bool(manifest.get("skip_alias")) != bool(skip_alias):
        raise RecheckValidationError(
            f"Alias policy mixing blocked: manifest skip_alias={manifest.get('skip_alias')}, requested {bool(skip_alias)}."
        )

    existing_allowed = set(manifest["selected_variant_ids"])
    audit_check = _audit_post_dir_files(
        out_dir,
        expected_tag=manifest["filename_tag"],
        audit_by_id=cohort["audit_by_id"],
        allowed_variant_ids=existing_allowed,
        allowed_seeds=set(STAGE2A_SEEDS),
    )
    if audit_check["issues"]:
        raise RecheckValidationError(
            f"Refusing to resume over {len(audit_check['issues'])} invalid/mixed file(s): {audit_check['issues'][:5]}"
        )
    _, diag = analyze.load_trials_with_diagnostics([out_dir], expected_audit_by_id=cohort["audit_by_id"])
    if diag["key_conflict_count"] > 0:
        raise RecheckValidationError(f"Refusing to resume over {diag['key_conflict_count']} conflicting duplicate(s).")

    merged_seeds = list(manifest["selected_seeds"]) + [s for s in seeds if s not in manifest["selected_seeds"]]
    merged_variants = list(manifest["selected_variant_ids"]) + [
        v for v in cohort["selected_variant_ids"] if v not in manifest["selected_variant_ids"]
    ]
    manifest["selected_seeds"] = merged_seeds
    manifest["selected_variant_ids"] = merged_variants
    manifest["updated_utc"] = utc_now_iso()
    if session_record is not None:
        manifest["session_history"] = list(manifest.get("session_history", [])) + [session_record]
    colab_ops._atomic_write_json(manifest_path, manifest)
    return manifest


def validate_session_state(
    state_file: Path,
    *,
    binary_gz: Path | None,
    mode: str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Strictly validate an already-initialized separate Colab session state JSON and local SSH key."""
    if not state_file.is_file():
        raise RecheckValidationError(
            f"Session state file not found: {state_file.name}. Initialize a separate GPU session via colab_ops.py start-gpu."
        )
    try:
        info = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RecheckValidationError(f"Corrupt session state JSON: {exc}") from exc
    if not isinstance(info, dict):
        raise RecheckValidationError("Malformed session state: root must be a JSON object.")
    for req in ("session", "key", "checkpoint_sha256"):
        val = info.get(req)
        if not isinstance(val, str) or not val.strip():
            raise RecheckValidationError(f"Malformed session state: missing or invalid '{req}'.")
    if info["checkpoint_sha256"] != analyze.EXPECTED_R83_SHA256:
        raise RecheckValidationError(
            f"Session state checkpoint_sha256={info['checkpoint_sha256']} != expected {analyze.EXPECTED_R83_SHA256}"
        )
    hw = info.get("hardware")
    if hw is not None:
        if not isinstance(hw, dict):
            raise RecheckValidationError("Malformed session state: 'hardware' must be a JSON object.")
        aname = hw.get("adapter_name")
        if aname is not None and (not isinstance(aname, str) or not aname.strip()):
            raise RecheckValidationError("Malformed session state: invalid hardware.adapter_name.")
    if mode is not None and info.get("recheck_mode") is not None and info.get("recheck_mode") != mode:
        raise RecheckValidationError(
            f"Session state mode mismatch: state pinned to {info.get('recheck_mode')!r}, requested {mode!r}."
        )

    key_path = Path(info["key"])
    if not key_path.is_file() or key_path.stat().st_size == 0:
        raise RecheckValidationError(
            f"Inactive/missing credentials: SSH key file missing or empty ({key_path.name})."
        )

    state_bin_raw = info.get("binary_gz")
    if state_bin_raw is not None and (not isinstance(state_bin_raw, str) or not state_bin_raw.strip()):
        raise RecheckValidationError("Malformed session state: invalid 'binary_gz' field.")
    if binary_gz is None:
        if not state_bin_raw:
            raise RecheckValidationError("No --binary-gz provided and session state lacks 'binary_gz'.")
        resolved_bin = Path(state_bin_raw)
    else:
        resolved_bin = binary_gz
        if state_bin_raw:
            state_bin = Path(state_bin_raw)
            if _norm_path(state_bin) != _norm_path(resolved_bin):
                if state_bin.is_file() and resolved_bin.is_file():
                    if colab_ops.sha256_file(state_bin) != colab_ops.sha256_file(resolved_bin):
                        raise RecheckValidationError("Session state binary_gz SHA-256 does not match --binary-gz.")
                else:
                    raise RecheckValidationError(
                        "Session state binary_gz differs from --binary-gz and could not be verified by SHA-256."
                    )
    return info, resolved_bin


def verify_active_colab_credentials(session_name: str) -> None:
    """Fail closed if Colab CLI credentials are inactive or the target session is not active."""
    active = colab_ops.list_active_colab_sessions()
    if active is None:
        raise RecheckValidationError(
            "Inactive Colab credentials or CLI unavailable: `colab sessions` failed."
        )
    if session_name not in active:
        raise RecheckValidationError(
            f"Session '{session_name}' is not active in `colab sessions` (stopped, expired, or wrong credentials)."
        )


def verify_remote_session_artifacts(
    session_name: str,
    key_path: Path,
    *,
    expected_binary_uncompressed_sha256: str,
    expected_checkpoint_sha256: str,
    remote_stage_name: str,
) -> dict[str, Any]:
    """Verify remote binary SHA-256, checkpoint SHA-256, and zero foreign/nested experiment processes."""
    cmd = (
        "bin_sha=$(sha256sum /content/work/r83_arch_experiment 2>/dev/null | awk '{print $1}'); "
        "ckpt_sha=$(sha256sum /dev/shm/r83.alife-checkpoint 2>/dev/null | awk '{print $1}'); "
        f"my_pid=$(cat /content/work/logs/{remote_stage_name}/driver.pid 2>/dev/null || echo 0); "
        "my_alive=0; if [ \"$my_pid\" -gt 0 ] && kill -0 \"$my_pid\" 2>/dev/null; then my_alive=1; fi; "
        # The SSH shell's own command line contains the binary path several
        # times. Match the executable at argv[0], not the probe itself.
        "active_procs=$(pgrep -fc '^/content/work/r83_arch_experiment( |$)' 2>/dev/null || true); "
        "echo \"BIN_SHA256=$bin_sha\"; echo \"CKPT_SHA256=$ckpt_sha\"; "
        "echo \"MY_STAGE_ALIVE=$my_alive\"; echo \"ACTIVE_PROCS=$active_procs\""
    )
    res = colab_ops.run_ssh(session_name, key_path, cmd, capture=True, retries=3, timeout=60)
    kv = dict(
        (k.strip(), v.strip())
        for line in res.stdout.decode("utf-8", errors="replace").splitlines()
        if "=" in line
        for k, v in [line.split("=", 1)]
    )
    remote_bin_sha = kv.get("BIN_SHA256", "")
    remote_ckpt_sha = kv.get("CKPT_SHA256", "")
    my_stage_alive = kv.get("MY_STAGE_ALIVE") == "1"
    try:
        active_procs = int(kv.get("ACTIVE_PROCS", ""))
        if active_procs < 0:
            raise ValueError("negative")
    except ValueError as exc:
        raise RecheckValidationError(f"Malformed remote process probe output: {kv!r}") from exc

    if remote_bin_sha != expected_binary_uncompressed_sha256:
        raise RecheckValidationError(
            f"Remote binary SHA-256 mismatch on {session_name}: got {remote_bin_sha or '<missing>'}, "
            f"expected {expected_binary_uncompressed_sha256}."
        )
    if remote_ckpt_sha != expected_checkpoint_sha256:
        raise RecheckValidationError(
            f"Remote checkpoint SHA-256 mismatch on {session_name}: got {remote_ckpt_sha or '<missing>'}, "
            f"expected {expected_checkpoint_sha256}."
        )
    if (not my_stage_alive) and active_procs > 0:
        raise RecheckValidationError(
            f"Session {session_name} already has {active_procs} active r83_arch_experiment process(es) "
            f"outside stage '{remote_stage_name}'; refusing to interfere."
        )
    return {
        "remote_binary_sha256": remote_bin_sha,
        "remote_checkpoint_sha256": remote_ckpt_sha,
        "my_stage_alive": my_stage_alive,
        "active_procs": active_procs,
    }


def extract_trial_record(report: dict[str, Any], *, source_file: str) -> dict[str, Any]:
    """Extend `analyze.extract_trial_metrics` with rejected-decision, extinction, eat diagnostics, and signature."""
    rec = analyze.extract_trial_metrics(report, source_file=source_file)
    tele = report["gpu_telemetry"]
    surv = report["survivor"]
    rej, dec = int(tele["total_rejected_actions"]), int(tele["organism_decision_ticks"])
    rec["total_rejected_actions"] = float(rej)
    rec["organism_decision_ticks"] = float(dec)
    rec["rejected_decision_rate"] = float(rej) / float(dec)
    rec["extinct"] = 1.0 if surv.get("extinct_at_tick") is not None else 0.0
    rec["factorized_motor_channels"] = parse_motor_channels(
        ((report.get("audit") or {}).get("realized") or {}).get("factorized_motor_channels")
    )

    inds = list(surv.get("individuals", {}).values())
    rec["failed_eat_attempts"] = sum(int(p.get("failed_eat_attempts", 0)) for p in inds)
    has_counts = any("eat_failure_counts" in p for p in inds)
    has_pickups = any("eat_pickups" in p for p in inds)
    causes: dict[str, int] = defaultdict(int)
    if has_counts:
        for p in inds:
            for cause, cnt in (p.get("eat_failure_counts") or {}).items():
                if int(cnt) > 0:
                    causes[cause] += int(cnt)
    rec["eat_failure_counts"] = dict(sorted(causes.items())) if has_counts else None
    rec["eat_pickups"] = sum(int(p.get("eat_pickups", 0)) for p in inds) if has_pickups else None
    rec["_signature"] = analyze.deterministic_outcome_signature(report)
    return rec


def _signature_diffs(
    sig_a: dict[str, Any],
    sig_b: dict[str, Any],
    *,
    ignore_keys: set[str] | None = None,
    cross_build_optional_eat_diag: bool = False,
    tol: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Compare deterministic signatures.

    When `cross_build_optional_eat_diag=True`, `sig_a` is old (pre) and `sig_b` is new (post):
    ONLY `eat_failure_counts` and `eat_pickups` on an individual are excluded when absent in old.
    """
    ignored = ignore_keys or set()
    diff_fields: list[str] = []
    for k in sorted((set(sig_a) | set(sig_b)) - ignored):
        va, vb = sig_a.get(k), sig_b.get(k)
        if k == "individuals" and cross_build_optional_eat_diag and isinstance(va, dict) and isinstance(vb, dict):
            if set(va) != set(vb):
                diff_fields.append(k)
                continue
            ind_ok = True
            for ind_id in va:
                ia, ib = va[ind_id], vb[ind_id]
                if not isinstance(ia, dict) or not isinstance(ib, dict):
                    if not analyze._values_match_float_tol(ia, ib, tol=tol):
                        ind_ok = False
                        break
                    continue
                ib_cmp = {
                    fld: val for fld, val in ib.items() if not (fld in EAT_DIAG_FIELDS and fld not in ia)
                }
                if not analyze._values_match_float_tol(ia, ib_cmp, tol=tol):
                    ind_ok = False
                    break
            if not ind_ok:
                diff_fields.append(k)
        elif not analyze._values_match_float_tol(va, vb, tol=tol):
            diff_fields.append(k)
    return (len(diff_fields) == 0), diff_fields


def _load_post_strict(
    post_dir: Path,
    *,
    manifest: dict[str, Any],
    cohort: dict[str, Any],
    seeds: list[int],
    expected_variant_ids: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    if manifest.get("audit_sha256") != cohort["audit_sha256"]:
        raise RecheckValidationError("Audit SHA-256 mismatch between manifest and supplied variant_audit.json.")
    allowed_all = set(manifest["selected_variant_ids"])
    file_audit = _audit_post_dir_files(
        post_dir,
        expected_tag=manifest["filename_tag"],
        audit_by_id=cohort["audit_by_id"],
        allowed_variant_ids=allowed_all,
        allowed_seeds=set(STAGE2A_SEEDS),
    )
    if file_audit["issues"]:
        raise RecheckValidationError(
            f"Post dir failed strict validation ({len(file_audit['issues'])} issue(s)): {file_audit['issues'][:5]}"
        )
    rows, diag = analyze.load_trials_with_diagnostics(
        [post_dir], expected_audit_by_id=cohort["audit_by_id"], control_id=CONTROL_ID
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
        raise RecheckValidationError(f"Post dir failed strict completeness/integrity check: {json.dumps(cov, indent=2)}")

    report_by_file = {str(p): data for p, data in file_audit["valid_reports"]}
    target_set = set(expected_variant_ids)
    seed_set = set(seeds)
    enriched = [
        extract_trial_record(report_by_file[r["source_file"]], source_file=r["source_file"])
        for r in rows
        if r["variant_id"] in target_set and int(r["seed"]) in seed_set
    ]
    return enriched, diag, cov


def _load_pre_strict(
    pre_dir: Path,
    *,
    cohort: dict[str, Any],
    seeds: list[int],
    expected_variant_ids: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read-only strict loader for target variants + control in original Stage 2A archive."""
    if not pre_dir.is_dir():
        raise RecheckValidationError(f"Pre-fix directory not found: {pre_dir.name}")
    target_set, seed_set = set(expected_variant_ids), set(seeds)
    audit_by_id = cohort["audit_by_id"]
    known_prefixes = tuple(f"{vid}__" for vid in audit_by_id)
    target_prefixes = tuple(f"{vid}__" for vid in target_set)

    issues: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    seen_slot: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    records: list[dict[str, Any]] = []
    exact_dups = 0
    files_scanned = 0
    target_scanned = 0

    for f in sorted(pre_dir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        files_scanned += 1
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            if f.name.startswith(target_prefixes) or not f.name.startswith(known_prefixes):
                issues.append({"file": f.name, "reason": f"json_parse_error: {exc}"})
            continue
        if not isinstance(data, dict):
            if f.name.startswith(target_prefixes) or not f.name.startswith(known_prefixes):
                issues.append({"file": f.name, "reason": "non_object_json"})
            continue

        vid = data.get("variant_id")
        surv = data.get("survivor") if isinstance(data.get("survivor"), dict) else {}
        if vid not in target_set or surv.get("seed") not in seed_set:
            continue
        target_scanned += 1

        ok, reason = analyze.validate_trial_report(
            data,
            expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
            expected_audit_by_id=audit_by_id,
            control_id=CONTROL_ID,
        )
        if not ok:
            issues.append({"file": f.name, "variant_id": vid, "seed": surv.get("seed"), "reason": reason})
            continue
        ok_extra, reason_extra = validate_recheck_trial_extras(
            data, allowed_variant_ids=target_set, allowed_seeds=seed_set
        )
        if not ok_extra:
            issues.append({"file": f.name, "variant_id": vid, "seed": surv.get("seed"), "reason": reason_extra})
            continue

        rec = extract_trial_record(data, source_file=str(f))
        slot = analyze.trial_slot_key(data)
        if slot in seen_slot:
            prev_rec, prev_sig = seen_slot[slot]
            same, diffs = _signature_diffs(prev_sig, rec["_signature"], tol=1e-6)
            if not same:
                conflicts.append({
                    "file": f.name,
                    "first_file": Path(prev_rec["source_file"]).name,
                    "variant_id": vid,
                    "seed": rec["seed"],
                    "adapter_name": rec["adapter_name"],
                    "diff_fields": diffs,
                })
            else:
                exact_dups += 1
            continue
        seen_slot[slot] = (rec, rec["_signature"])
        records.append(rec)

    if issues or conflicts:
        raise RecheckValidationError(
            f"Pre-fix dir failed strict validation (issues={len(issues)}, conflicts={len(conflicts)}): "
            f"issues={issues[:5]}, conflicts={conflicts[:5]}"
        )

    ctrl_devs: dict[int, set[str]] = defaultdict(set)
    var_devs: dict[tuple[str, int], set[str]] = defaultdict(set)
    for r in records:
        if r["variant_id"] == CONTROL_ID:
            ctrl_devs[r["seed"]].add(r["adapter_name"])
        else:
            var_devs[(r["variant_id"], r["seed"])].add(r["adapter_name"])

    missing_controls = [s for s in seeds if not ctrl_devs.get(s)]
    missing_pairs, unpaired_pairs = [], []
    for vid in expected_variant_ids:
        if vid == CONTROL_ID:
            continue
        for s in seeds:
            vds, cds = var_devs.get((vid, s), set()), ctrl_devs.get(s, set())
            if vds & cds:
                continue
            (unpaired_pairs if vds else missing_pairs).append([vid, s])

    pre_cov = {
        "complete": not (missing_controls or missing_pairs or unpaired_pairs),
        "files_scanned": files_scanned,
        "target_files_scanned": target_scanned,
        "target_valid_records": len(records),
        "exact_duplicate_count": exact_dups,
        "missing_control_seeds": missing_controls,
        "missing_pair_count": len(missing_pairs),
        "missing_pairs_sample": missing_pairs[:20],
        "unpaired_pair_count": len(unpaired_pairs),
        "unpaired_pairs_sample": unpaired_pairs[:20],
    }
    if not pre_cov["complete"]:
        raise RecheckValidationError(f"Pre-fix dir incomplete or unpaired for seeds={seeds}: {json.dumps(pre_cov, indent=2)}")
    return records, pre_cov


def _index_by_vs(records: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, dict[str, Any]]]:
    idx: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        idx[(r["variant_id"], int(r["seed"]))][r["adapter_name"]] = r
    return idx


def _pick_adapter_pair(
    a_map: dict[str, dict[str, Any]],
    b_map: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    shared = sorted(set(a_map) & set(b_map))
    if shared:
        dev = shared[0]
        return a_map[dev], b_map[dev]
    return a_map[sorted(a_map)[0]], b_map[sorted(b_map)[0]]


def _compact_snapshot(r: dict[str, Any]) -> dict[str, Any]:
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
        "failed_eat_attempts": int(r["failed_eat_attempts"]),
        "eat_pickups": r["eat_pickups"],
        "eat_failure_counts": r["eat_failure_counts"],
    }


def _metric_delta_dict(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in CORE_METRICS:
        d = float(a[m]) - float(b[m])
        out[m] = int(round(d)) if m in INT_METRICS else round(d, 6)
    return out


def _summarize_eat_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    causes: dict[str, int] = defaultdict(int)
    n_counts = 0
    n_pickups = 0
    pickups_tot = 0
    failed_tot = 0
    for r in rows:
        failed_tot += int(r["failed_eat_attempts"])
        if r["eat_failure_counts"] is not None:
            n_counts += 1
            for c, cnt in r["eat_failure_counts"].items():
                causes[c] += int(cnt)
        if r["eat_pickups"] is not None:
            n_pickups += 1
            pickups_tot += int(r["eat_pickups"])
    return {
        "n_trials": len(rows),
        "failed_eat_attempts_total": failed_tot,
        "trials_with_failure_counts": n_counts,
        "trials_with_pickups": n_pickups,
        "eat_pickups_total": pickups_tot if n_pickups > 0 else None,
        "eat_failure_cause_totals": dict(sorted(causes.items())) if n_counts > 0 else None,
    }


def _summarize_group_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    tot_rej = sum(int(round(r["total_rejected_actions"])) for r in rows)
    tot_dec = sum(int(round(r["organism_decision_ticks"])) for r in rows)
    rates = [r["rejected_decision_rate"] for r in rows]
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
        "extinct_at_ticks": [r["extinct_at_tick"] for r in rows if r["extinct_at_tick"] is not None],
        "graduation_passes": int(round(sum(r["graduation_passed"] for r in rows))),
        "graduation_rate": round(sum(r["graduation_passed"] for r in rows) / n, 4),
        "gen2_mean": round(sum(r["gen2_born"] for r in rows) / n, 3),
        "gen2_total": int(round(sum(r["gen2_born"] for r in rows))),
        "gen3_mean": round(sum(r["gen3_born"] for r in rows) / n, 3),
        "gen3_total": int(round(sum(r["gen3_born"] for r in rows))),
        "alive_mean": round(sum(r["alive_at_end"] for r in rows) / n, 3),
        "alive_total": int(round(sum(r["alive_at_end"] for r in rows))),
        "eat_diagnostics": _summarize_eat_diagnostics(rows),
    }


def _summarize_paired_core(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in CORE_METRICS:
        av, bv = [float(r[m]) for r in a_rows], [float(r[m]) for r in b_rows]
        diffs = [a - b for a, b in zip(av, bv)]
        stat = analyze.summarize_paired_metric(av, bv, higher_is_better=(m not in LOWER_IS_BETTER))
        stat.update({
            "min_diff": round(min(diffs), 6),
            "max_diff": round(max(diffs), 6),
            "a_total": round(sum(av), 4),
            "b_total": round(sum(bv), 4),
            "delta_total": round(sum(diffs), 4),
        })
        out[m] = stat
    a_rej, a_dec = sum(r["total_rejected_actions"] for r in a_rows), sum(r["organism_decision_ticks"] for r in a_rows)
    b_rej, b_dec = sum(r["total_rejected_actions"] for r in b_rows), sum(r["organism_decision_ticks"] for r in b_rows)
    out["pooled_rejected_rate"] = {
        "a_rate": round(a_rej / a_dec, 6) if a_dec > 0 else 0.0,
        "b_rate": round(b_rej / b_dec, 6) if b_dec > 0 else 0.0,
        "delta": round((a_rej / a_dec) - (b_rej / b_dec), 6) if (a_dec > 0 and b_dec > 0) else 0.0,
    }
    return out


def _check_within_build_concordance(
    label: str,
    idx: dict[tuple[str, int], dict[str, dict[str, Any]]],
    variant_ids: list[str],
    seeds: list[int],
) -> list[dict[str, Any]]:
    """Verify multiple adapters within the same build agree on deterministic outcomes."""
    mismatches: list[dict[str, Any]] = []
    for vid in variant_ids:
        for s in seeds:
            dev_map = idx.get((vid, s), {})
            devs = sorted(dev_map)
            if len(devs) <= 1:
                continue
            ref = dev_map[devs[0]]
            for other in devs[1:]:
                ok, diffs = _signature_diffs(ref["_signature"], dev_map[other]["_signature"], tol=1e-6)
                if not ok:
                    mismatches.append({
                        "kind": f"{label}_cross_device_mismatch",
                        "variant_id": vid,
                        "seed": s,
                        "adapters": [devs[0], other],
                        "diff_fields": diffs,
                        "message": f"BLOCKING: {label} {vid} seed {s} diverged across adapters {devs[0]} vs {other}: {diffs}",
                    })
    return mismatches


def analyze_paired_recheck(
    post_dir: Path,
    pre_dir: Path,
    *,
    mode: str | None = None,
    audit_path: Path | None = None,
    variants: str | list[str] | None = None,
    seeds: list[int] | None = None,
    skip_alias: bool | None = None,
    require_same_adapter_pre_post: bool = False,
    out_json: Path | None = None,
    out_md: Path | None = None,
    fail_on_blocking: bool = False,
) -> dict[str, Any]:
    """Run strict offline verification and paired descriptive analysis for `vocal` or `gameplay` mode."""
    eff_audit = audit_path if audit_path is not None else default_audit_path()
    validate_isolation_paths(out_dir=post_dir, pre_dir=pre_dir)
    _guard_output_file(out_json, pre_dir=pre_dir)
    _guard_output_file(out_md, pre_dir=pre_dir)

    manifest = load_manifest(post_dir)
    eff_mode = manifest["mode"] if mode is None else _validate_mode(mode)
    if eff_mode != manifest["mode"]:
        raise RecheckValidationError(
            f"Mode mixing blocked: manifest is pinned to mode={manifest['mode']!r}, requested {eff_mode!r}."
        )
    man_skip = bool(manifest.get("skip_alias", False))
    if skip_alias is not None and bool(skip_alias) != man_skip:
        raise RecheckValidationError(
            f"Alias policy mismatch: manifest skip_alias={man_skip}, requested skip_alias={bool(skip_alias)}."
        )
    eff_skip_alias = man_skip
    eff_seeds = parse_seeds_arg(seeds if seeds is not None else manifest["selected_seeds"])

    req_variants = parse_variants_arg(variants)
    man_variants = list(manifest["selected_variant_ids"])
    if req_variants is not None:
        unmanifested = [v for v in req_variants if v not in set(man_variants)]
        if unmanifested:
            raise RecheckValidationError(
                f"Requested variant(s) not present in pinned manifest: {unmanifested}"
            )
        eff_variants: list[str] | None = req_variants
    else:
        eff_variants = man_variants

    cohort = select_cohort(eff_audit, mode=eff_mode, variants=eff_variants, skip_alias=eff_skip_alias)
    expected_ids = cohort["selected_variant_ids"]

    post_records, post_diag, post_cov = _load_post_strict(
        post_dir, manifest=manifest, cohort=cohort, seeds=eff_seeds, expected_variant_ids=expected_ids
    )
    pre_records, pre_cov = _load_pre_strict(
        pre_dir, cohort=cohort, seeds=eff_seeds, expected_variant_ids=expected_ids
    )

    post_rows_clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in post_records]
    post_paired_cohort = analyze.analyze_paired_cohort(
        post_rows_clean,
        diagnostics=post_diag,
        control_id=CONTROL_ID,
        expected_ticks=TICKS_REQUIRED,
        expected_controlled_gpu_time_ns=CONTROLLED_GPU_TIME_NS,
        require_within_device=True,
        seed_subset=set(eff_seeds),
        fail_on_key_conflicts=True,
    )

    post_idx, pre_idx = _index_by_vs(post_records), _index_by_vs(pre_records)
    blocking_issues: list[dict[str, Any]] = []

    # 1. Non-vocal baseline check on observed control_r83 trials.
    ctrl_ch_obs = {
        tuple(r["factorized_motor_channels"])
        for s in eff_seeds
        for r in list(post_idx[(CONTROL_ID, s)].values()) + list(pre_idx[(CONTROL_ID, s)].values())
    }
    nv_ok = all("Vocal" not in ch for ch in ctrl_ch_obs) and cohort["non_vocal_baseline_check"]["passed"]
    non_vocal_baseline = {
        "control_id": CONTROL_ID,
        "observed_motor_channels": [list(ch) for ch in sorted(ctrl_ch_obs)],
        "has_vocal_channel": any("Vocal" in ch for ch in ctrl_ch_obs),
        "passed": nv_ok,
        "blocking": not nv_ok,
    }
    if not nv_ok:
        blocking_issues.append({"kind": "non_vocal_baseline_violation", "message": "control_r83 unexpectedly has Vocal channel."})

    # 2. Within-build cross-device concordance (e.g. real T4 vs L4 controls in Stage 2A or multi-VM post).
    concordance_issues = (
        _check_within_build_concordance("post", post_idx, expected_ids, eff_seeds)
        + _check_within_build_concordance("pre", pre_idx, expected_ids, eff_seeds)
    )
    blocking_issues.extend(concordance_issues)

    # 3. Control pre-vs-post summary (and unchanged-biology gate in vocal mode).
    cross_adapter_pairs: list[dict[str, Any]] = []
    pre_ctrl_rows, post_ctrl_rows, ctrl_per_seed = [], [], []
    for s in eff_seeds:
        pre_c, post_c = _pick_adapter_pair(pre_idx[(CONTROL_ID, s)], post_idx[(CONTROL_ID, s)])
        pre_ctrl_rows.append(pre_c)
        post_ctrl_rows.append(post_c)
        same_dev = pre_c["adapter_name"] == post_c["adapter_name"]
        if not same_dev:
            cross_adapter_pairs.append({
                "variant_id": CONTROL_ID, "seed": s, "pre_adapter": pre_c["adapter_name"], "post_adapter": post_c["adapter_name"]
            })
        bio_match, diff_fields = _signature_diffs(
            pre_c["_signature"], post_c["_signature"], cross_build_optional_eat_diag=True, tol=1e-6
        )
        ctrl_per_seed.append({
            "seed": s,
            "pre_adapter": pre_c["adapter_name"],
            "post_adapter": post_c["adapter_name"],
            "same_adapter": same_dev,
            "biological_outcomes_match": bio_match,
            "diff_fields": diff_fields,
            "pre": _compact_snapshot(pre_c),
            "post": _compact_snapshot(post_c),
            "delta_post_minus_pre": _metric_delta_dict(post_c, pre_c),
        })

    # 4. Per-setting paired comparisons (within-device inside each build + same-seed pre vs post).
    per_setting: dict[str, Any] = {}
    post_rows_by_vid: dict[str, list[dict[str, Any]]] = {}
    pre_rows_by_vid: dict[str, list[dict[str, Any]]] = {}

    for spec in cohort["non_control_specs"]:
        vid = spec["id"]
        is_alias = vid in cohort["included_clamp_aliases"]
        v_post, c_post, v_pre, c_pre, seed_rows = [], [], [], [], []
        for s in eff_seeds:
            sh_post = sorted(set(post_idx[(vid, s)]) & set(post_idx[(CONTROL_ID, s)]))
            sh_pre = sorted(set(pre_idx[(vid, s)]) & set(pre_idx[(CONTROL_ID, s)]))
            if not sh_post or not sh_pre:
                raise RecheckValidationError(f"Unpaired variant '{vid}' on seed {s} within build.")
            common = sorted(set(sh_post) & set(sh_pre))
            post_dev = common[0] if common else sh_post[0]
            pre_dev = common[0] if common else sh_pre[0]
            pv, pc = post_idx[(vid, s)][post_dev], post_idx[(CONTROL_ID, s)][post_dev]
            rv, rc = pre_idx[(vid, s)][pre_dev], pre_idx[(CONTROL_ID, s)][pre_dev]
            same_dev = pre_dev == post_dev
            if not same_dev:
                cross_adapter_pairs.append({
                    "variant_id": vid, "seed": s, "pre_adapter": pre_dev, "post_adapter": post_dev
                })
            bio_match, diff_fields = _signature_diffs(
                rv["_signature"], pv["_signature"], cross_build_optional_eat_diag=True, tol=1e-6
            )
            v_post.append(pv)
            c_post.append(pc)
            v_pre.append(rv)
            c_pre.append(rc)
            seed_rows.append({
                "seed": s,
                "pre_adapter": pre_dev,
                "post_adapter": post_dev,
                "same_adapter": same_dev,
                "biological_outcomes_match": bio_match,
                "diff_fields": diff_fields,
                "pre": _compact_snapshot(rv),
                "post": _compact_snapshot(pv),
                "post_control": _compact_snapshot(pc),
                "delta_post_minus_pre": _metric_delta_dict(pv, rv),
                "delta_post_minus_post_control": _metric_delta_dict(pv, pc),
            })

        post_rows_by_vid[vid], pre_rows_by_vid[vid] = v_post, v_pre
        per_setting[vid] = {
            "variant_id": vid,
            "role": cohort["role_by_id"][vid],
            "domain": spec["domain"],
            "group": spec["group"],
            "edits": spec["edits"],
            "factorized_motor_channels": cohort["channels_by_id"][vid],
            "audit_status": cohort["audit_by_id"][vid].get("status"),
            "phenotype_hash": (cohort["audit_by_id"][vid].get("realized") or {}).get("phenotype_hash"),
            "is_phenotype_duplicate": is_alias,
            "phenotype_canonical_id": cohort["included_clamp_aliases"].get(vid),
            "counted_as_independent_evidence": not is_alias,
            "n_seeds": len(eff_seeds),
            "seeds": list(eff_seeds),
            "pre_adapters": sorted({r["adapter_name"] for r in v_pre}),
            "post_adapters": sorted({r["adapter_name"] for r in v_post}),
            "all_same_adapter_pre_post": all(r["same_adapter"] for r in seed_rows),
            "all_biological_outcomes_match": all(r["biological_outcomes_match"] for r in seed_rows),
            "pre_summary": _summarize_group_rows(v_pre),
            "post_summary": _summarize_group_rows(v_post),
            "post_minus_pre": _summarize_paired_core(v_post, v_pre),
            "post_minus_post_control": _summarize_paired_core(v_post, c_post),
            "pre_minus_pre_control": _summarize_paired_core(v_pre, c_pre),
            "per_seed": seed_rows,
        }

    # 5. Unchanged-biology gate (--mode vocal ONLY: control_r83 + every non-Vocal control).
    unchanged_per_setting: dict[str, Any] = {}
    if MODE_META[eff_mode]["require_unchanged_non_vocal"]:
        unchanged_ok = True
        for vid in cohort["unchanged_required_ids"]:
            seed_entries = ctrl_per_seed if vid == CONTROL_ID else per_setting[vid]["per_seed"]
            setting_ok = all(row["biological_outcomes_match"] for row in seed_entries)
            unchanged_per_setting[vid] = {
                "passed": setting_ok,
                "n_seeds_checked": len(seed_entries),
                "mismatched_seeds": [r["seed"] for r in seed_entries if not r["biological_outcomes_match"]],
                "per_seed": [
                    {
                        "seed": r["seed"],
                        "pre_adapter": r["pre_adapter"],
                        "post_adapter": r["post_adapter"],
                        "biological_outcomes_match": r["biological_outcomes_match"],
                        "diff_fields": r["diff_fields"],
                    }
                    for r in seed_entries
                ],
            }
            if not setting_ok:
                unchanged_ok = False
                for r in seed_entries:
                    if not r["biological_outcomes_match"]:
                        kind = "control_pre_post_mismatch" if vid == CONTROL_ID else "non_vocal_pre_post_mismatch"
                        blocking_issues.append({
                            "kind": kind,
                            "variant_id": vid,
                            "seed": r["seed"],
                            "pre_adapter": r["pre_adapter"],
                            "post_adapter": r["post_adapter"],
                            "diff_fields": r["diff_fields"],
                            "message": (
                                f"BLOCKING: {vid} seed {r['seed']} biological outcomes diverged pre vs post "
                                f"(excluding elapsed, hardware, and newly-added eat diagnostics when absent in pre): "
                                f"diff_fields={r['diff_fields']}"
                            ),
                        })
        unchanged_gate = {
            "required": True,
            "status": "checked",
            "passed": unchanged_ok,
            "blocking": not unchanged_ok,
            "excluded_fields": [
                "survivor.elapsed_seconds",
                "gpu_telemetry.ticks_per_second",
                "survivor.hardware",
                "paths",
                "individuals.*.eat_failure_counts (only when absent in pre)",
                "individuals.*.eat_pickups (only when absent in pre)",
            ],
            "checked_variant_ids": list(cohort["unchanged_required_ids"]),
            "per_variant": unchanged_per_setting,
        }
    else:
        unchanged_gate = {
            "required": False,
            "status": "not_applicable_gameplay_mode",
            "passed": True,
            "blocking": False,
            "checked_variant_ids": [],
            "per_variant": {},
        }

    # 6. Clamp alias equivalence checks (within post and within pre).
    alias_checks: dict[str, list[dict[str, Any]]] = {"post": [], "pre": []}
    alias_ok = True
    for alias_id, canon_id in sorted(cohort["included_clamp_aliases"].items()):
        for lbl, idx_map in (("post", post_idx), ("pre", pre_idx)):
            per_s = []
            all_m = True
            for s in eff_seeds:
                a_row, c_row = _pick_adapter_pair(idx_map[(alias_id, s)], idx_map[(canon_id, s)])
                ph_m = a_row.get("phenotype_hash") == c_row.get("phenotype_hash")
                sig_m, diffs = _signature_diffs(
                    a_row["_signature"], c_row["_signature"], ignore_keys={"variant_id", "edits", "audit_status"}, tol=1e-6
                )
                ok_s = ph_m and sig_m
                if not ok_s:
                    all_m = alias_ok = False
                    blocking_issues.append({
                        "kind": f"alias_equivalence_mismatch_{lbl}",
                        "alias_variant_id": alias_id,
                        "canonical_variant_id": canon_id,
                        "seed": s,
                        "diff_fields": diffs,
                        "message": f"BLOCKING: clamp alias '{alias_id}' diverged from '{canon_id}' in {lbl} seed {s}: {diffs}",
                    })
                per_s.append({
                    "seed": s, "alias_adapter": a_row["adapter_name"], "canonical_adapter": c_row["adapter_name"],
                    "phenotype_hash_match": ph_m, "outcomes_match": sig_m, "diff_fields": diffs,
                })
            alias_checks[lbl].append({
                "alias_variant_id": alias_id, "canonical_variant_id": canon_id,
                "n_seeds": len(eff_seeds), "all_matched": all_m, "per_seed": per_s,
            })

    if require_same_adapter_pre_post and cross_adapter_pairs:
        blocking_issues.append({
            "kind": "pre_post_adapter_mismatch",
            "count": len(cross_adapter_pairs),
            "pairs": cross_adapter_pairs[:20],
            "message": f"BLOCKING: --require-same-adapter-pre-post set, but {len(cross_adapter_pairs)} pair(s) differed.",
        })

    # 7. Compact independent target aggregate & Eat diagnostics summary (before-rule controls + mutated).
    target_indep_ids = [
        vid for vid, e in per_setting.items()
        if e["counted_as_independent_evidence"] and e["role"] != "non_vocal_control"
    ]
    non_vocal_indep_ids = [vid for vid, e in per_setting.items() if e["role"] == "non_vocal_control"]

    def _agg(fn) -> dict[str, Any]:
        vals = [float(fn(per_setting[v])) for v in target_indep_ids]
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

    aggregate_target = {
        "independent_variant_ids": target_indep_ids,
        "excluded_alias_ids": [v for v, e in per_setting.items() if not e["counted_as_independent_evidence"]],
        "pre_pooled_rejected_rate": _agg(lambda e: e["pre_summary"]["rejected_decisions"]["pooled_rate"]),
        "post_pooled_rejected_rate": _agg(lambda e: e["post_summary"]["rejected_decisions"]["pooled_rate"]),
        "delta_rejected_decision_rate": _agg(lambda e: e["post_minus_pre"]["rejected_decision_rate"]["mean_diff"]),
        "delta_meals_eaten": _agg(lambda e: e["post_minus_pre"]["meals_eaten"]["mean_diff"]),
        "delta_starvation_deaths": _agg(lambda e: e["post_minus_pre"]["starvation_deaths"]["mean_diff"]),
        "pre_total_extinctions": sum(per_setting[v]["pre_summary"]["extinct_count"] for v in target_indep_ids),
        "post_total_extinctions": sum(per_setting[v]["post_summary"]["extinct_count"] for v in target_indep_ids),
        "pre_total_graduations": sum(per_setting[v]["pre_summary"]["graduation_passes"] for v in target_indep_ids),
        "post_total_graduations": sum(per_setting[v]["post_summary"]["graduation_passes"] for v in target_indep_ids),
        "delta_gen2_born": _agg(lambda e: e["post_minus_pre"]["gen2_born"]["mean_diff"]),
        "delta_gen3_born": _agg(lambda e: e["post_minus_pre"]["gen3_born"]["mean_diff"]),
        "delta_alive_at_end": _agg(lambda e: e["post_minus_pre"]["alive_at_end"]["mean_diff"]),
    }

    eat_diagnostics_summary = {
        "control_pre": _summarize_eat_diagnostics(pre_ctrl_rows),
        "control_post": _summarize_eat_diagnostics(post_ctrl_rows),
        "non_vocal_controls_pre": _summarize_eat_diagnostics([r for v in non_vocal_indep_ids for r in pre_rows_by_vid[v]]),
        "non_vocal_controls_post": _summarize_eat_diagnostics([r for v in non_vocal_indep_ids for r in post_rows_by_vid[v]]),
        "mutated_independent_pre": _summarize_eat_diagnostics([r for v in target_indep_ids for r in pre_rows_by_vid[v]]),
        "mutated_independent_post": _summarize_eat_diagnostics([r for v in target_indep_ids for r in post_rows_by_vid[v]]),
    }

    passed = len(blocking_issues) == 0
    meta = MODE_META[eff_mode]
    result: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "schema_version": 1,
        "generated_utc": utc_now_iso(),
        "mode": eff_mode,
        "cohort_kind": meta["cohort_kind"],
        "isolated_speech_evidence": meta["isolated_speech_evidence"],
        "distinct_from_main_stages": ["stage2b", "stage2c", "stage3"],
        "scope_note": meta["scope_note"],
        "status": "OK" if passed else "BLOCKED",
        "passed": passed,
        "blocking_issue_count": len(blocking_issues),
        "blocking_issues": blocking_issues,
        "labels": {"post_dir": post_dir.name, "pre_dir": pre_dir.name, "audit": cohort["audit_name"]},
        "manifest": {
            "mode": manifest["mode"],
            "binary_gz_name": manifest["binary_gz_name"],
            "binary_gz_sha256": manifest["binary_gz_sha256"],
            "binary_uncompressed_sha256": manifest["binary_uncompressed_sha256"],
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "filename_tag": manifest["filename_tag"],
            "remote_stage_name": manifest["remote_stage_name"],
            "protocol": manifest["protocol"],
        },
        "selection": {
            "control_id": CONTROL_ID,
            "expected_variant_ids": expected_ids,
            "non_control_ids": cohort["non_control_ids"],
            "vocal_variant_ids": cohort["vocal_variant_ids"],
            "non_vocal_control_ids": cohort["non_vocal_control_ids"],
            "independent_target_variant_ids": target_indep_ids,
            "clamp_aliases": cohort["clamp_aliases"],
            "included_clamp_aliases": cohort["included_clamp_aliases"],
            "skipped_clamp_aliases": cohort["skipped_clamp_aliases"],
            "skip_alias": eff_skip_alias,
            "expected_seeds": eff_seeds,
        },
        "integrity": {
            "post_coverage": post_cov,
            "pre_coverage": pre_cov,
            "within_build_concordance_ok": len(concordance_issues) == 0,
            "cross_adapter_pre_post_pair_count": len(cross_adapter_pairs),
            "cross_adapter_pre_post_pairs": cross_adapter_pairs,
        },
        "non_vocal_baseline_check": non_vocal_baseline,
        "unchanged_biology_check": unchanged_gate,
        "alias_equivalence_checks": {
            "status": "checked" if cohort["included_clamp_aliases"] else ("skipped_by_request" if eff_skip_alias else "none_in_cohort"),
            "passed": alias_ok,
            "blocking": not alias_ok,
            "included_aliases": dict(cohort["included_clamp_aliases"]),
            "skipped_aliases": dict(cohort["skipped_clamp_aliases"]),
            "post_checks": alias_checks["post"],
            "pre_checks": alias_checks["pre"],
        },
        "control_summary": {
            "pre": _summarize_group_rows(pre_ctrl_rows),
            "post": _summarize_group_rows(post_ctrl_rows),
            "post_minus_pre": _summarize_paired_core(post_ctrl_rows, pre_ctrl_rows),
            "per_seed": ctrl_per_seed,
        },
        "aggregate_independent_target": aggregate_target,
        "eat_diagnostics_summary": eat_diagnostics_summary,
        "per_setting": per_setting,
        "post_paired_cohort": post_paired_cohort,
    }

    if out_json is not None:
        colab_ops._atomic_write_json(out_json, result)
    if out_md is not None:
        colab_ops._atomic_write_bytes(out_md, render_markdown_report(result).encode("utf-8"))
    if fail_on_blocking and not passed:
        raise RecheckBlockingError(
            f"Paired recheck ({eff_mode}) BLOCKED ({len(blocking_issues)} issue(s)): "
            + "; ".join(str(b.get("message") or b.get("kind")) for b in blocking_issues[:3])
        )
    return result


def _fmt_causes(ed: dict[str, Any]) -> str:
    causes = ed.get("eat_failure_cause_totals")
    if causes is None:
        return "n/a (legacy JSON)"
    if not causes:
        return "none (0 failed eats)"
    ordered = sorted(causes.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{k}={v}" for k, v in ordered)


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render a compact, portable descriptive Markdown report (no absolute developer paths)."""
    mode = summary["mode"]
    m = summary["manifest"]
    sel = summary["selection"]
    unch = summary["unchanged_biology_check"]
    nv = summary["non_vocal_baseline_check"]
    al = summary["alias_equivalence_checks"]

    title_suffix = (
        "Isolated Speech-Fix + Diagnostics"
        if mode == "vocal"
        else "Corrected World Gameplay (NOT Isolated Speech Evidence)"
    )
    lines = [
        f"# R83 Paired Recheck (`--mode {mode}` — {title_suffix}) — Status: {summary['status']}",
        "",
        f"- Generated (UTC): `{summary['generated_utc']}`",
        f"- Cohort Kind: `{summary['cohort_kind']}` | Isolated Speech Evidence: `{summary['isolated_speech_evidence']}` (distinct from Stages 2B/2C/3)",
        f"- Pinned Post Binary: `{m['binary_gz_name']}` (gz sha256=`{m['binary_gz_sha256']}`, raw sha256=`{m['binary_uncompressed_sha256']}`)",
        f"- Checkpoint SHA-256: `{m['checkpoint_sha256']}`",
        f"- Protocol: `ticks={m['protocol']['ticks']}`, `controlled_gpu_time_ns={m['protocol']['controlled_gpu_time_ns']}`, `founders={m['protocol']['founders']}`, `mutations_disabled={m['protocol']['mutations_disabled']}`, `atp_enabled={m['protocol']['atp_enabled']}`",
        f"- Matched Seeds ({len(sel['expected_seeds'])}): `{sel['expected_seeds']}`",
        f"- Scope Note: {summary['scope_note']}",
        "",
    ]

    if summary["blocking_issues"]:
        lines.append("## BLOCKING ISSUES")
        lines.append("")
        for issue in summary["blocking_issues"]:
            lines.append(f"- **{issue.get('kind')}**: {issue.get('message') or json.dumps(issue)}")
        lines.append("")

    unch_status = "N/A (gameplay mode)" if not unch["required"] else ("PASS" if unch["passed"] else "BLOCKED")
    lines.extend([
        "## Verification Gates",
        "",
        "| Gate | Status | Detail |",
        "| --- | --- | --- |",
        f"| Non-vocal baseline (`control_r83`) | {'PASS' if nv['passed'] else 'BLOCKED'} | channels={nv['observed_motor_channels']} |",
        f"| Unchanged biology (control + non-Vocal controls) | {unch_status} | checked={unch['checked_variant_ids']} |",
        f"| Within-build cross-device concordance | {'PASS' if summary['integrity']['within_build_concordance_ok'] else 'BLOCKED'} | pre_post_cross_adapter_pairs={summary['integrity']['cross_adapter_pre_post_pair_count']} |",
        f"| Clamp alias equivalence | {al['status']} ({'PASS' if al['passed'] else 'BLOCKED'}) | included={al['included_aliases']}, skipped={al['skipped_aliases']} |",
        f"| Post coverage & integrity | PASS | pairs={summary['integrity']['post_coverage']['completed_paired']}/{summary['integrity']['post_coverage']['expected_pairs']} |",
        f"| Pre target coverage & integrity | PASS | records={summary['integrity']['pre_coverage']['target_valid_records']} |",
        "",
    ])

    # Control baseline Pre vs Post
    cs_pre, cs_post, cs_d = summary["control_summary"]["pre"], summary["control_summary"]["post"], summary["control_summary"]["post_minus_pre"]
    lines.extend([
        "## Control Baseline (`control_r83`, Pre vs Post)",
        "",
        "| Cohort | Rejected Decisions (Pooled) | Meals Mean | Starv Mean | Extinct | Grad | G2 Mean | G3 Mean | Alive Mean |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for lbl, cs in (("Pre", cs_pre), ("Post", cs_post)):
        rd = cs["rejected_decisions"]
        lines.append(
            f"| {lbl} | {rd['total_rejected_actions']}/{rd['total_organism_decision_ticks']} "
            f"({rd['pooled_rate']*100:.2f}%) | {cs['meals_mean']:.2f} | {cs['starvation_mean']:.2f} | "
            f"{cs['extinct_count']}/{cs['n_seeds']} | {cs['graduation_passes']}/{cs['n_seeds']} | "
            f"{cs['gen2_mean']:.2f} | {cs['gen3_mean']:.2f} | {cs['alive_mean']:.2f} |"
        )
    lines.append(
        f"| Δ (Post - Pre) | {cs_d['pooled_rejected_rate']['delta']*100:+.2f}pp | "
        f"{cs_d['meals_eaten']['mean_diff']:+.2f} | {cs_d['starvation_deaths']['mean_diff']:+.2f} | "
        f"{cs_d['extinct']['delta_total']:+.0f} | {cs_d['graduation_passed']['delta_total']:+.0f} | "
        f"{cs_d['gen2_born']['mean_diff']:+.2f} | {cs_d['gen3_born']['mean_diff']:+.2f} | {cs_d['alive_at_end']['mean_diff']:+.2f} |"
    )
    lines.append("")

    # Per-setting Pre vs Post & Post vs Post-Control
    if sel["non_control_ids"]:
        lines.extend([
            "## Same-Seed Pre vs Post per Setting (Descriptive)",
            "",
            "| Setting | Role | Indep | Pre Rej% -> Post Rej% (Δpp) | ΔMeals | ΔStarv | Extinct (Pre->Post) | Grad (Pre->Post) | ΔG2 | ΔG3 | ΔAlive |",
            "| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |",
        ])
        for vid in sel["non_control_ids"]:
            e = summary["per_setting"][vid]
            pre_s, post_s, d = e["pre_summary"], e["post_summary"], e["post_minus_pre"]
            pre_r = pre_s["rejected_decisions"]["pooled_rate"] * 100.0
            post_r = post_s["rejected_decisions"]["pooled_rate"] * 100.0
            indep = "yes" if e["counted_as_independent_evidence"] else f"alias->{e['phenotype_canonical_id']}"
            lines.append(
                f"| `{vid}` | {e['role']} | {indep} | {pre_r:.1f}% -> {post_r:.1f}% ({post_r - pre_r:+.1f}pp) | "
                f"{d['meals_eaten']['mean_diff']:+.2f} | {d['starvation_deaths']['mean_diff']:+.2f} | "
                f"{pre_s['extinct_count']}/{pre_s['n_seeds']} -> {post_s['extinct_count']}/{post_s['n_seeds']} | "
                f"{pre_s['graduation_passes']}/{pre_s['n_seeds']} -> {post_s['graduation_passes']}/{post_s['n_seeds']} | "
                f"{d['gen2_born']['mean_diff']:+.2f} | {d['gen3_born']['mean_diff']:+.2f} | {d['alive_at_end']['mean_diff']:+.2f} |"
            )
        lines.extend([
            "",
            "## Post Setting vs Matched Post `control_r83` (Within-Device Paired)",
            "",
            "| Setting | Role | Post Rej% (Δpp vs Ctrl) | ΔMeals | ΔStarv | ΔExtinct | ΔGrad | ΔG2 | ΔG3 | ΔAlive |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for vid in sel["non_control_ids"]:
            e = summary["per_setting"][vid]
            d = e["post_minus_post_control"]
            post_r = e["post_summary"]["rejected_decisions"]["pooled_rate"] * 100.0
            d_pp = d["pooled_rejected_rate"]["delta"] * 100.0
            lines.append(
                f"| `{vid}` | {e['role']} | {post_r:.1f}% ({d_pp:+.1f}pp) | "
                f"{d['meals_eaten']['mean_diff']:+.2f} | {d['starvation_deaths']['mean_diff']:+.2f} | "
                f"{d['extinct']['mean_diff']:+.2f} | {d['graduation_passed']['mean_diff']:+.2f} | "
                f"{d['gen2_born']['mean_diff']:+.2f} | {d['gen3_born']['mean_diff']:+.2f} | {d['alive_at_end']['mean_diff']:+.2f} |"
            )
        lines.append("")

    # Eat Failure Causes & Pickups (Controls + Non-Vocal Controls + Mutated)
    lines.extend([
        "## Eat Failure Causes & Pickups (Post)",
        "",
        "| Setting | Role | Failed Eats | Eat Pickups | Cause Totals |",
        "| --- | --- | ---: | ---: | --- |",
    ])
    c_ed = cs_post["eat_diagnostics"]
    lines.append(
        f"| `{CONTROL_ID}` | control | {c_ed['failed_eat_attempts_total']} | "
        f"{c_ed['eat_pickups_total'] if c_ed['eat_pickups_total'] is not None else 'n/a'} | {_fmt_causes(c_ed)} |"
    )
    for vid in sel["non_control_ids"]:
        e = summary["per_setting"][vid]
        ed = e["post_summary"]["eat_diagnostics"]
        lines.append(
            f"| `{vid}` | {e['role']} | {ed['failed_eat_attempts_total']} | "
            f"{ed['eat_pickups_total'] if ed['eat_pickups_total'] is not None else 'n/a'} | {_fmt_causes(ed)} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def run_paired_recheck(
    *,
    mode: str,
    state_file: Path,
    out_dir: Path,
    pre_dir: Path | None,
    audit_path: Path,
    variants: str | list[str] | None = None,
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
    """Run a seed-ordered resumable recheck batch on an already-initialized separate Colab session."""
    _validate_mode(mode)
    if workers < 1:
        raise RecheckValidationError(f"workers must be >= 1, got {workers}")
    validate_isolation_paths(out_dir=out_dir, state_file=state_file, pre_dir=pre_dir)

    eff_seeds = parse_seeds_arg(seeds)
    cohort = select_cohort(audit_path, mode=mode, variants=variants, skip_alias=skip_alias)

    state_info, resolved_bin = validate_session_state(state_file, binary_gz=binary_gz, mode=mode)
    bin_gz_sha, bin_raw_sha = compute_binary_hashes(resolved_bin)
    pre_bin_info = guard_against_pre_fix_binary(
        resolved_bin, bin_gz_sha, pre_dir, allow_same_binary=allow_same_binary
    )

    verify_active_colab_credentials(state_info["session"])
    alive, live_info = colab_ops.check_session_alive(state_file)
    if not alive:
        raise RecheckValidationError(
            f"Colab session in {state_file.name} is not alive or missing binary/checkpoint."
        )

    remote_stage = make_remote_stage_name(mode, bin_gz_sha)
    remote_check = verify_remote_session_artifacts(
        live_info["session"],
        Path(live_info["key"]),
        expected_binary_uncompressed_sha256=bin_raw_sha,
        expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
        remote_stage_name=remote_stage,
    )

    adapter, slug = run_experiment.current_session_adapter(state_file)
    if expected_adapter is not None and adapter != expected_adapter:
        raise RecheckValidationError(f"Session adapter '{adapter}' != expected_adapter '{expected_adapter}'.")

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
        mode=mode,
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

    all_jobs = build_ordered_jobs(
        cohort["selected_specs"], eff_seeds, tag=manifest["filename_tag"], adapter_slug=slug
    )
    pending_raw, already_done = run_experiment.filter_pending_jobs_within_device(
        all_jobs, out_dir, adapter, control_id=CONTROL_ID, expected_audit_by_id=cohort["audit_by_id"]
    )
    pending_jobs = order_pending_jobs_by_seed(
        pending_raw, eff_seeds, cohort["selected_variant_ids"], control_id=CONTROL_ID
    )

    print(
        f"[paired_recheck:{mode}] session={live_info['session']} adapter={adapter} workers={workers} "
        f"total={len(all_jobs)} done={already_done} pending={len(pending_jobs)} stage={remote_stage}",
        flush=True,
    )
    if pending_jobs:
        colab_ops.run_remote_stage(
            state_file,
            remote_stage,
            pending_jobs,
            workers=workers,
            local_out_dir=out_dir,
            poll_gpu_secs=poll_gpu_secs,
            sync_interval_secs=sync_interval_secs,
            expected_adapter=adapter,
        )

    _, _, post_cov = _load_post_strict(
        out_dir, manifest=manifest, cohort=cohort, seeds=eff_seeds, expected_variant_ids=cohort["selected_variant_ids"]
    )
    analysis_result = None
    if run_analysis and pre_dir is not None:
        analysis_result = analyze_paired_recheck(
            out_dir,
            pre_dir,
            mode=mode,
            audit_path=audit_path,
            variants=cohort["selected_variant_ids"],
            seeds=eff_seeds,
            skip_alias=skip_alias,
            require_same_adapter_pre_post=require_same_adapter_pre_post,
            out_json=out_dir / "_paired_recheck_summary.json",
            out_md=out_dir / "_paired_recheck_report.md",
            fail_on_blocking=False,
        )
    print(
        f"[paired_recheck:{mode}] Complete ({post_cov['completed_paired']}/{post_cov['expected_pairs']} pairs). "
        f"Stop session when done via colab_ops.py stop-gpu --state <state_file>.",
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
    mode: str,
    audit_path: Path,
    out_dir: Path,
    state_file: Path,
    pre_dir: Path | None,
    variants: str | list[str] | None = None,
    seeds: list[int] | None = None,
    skip_alias: bool = False,
    workers: int = DEFAULT_WORKERS,
    binary_gz: Path | None = None,
    allow_same_binary: bool = False,
) -> dict[str, Any]:
    """Offline preflight & seed-ordered execution plan (portable labels, zero Colab calls)."""
    _validate_mode(mode)
    validate_isolation_paths(out_dir=out_dir, state_file=state_file, pre_dir=pre_dir)
    eff_seeds = parse_seeds_arg(seeds)
    cohort = select_cohort(audit_path, mode=mode, variants=variants, skip_alias=skip_alias)

    bin_info: dict[str, Any] = {"provided": False}
    tag = f"recheck_{mode}_PENDING"
    if binary_gz is not None:
        gz_sha, raw_sha = compute_binary_hashes(binary_gz)
        pre_bin_info = guard_against_pre_fix_binary(
            binary_gz, gz_sha, pre_dir, allow_same_binary=allow_same_binary
        )
        tag = make_filename_tag(mode, gz_sha)
        bin_info = {
            "provided": True,
            "binary_gz_name": binary_gz.name,
            "binary_gz_sha256": gz_sha,
            "binary_uncompressed_sha256": raw_sha,
            "pre_binary_reference": pre_bin_info,
        }

    jobs = build_ordered_jobs(cohort["selected_specs"], eff_seeds, tag=tag)
    meta = MODE_META[mode]
    return {
        "mode": mode,
        "cohort_kind": meta["cohort_kind"],
        "isolated_speech_evidence": meta["isolated_speech_evidence"],
        "distinct_from_main_stages": ["stage2b", "stage2c", "stage3"],
        "scope_note": meta["scope_note"],
        "isolation_verified": True,
        "labels": {
            "state_file": state_file.name,
            "out_dir": out_dir.name,
            "pre_dir": pre_dir.name if pre_dir is not None else None,
            "audit": cohort["audit_name"],
        },
        "binary": bin_info,
        "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
        "protocol": _expected_protocol_dict(),
        "workers": workers,
        "remote_stage_name": tag,
        "filename_tag": tag,
        "non_vocal_baseline_check": cohort["non_vocal_baseline_check"],
        "selected_variant_ids": cohort["selected_variant_ids"],
        "vocal_variant_ids": cohort["vocal_variant_ids"],
        "non_vocal_control_ids": cohort["non_vocal_control_ids"],
        "unchanged_required_ids": cohort["unchanged_required_ids"],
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

    for name, help_txt in (
        ("plan", "Offline preflight and seed-ordered job plan (no Colab calls)"),
        ("run", "Run paired recheck on an already-initialized separate GPU session"),
    ):
        sp = sub.add_parser(name, help=help_txt)
        sp.add_argument("--mode", choices=MODES, required=True)
        sp.add_argument("--out-dir", type=Path, required=True)
        sp.add_argument("--pre-dir", type=Path, default=DEFAULT_PRE_DIR)
        sp.add_argument("--audit", type=Path, default=default_audit_path())
        sp.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
        sp.add_argument("--binary-gz", type=Path, default=None)
        sp.add_argument("--variants", type=str, default=None, help="Comma-separated variant IDs (+ control_r83 auto-included)")
        sp.add_argument("--seeds", type=str, default=None, help="Comma-separated subset of Stage 2A seeds")
        sp.add_argument("--skip-alias", action="store_true", help="Exclude clamp alias (int_motor_4h_w224_clamped)")
        sp.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
        sp.add_argument("--allow-same-binary", action="store_true")
        if name == "plan":
            sp.add_argument("--plan-out", type=Path, default=None)
        else:
            sp.add_argument("--expected-adapter", type=str, default=None)
            sp.add_argument("--poll-gpu-secs", type=int, default=10)
            sp.add_argument("--sync-interval", type=int, default=120)
            sp.add_argument("--no-analyze", action="store_true")
            sp.add_argument("--require-same-adapter-pre-post", action="store_true")

    an = sub.add_parser("analyze", help="Offline strict verification and paired pre-vs-post analysis")
    an.add_argument("--mode", choices=MODES, default=None, help="Optional mode check (defaults to pinned manifest mode)")
    an.add_argument("--post-dir", type=Path, required=True)
    an.add_argument("--pre-dir", type=Path, default=DEFAULT_PRE_DIR)
    an.add_argument("--audit", type=Path, default=default_audit_path())
    an.add_argument("--variants", type=str, default=None, help="Optional subset of manifested variants")
    an.add_argument("--seeds", type=str, default=None, help="Comma-separated subset of Stage 2A seeds")
    an.add_argument("--skip-alias", action="store_true", default=False)
    an.add_argument("--include-alias", action="store_true", default=False)
    an.add_argument("--out-json", type=Path, default=None)
    an.add_argument("--out-md", type=Path, default=None)
    an.add_argument("--require-same-adapter-pre-post", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        if args.cmd == "plan":
            plan = build_plan_summary(
                mode=args.mode,
                audit_path=args.audit,
                out_dir=args.out_dir,
                state_file=args.state,
                pre_dir=args.pre_dir,
                variants=args.variants,
                seeds=parse_seeds_arg(args.seeds),
                skip_alias=args.skip_alias,
                workers=args.workers,
                binary_gz=args.binary_gz,
                allow_same_binary=args.allow_same_binary,
            )
            txt = json.dumps(plan, indent=2) + "\n"
            if args.plan_out is not None:
                _guard_output_file(args.plan_out, pre_dir=args.pre_dir)
                colab_ops._atomic_write_bytes(args.plan_out, txt.encode("utf-8"))
            print(txt, end="")
            return 0

        if args.cmd == "run":
            res = run_paired_recheck(
                mode=args.mode,
                state_file=args.state,
                out_dir=args.out_dir,
                pre_dir=args.pre_dir,
                audit_path=args.audit,
                variants=args.variants,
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
                    f"[paired_recheck:{args.mode}] BLOCKED: {res['analysis']['blocking_issue_count']} issue(s).",
                    file=sys.stderr,
                )
                return 2
            return 0

        if args.cmd == "analyze":
            if args.skip_alias and args.include_alias:
                raise RecheckValidationError("Cannot pass both --skip-alias and --include-alias.")
            skip_opt = True if args.skip_alias else (False if args.include_alias else None)
            out_json = args.out_json or (args.post_dir / "_paired_recheck_summary.json")
            out_md = args.out_md or (args.post_dir / "_paired_recheck_report.md")
            summary = analyze_paired_recheck(
                args.post_dir,
                args.pre_dir,
                mode=args.mode,
                audit_path=args.audit,
                variants=args.variants,
                seeds=parse_seeds_arg(args.seeds) if args.seeds is not None else None,
                skip_alias=skip_opt,
                require_same_adapter_pre_post=args.require_same_adapter_pre_post,
                out_json=out_json,
                out_md=out_md,
                fail_on_blocking=False,
            )
            print(
                f"[paired_recheck:{summary['mode']}] status={summary['status']} blocking={summary['blocking_issue_count']} "
                f"seeds={len(summary['selection']['expected_seeds'])} "
                f"settings={len(summary['selection']['non_control_ids'])}"
            )
            return 0 if summary["passed"] else 2
    except RecheckError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
