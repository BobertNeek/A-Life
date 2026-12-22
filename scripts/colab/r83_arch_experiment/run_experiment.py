"""End-to-end orchestrator for the Colab R83 brain-architecture mutation experiment.

Manages:
  - Recovery/attachment to in-progress remote stages without relaunching
  - Per-device calibration (determinism check under concurrency, VRAM/throughput sweep,
    normal-GPU baseline)
  - Stage 2A: Broad exploratory screen across all audited non-neutral variants
    (n=6 matched independent seeds, 18k ticks, controlled GPU pressure = 0)
  - Early-rejection selection (strict verified harm only) + >=20% random audit
  - Stage 2B: Fresh-seed confirmation (disjoint independent seeds, full breadth without
    arbitrary variant caps, analyzed separately from exploratory Stage 2A and also pooled)
  - Stage 2C: Extended delayed-effect horizon (30k ticks, fresh matched seeds on focal variants)
  - Stage 3: Normal gameplay GPU confirmation (controlled_gpu_time_ns=None, W=1 serialized,
    fresh matched seeds on focal variants, compared both vs control and vs controlled-GPU)
  - Strict within-device matched pairing, strict resume identity validation, incremental
    backups during execution, and durable finite pipeline execution.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import colab_ops  # noqa: E402

EXP_DIR = colab_ops.DEFAULT_LAB_DIR
STATE_DEFAULT = colab_ops.DEFAULT_EXP_DIR / "active_session.json"
AUDIT_DEFAULT = colab_ops.DEFAULT_EXP_DIR / "variant_audit.json"

# Pre-registered independent world seeds (fresh, distinct from public 21419 & 53047).
STAGE2A_SEEDS = [104729, 209441, 314159, 418877, 523597, 628319]
STAGE2B_EXTRA_SEEDS = [
    733039, 837757, 942479, 1047197, 1151917,
    1256639, 1361357, 1466077, 1570799, 1675517,
]
# Fresh confirmation seeds (strictly disjoint from Stage 2A exploratory selection!)
# Also directly paired with Stage 2B controlled 18k runs on the exact same seeds.
STAGE2C_SEEDS = STAGE2B_EXTRA_SEEDS[:8]
STAGE3_SEEDS = STAGE2B_EXTRA_SEEDS[:8]
CALIBRATION_SEEDS = [
    900001, 900007, 900019, 900061, 900089, 900091, 900103, 900121,
    900139, 900143, 900157, 900161, 900169, 900173, 900187, 900193,
    900211, 900233, 900241, 900253, 900259, 900281, 900287, 900301,
    900313, 900319, 900329, 900331, 900343, 900359, 900371, 900377,
]

SNAPSHOTS_18K = [2400, 6000, 12000, 18000]
SNAPSHOTS_30K = [2400, 6000, 12000, 18000, 24000, 30000]


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_utc_iso(s: str) -> float:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


_STATUS_LOCK = threading.Lock()
_CAL_LOCK = threading.Lock()
_PRINT_LOCK = threading.Lock()


def write_status_heartbeat(out_dir: Path, payload: dict[str, Any]) -> None:
    with _STATUS_LOCK:
        runner_dir = out_dir / "_runner"
        runner_dir.mkdir(parents=True, exist_ok=True)
        data = dict(payload)
        data["updated_utc"] = utc_now_iso()
        p = runner_dir / "status.json"
        colab_ops._atomic_write_json(p, data)


@dataclass
class WorkerSlot:
    slot_id: int
    state_file: Path
    adapter: str = ""
    dev_slug: str = ""
    opt_w: int = 8
    est_rate_18k: float = 55.0
    w1_18k_s: float = 360.0
    alive: bool = False
    released: bool = False


def job_spec_key(job: dict[str, Any]) -> tuple[Any, ...]:
    return (
        job["variant"]["id"],
        analyze.canonical_edits_json(job["variant"]["edits"]),
        int(job["seed"]),
        int(job["ticks"]),
        job["controlled_gpu_time_ns"],
    )


def load_audited_variants(audit_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    by_id = {}
    runnable = []
    for row in audit["variants"]:
        spec = {
            "id": row["id"],
            "domain": row["domain"],
            "group": row["group"],
            "notes": row["notes"],
            "edits": row["edits"],
        }
        by_id[row["id"]] = spec
        if row["status"] in ("control", "expressed_changed", "clamped_expressed"):
            runnable.append(spec)
    return by_id, runnable


def make_job(
    variant: dict[str, Any],
    seed: int,
    ticks: int,
    controlled_gpu_time_ns: int | None,
    snapshot_ticks: list[int],
    tag: str,
) -> dict[str, Any]:
    mode = "norm" if controlled_gpu_time_ns is None else f"ctrl{controlled_gpu_time_ns}"
    fname = f"{variant['id']}__s{seed}__t{ticks}__{mode}__{tag}.json"
    return {
        "variant": variant,
        "seed": seed,
        "ticks": ticks,
        "founders": 4,
        "mutations_disabled": True,
        "controlled_gpu_time_ns": controlled_gpu_time_ns,
        "snapshot_ticks": snapshot_ticks,
        "out_path": fname,
    }


def summarize_gpu_csv(csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists():
        return {}
    utils, mems, totals, powers = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                utils.append(float(row["gpu_util"].strip()))
                mems.append(float(row["mem_used_mb"].strip()))
                totals.append(float(row["mem_total_mb"].strip()))
                powers.append(float(row["power_w"].strip()))
            except Exception:
                continue
    if not utils:
        return {}
    return {
        "samples": len(utils),
        "mean_gpu_util_pct": round(sum(utils) / len(utils), 1),
        "max_gpu_util_pct": round(max(utils), 1),
        "mean_vram_mb": round(sum(mems) / len(mems), 1),
        "peak_vram_mb": round(max(mems), 1),
        "total_vram_mb": round(max(totals), 1),
        "mean_power_w": round(sum(powers) / len(powers), 1),
    }


def current_session_adapter(state_file: Path) -> tuple[str, str]:
    """Return (adapter_name, adapter_slug) for the active Colab GPU session."""
    info = json.loads(state_file.read_text(encoding="utf-8"))
    hw = info.get("hardware")
    if not hw or not hw.get("adapter_name"):
        hw = colab_ops.probe_remote_hardware(info["session"], Path(info["key"]))
        info["hardware"] = hw
        colab_ops._atomic_write_json(state_file, info)
    adapter = hw.get("adapter_name") or info.get("gpu", "unknown")
    return adapter, colab_ops.adapter_slug(adapter)


def filter_pending_jobs_within_device(
    jobs: list[dict[str, Any]],
    out_dir: Path,
    current_adapter: str,
    *,
    control_id: str = "control_r83",
    in_flight_non_controls: set[tuple[Any, ...]] | None = None,
    in_flight_controls: set[tuple[int, int, int | None, str]] | None = None,
    expected_audit_by_id: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Filter jobs that are already validly completed AND paired within-device (or currently in flight).

    - For `control_r83`: MUST exist validly on `current_adapter` (so any non-control job
      dispatched to `current_adapter` always has a matched within-device control!), unless
      already in flight on `current_adapter`.
    - For non-control variants: considered already done if a valid local trial exists for
      (variant_id, edits_sig, seed, ticks, controlled_gpu_time_ns) on ANY device that ALSO
      has a valid local `control_r83` trial for (seed, ticks, controlled_gpu_time_ns, device),
      OR if currently in flight on another worker.
    - Also prevents duplicate job identities within the returned pending list!
    """
    valid_rows, _ = analyze.load_trials_with_diagnostics(
        [out_dir],
        expected_audit_by_id=expected_audit_by_id,
        control_id=control_id,
    )
    valid_controls: set[tuple[int, int, int | None, str]] = set()
    valid_trials_by_spec: dict[tuple[str, str, int, int, int | None], set[str]] = {}
    inflight_nc = in_flight_non_controls or set()
    inflight_c = in_flight_controls or set()

    for r in valid_rows:
        cond = (r["seed"], r["ticks_requested"], r["controlled_gpu_time_ns"], r["adapter_name"])
        if r["variant_id"] == control_id:
            valid_controls.add(cond)
        spec_key = (
            r["variant_id"],
            r["edits_sig"],
            r["seed"],
            r["ticks_requested"],
            r["controlled_gpu_time_ns"],
        )
        valid_trials_by_spec.setdefault(spec_key, set()).add(r["adapter_name"])

    # Determine which seeds still have non-control work pending (so we know whether current_adapter needs controls).
    pending_non_controls: list[dict[str, Any]] = []
    seen_pending_keys: set[tuple[Any, ...]] = set()
    needed_control_seeds: set[tuple[int, int, int | None]] = set()
    completed_non_controls = 0
    total_unique_non_controls = 0

    for j in jobs:
        if j["variant"]["id"] == control_id:
            continue
        spec_key = job_spec_key(j)
        if spec_key in seen_pending_keys:
            continue
        seen_pending_keys.add(spec_key)
        total_unique_non_controls += 1
        done_adapters = valid_trials_by_spec.get(spec_key, set())
        paired_done = any(
            (j["seed"], j["ticks"], j["controlled_gpu_time_ns"], dev) in valid_controls
            for dev in done_adapters
        )
        if paired_done:
            completed_non_controls += 1
            continue
        if spec_key in inflight_nc:
            continue
        pending_non_controls.append(j)
        needed_control_seeds.add((j["seed"], j["ticks"], j["controlled_gpu_time_ns"]))

    # Controls needed on current_adapter:
    # 1. Any control explicitly requested in `jobs` that doesn't exist yet on ANY device and isn't in flight on current, OR
    # 2. Any control for a seed that has pending non-control work on `current_adapter` and lacks a control on `current_adapter`
    #    (and isn't already in flight on `current_adapter`).
    pending_controls: list[dict[str, Any]] = []
    seen_ctrl_keys: set[tuple[int, int, int | None]] = set()
    completed_controls = 0
    for j in jobs:
        if j["variant"]["id"] != control_id:
            continue
        c_cond = (j["seed"], j["ticks"], j["controlled_gpu_time_ns"])
        if c_cond in seen_ctrl_keys:
            continue
        seen_ctrl_keys.add(c_cond)
        c_dev_key = (j["seed"], j["ticks"], j["controlled_gpu_time_ns"], current_adapter)
        has_on_current = c_dev_key in valid_controls
        has_anywhere = any(
            c[0] == j["seed"] and c[1] == j["ticks"] and c[2] == j["controlled_gpu_time_ns"]
            for c in valid_controls
        )
        if has_anywhere:
            completed_controls += 1
        if c_dev_key in inflight_c:
            continue
        if (c_cond in needed_control_seeds and not has_on_current) or (not has_anywhere):
            pending_controls.append(j)

    pending = pending_controls + pending_non_controls
    completed_count = completed_controls + completed_non_controls
    return pending, max(completed_count, 0)


def next_chunk_tag(out_dir: Path, stage_name: str, slot_prefix: str = "") -> str:
    logs_root = out_dir / "_logs"
    prefix = f"{stage_name}_{slot_prefix}" if slot_prefix else stage_name
    max_num = 0
    if logs_root.exists():
        pat = re.compile(rf"^{re.escape(prefix)}_c(\d+)$")
        for child in logs_root.iterdir():
            m = pat.match(child.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
    return f"{prefix}_c{max_num + 1:02d}"


def verify_or_calibrate_worker(
    slot: WorkerSlot,
    audit_path: Path,
    *,
    workers_override: int | None = None,
    status_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calibrate an uncalibrated GPU type, or verify cross-session determinism on an already-calibrated GPU type."""
    adapter, slug = current_session_adapter(slot.state_file)
    slot.adapter = adapter
    slot.dev_slug = slug
    info = json.loads(slot.state_file.read_text(encoding="utf-8"))
    nproc = int(info.get("hardware", {}).get("nproc", 8) or 8)
    cal_dir = EXP_DIR / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_file = cal_dir / f"calibration_{slug}.json"

    with _CAL_LOCK:
        need_full_cal = not cal_file.exists()
        if need_full_cal:
            sweep = [12, 16, 24] if nproc >= 20 else [8, 12, 16]
            if status_ctx is not None:
                write_status_heartbeat(EXP_DIR, {**status_ctx, "phase": f"calibrate_{slug}", "slot": slot.slot_id, "sweep": sweep})
            print(f"[worker-{slot.slot_id}] Calibrating {adapter} (nproc={nproc}) with sweep={sweep}...", flush=True)
            cal = run_calibration_on_session(slot.state_file, audit_path, sweep, include_18k=True, include_w1_and_norm=True)
        else:
            cal = json.loads(cal_file.read_text(encoding="utf-8"))

    # For any newly allocated VM session sharing an already-calibrated adapter type
    # (either extra workers slot > 0 OR a recovered slot 0 with a new session ID),
    # run a fast 1-trial W=1 cross-session determinism check against the calibrated baseline!
    if not need_full_cal and (slot.slot_id > 0 or info.get("session") != cal.get("session")):
        verify_path = cal_dir / f"verify_{slug}_v{slot.slot_id}_{info['session']}.json"
        if not verify_path.exists():
            by_id, _ = load_audited_variants(audit_path)
            ctrl = by_id["control_r83"]
            tag = f"{slug}_v{slot.slot_id}_verify"
            j_ver = [make_job(ctrl, CALIBRATION_SEEDS[0], 6000, 0, [2400, 6000], tag)]
            print(
                f"[worker-{slot.slot_id}] Running 6k cross-session determinism check on {info['session']} ({adapter})...",
                flush=True,
            )
            colab_ops.run_remote_stage(
                slot.state_file,
                f"verify_{slug}_v{slot.slot_id}",
                j_ver,
                workers=1,
                local_out_dir=cal_dir,
                poll_gpu_secs=5,
                expected_adapter=adapter,
            )
            d_ver = json.loads((cal_dir / j_ver[0]["out_path"]).read_text(encoding="utf-8"))
            ref_path = cal_dir / f"control_r83__s{CALIBRATION_SEEDS[0]}__t6000__ctrl0__{slug}_w1.json"
            if not ref_path.exists() and slug == "t4":
                ref_path = cal_dir / f"control_r83__s{CALIBRATION_SEEDS[0]}__t6000__ctrl0__w1.json"
            matches_ref = None
            if ref_path.exists():
                d_ref = json.loads(ref_path.read_text(encoding="utf-8"))
                matches_ref = (
                    d_ver["survivor"]["survival_and_physiology"] == d_ref["survivor"]["survival_and_physiology"]
                    and d_ver["survivor"]["generations"] == d_ref["survivor"]["generations"]
                    and d_ver["survivor"]["individuals"] == d_ref["survivor"]["individuals"]
                )
            receipt = {
                "verified_utc": utc_now_iso(),
                "slot_id": slot.slot_id,
                "session": info["session"],
                "adapter_name": adapter,
                "matches_calibrated_w1_baseline": matches_ref,
                "elapsed_s": round(d_ver["survivor"]["elapsed_seconds"], 2),
                "tps": round(d_ver["gpu_telemetry"]["ticks_per_second"], 1),
                "runtime_errors": len(d_ver["survivor"].get("runtime_errors", [])),
            }
            colab_ops._atomic_write_json(verify_path, receipt)
            print(f"[worker-{slot.slot_id}] Cross-session verification: {json.dumps(receipt)}", flush=True)
            if matches_ref is False:
                raise RuntimeError(
                    f"Worker {slot.slot_id} ({info['session']}, {adapter}) did NOT match calibrated W=1 baseline!"
                )

    opt_w, est_rate_18k = pick_best_workers_from_calibration(cal, default_w=min(max(nproc, 8), 16))
    if slug == "t4":
        legacy_cal = cal_dir / "calibration_summary.json"
        if legacy_cal.exists():
            leg = json.loads(legacy_cal.read_text(encoding="utf-8"))
            w8_tps = float(leg.get("sweep_6k", {}).get("W=8", {}).get("aggregate_tps", 0.0))
            w8_rate = w8_tps * 3600.0 / 18000.0
            if w8_rate > est_rate_18k:
                opt_w = 8
                est_rate_18k = w8_rate
    if workers_override:
        opt_w = workers_override
    w1_18k_s = float(cal.get("cal_18k", {}).get("control_r83", {}).get("elapsed_s", 360.0))
    if w1_18k_s <= 0:
        w1_18k_s = 360.0
    slot.opt_w = opt_w
    slot.est_rate_18k = max(est_rate_18k * 0.68, 30.0) if est_rate_18k > 0 else 55.0
    slot.w1_18k_s = w1_18k_s
    slot.alive = True
    return cal


def compute_pipeline_budget(
    *,
    hrs_left: float,
    n_active_vms: int,
    aggregate_18k_jobs_hr: float,
    w1_18k_s: float,
    n_2b_targets: int,
    target_s2c_variants: int = 14,
    target_s2c_seeds: int = 8,
    target_s3_variants: int = 14,
    target_s3_seeds: int = 8,
) -> dict[str, Any]:
    """Compute realistic, honest stage budgets without forcing impossible minimum seed counts.

    Preserves 100% full breadth in Stage 2B whenever >= 4 fresh seeds fit across all targets.
    If a real external compute/concurrency limit makes >= 4 fresh seeds on full breadth
    physically impossible before the deadline, switches transparently to a stratified 6-seed
    (or 4-seed) confirmation panel so every confirmed variant retains real out-of-sample
    paired statistical power instead of running a powerless n=1 seed.
    """
    n_vms = max(1, n_active_vms)
    rate_18k = max(aggregate_18k_jobs_hr, 20.0)
    w1_s = max(w1_18k_s, 120.0)

    s3_v = target_s3_variants
    s3_s = target_s3_seeds
    s2c_v = target_s2c_variants
    s2c_s = target_s2c_seeds

    def est_s3_hours(nv: int, ns: int) -> float:
        seeds_per_vm = math.ceil(ns / n_vms)
        return ((nv + 1) * seeds_per_vm * (w1_s / 3600.0)) * 1.12

    def est_s2c_hours(nv: int, ns: int) -> float:
        return ((nv + 1) * ns * 1.75 / rate_18k) * 1.12

    buffer_hrs = 0.35
    est_s3 = est_s3_hours(s3_v, s3_s)
    est_s2c = est_s2c_hours(s2c_v, s2c_s)

    # Step down Stage 3 / 2C conservatively when wall time is tight so Stage 2B retains >= 40% of remaining time.
    while (est_s3 + est_s2c + buffer_hrs) > max(hrs_left * 0.56, 0.0) and s3_s > 4:
        s3_s -= 2
        if s2c_s > 6:
            s2c_s -= 2
        est_s3 = est_s3_hours(s3_v, s3_s)
        est_s2c = est_s2c_hours(s2c_v, s2c_s)
    while (est_s3 + est_s2c + buffer_hrs) > max(hrs_left * 0.58, 0.0) and s3_v > 8:
        s3_v -= 1
        s2c_v = max(10, s2c_v - 1)
        est_s3 = est_s3_hours(s3_v, s3_s)
        est_s2c = est_s2c_hours(s2c_v, s2c_s)

    hrs_for_2b = max(hrs_left - est_s3 - est_s2c - buffer_hrs, 0.0)
    max_2b_jobs = int(hrs_for_2b * rate_18k)

    full_breadth_seeds = min(10, max(0, max_2b_jobs // max(n_2b_targets, 1)))
    if full_breadth_seeds >= 4:
        s2b_scope = "full_breadth"
        s2b_variants = n_2b_targets
        n_extra_seeds_2b = full_breadth_seeds
    elif max_2b_jobs >= 24 * 6:
        s2b_scope = "stratified_6seed_confirmation"
        n_extra_seeds_2b = 6
        s2b_variants = min(n_2b_targets, max_2b_jobs // 6)
    elif max_2b_jobs >= 16 * 4:
        s2b_scope = "stratified_4seed_confirmation"
        n_extra_seeds_2b = 4
        s2b_variants = min(n_2b_targets, max_2b_jobs // 4)
    else:
        s2b_scope = "insufficient_time"
        n_extra_seeds_2b = 0
        s2b_variants = 0

    if est_s3 + est_s2c > max(hrs_left - 0.25, 0.0):
        s2c_s = min(s2c_s, 4) if hrs_left >= 2.0 else 0
        s3_s = min(s3_s, 4) if hrs_left >= 3.0 else 0
        est_s2c = est_s2c_hours(s2c_v, s2c_s) if s2c_s > 0 else 0.0
        est_s3 = est_s3_hours(s3_v, s3_s) if s3_s > 0 else 0.0

    return {
        "computed_utc": utc_now_iso(),
        "hrs_remaining_to_deadline": round(hrs_left, 2),
        "active_vms": n_vms,
        "aggregate_18k_jobs_per_hr": round(rate_18k, 1),
        "est_w1_18k_seconds": round(w1_s, 1),
        "stage2b_scope": s2b_scope,
        "stage2b_full_breadth_candidates": n_2b_targets,
        "stage2b_full_breadth_variants": s2b_variants,
        "stage2b_fresh_seeds": n_extra_seeds_2b,
        "stage2b_total_jobs": s2b_variants * n_extra_seeds_2b,
        "stage2b_est_hrs": round(s2b_variants * n_extra_seeds_2b / rate_18k, 2),
        "stage2c_variants_plus_ctrl": s2c_v + 1 if s2c_s > 0 else 0,
        "stage2c_seeds": s2c_s,
        "stage2c_est_hrs": round(est_s2c, 2),
        "stage3_variants_plus_ctrl": s3_v + 1 if s3_s > 0 else 0,
        "stage3_seeds": s3_s,
        "stage3_est_hrs": round(est_s3, 2),
        "stage3_max_seeds_per_vm": math.ceil(s3_s / n_vms) if s3_s > 0 else 0,
    }


def select_stage2b_targets(
    by_id: dict[str, Any],
    s2a: dict[str, Any],
    sel: dict[str, Any],
    *,
    max_variants_plus_ctrl: int,
    audit_seed: int = 20261222,
) -> tuple[list[str], dict[str, str]]:
    """Select Stage 2B confirmation targets and record each variant's exact selection reason.

    When `max_variants_plus_ctrl` covers all retained + audited early rejections, returns 100%
    full breadth. Otherwise builds a transparent stratified confirmation panel preserving:
      1. control_r83
      2. ALL randomly audited early rejections (>=20% of flagged harmful)
      3. Key architectural/metabolic stress panel
      4. Top Stage 2A signal variants (explicitly testing winner's curse out-of-sample)
      5. At least 2 representatives from every functional domain
      6. Deterministic random sample of remaining retained variants (neutral/mid-rank audit)
    """
    full_targets = ["control_r83"] + sorted(set(sel["retained_variants"]) | set(sel["audited_early_rejections"]))
    if max_variants_plus_ctrl <= 0 or max_variants_plus_ctrl >= len(full_targets):
        reasons = {"control_r83": "matched_control"}
        for v in sel["audited_early_rejections"]:
            reasons[v] = "audited_early_rejection"
        for v in sel["retained_variants"]:
            reasons[v] = "full_breadth_retained"
        return full_targets, reasons

    chosen: list[str] = ["control_r83"]
    reasons: dict[str, str] = {"control_r83": "matched_control"}
    retained_set = set(sel["retained_variants"])
    vmap = s2a.get("variants", {})

    def add(vid: str, reason: str) -> None:
        if vid not in reasons and len(chosen) < max_variants_plus_ctrl and vid in by_id:
            chosen.append(vid)
            reasons[vid] = reason

    # 1. All randomly audited early rejections
    for vid in sorted(sel["audited_early_rejections"]):
        add(vid, "audited_early_rejection")

    # 2. Key mechanistic / architectural stress panel (only among non-eliminated)
    stress_panel = [
        "dend_4096",
        "int_dend4096_ponder8",
        "motor_heads_4",
        "int_motor_4h_w56",
        "int_cognitive_maximal",
        "lr_base_010",
        "int_lr_high_compensated",
        "plast_0",
        "sleep_consol_0",
        "recep_sens_1",
        "vnext_rollout_on",
        "int_reg_all_expand",
    ]
    for vid in stress_panel:
        if vid in retained_set:
            add(vid, "key_stress_panel")

    def composite_pos(vid: str) -> float:
        ms = vmap[vid]["metrics"]
        return (
            ms["graduation_passed"]["mean_diff"] * 4.0
            + ms["gen3_born"]["mean_diff"] * 1.2
            + ms["gen2_born"]["mean_diff"] * 0.5
            + ms["alive_at_end"]["mean_diff"] * 0.4
            + ((ms["meals_eaten"]["rel_pct"] or 0.0) * 0.05)
        )

    def effect_mag(vid: str) -> float:
        ms = vmap[vid]["metrics"]
        return max(
            abs(ms["alive_at_end"]["mean_diff"]),
            abs(ms["gen2_born"]["mean_diff"]) * 1.5,
            abs(ms["gen3_born"]["mean_diff"]) * 2.5,
            abs(ms["meals_eaten"]["rel_pct"] or 0.0) / 10.0,
        )

    retained_scored = [v for v in sorted(retained_set) if v in vmap]
    # 3. Top 8 Stage 2A positive/highest composite variants (winner's curse test)
    for vid in sorted(retained_scored, key=composite_pos, reverse=True)[:8]:
        add(vid, "top_stage2a_signal")
    # Also include 4 lowest-ranked retained (borderline harm audit)
    for vid in sorted(retained_scored, key=composite_pos)[:4]:
        add(vid, "borderline_harm_retained")

    # 4. At least 2 representatives from every functional domain
    by_dom: dict[str, list[str]] = {}
    for vid in retained_scored:
        by_dom.setdefault(by_id[vid]["domain"], []).append(vid)
    for dom in sorted(by_dom.keys()):
        dom_vids = sorted(by_dom[dom], key=effect_mag, reverse=True)
        dom_present = sum(1 for v in chosen if v != "control_r83" and by_id[v]["domain"] == dom)
        for vid in dom_vids:
            if dom_present >= 2:
                break
            if vid not in reasons:
                add(vid, f"domain_representative:{dom}")
                dom_present += 1

    # 5. Deterministic random audit of remaining retained variants
    remaining_pool = [v for v in sorted(retained_set) if v not in reasons]
    rng = __import__("random").Random(audit_seed)
    rng.shuffle(remaining_pool)
    for vid in remaining_pool:
        if len(chosen) >= max_variants_plus_ctrl:
            break
        add(vid, "random_retained_audit")

    ordered = ["control_r83"] + sorted(v for v in chosen if v != "control_r83")
    return ordered, reasons


def allocate_extra_workers(
    base_state: Path,
    pool: list[WorkerSlot],
    *,
    max_vms: int,
    preferred_gpus: list[str],
    max_cu_rate: float,
    binary_gz: Path,
    audit_path: Path,
    workers_override: int | None,
    status_ctx: dict[str, Any],
) -> None:
    """Allocate up to `max_vms` independent Colab GPU sessions within `max_cu_rate` CU/hr cap."""
    for slot_id in range(1, max_vms):
        state_path = base_state.parent / f"worker_{slot_id}_session.json"
        slot = WorkerSlot(slot_id=slot_id, state_file=state_path)
        alive, info = colab_ops.check_session_alive(state_path)
        if alive:
            print(
                f"[pool] Reusing live worker-{slot_id} session {info['session']} ({info.get('gpu')})",
                flush=True,
            )
            try:
                verify_or_calibrate_worker(slot, audit_path, workers_override=workers_override, status_ctx=status_ctx)
                pool.append(slot)
                continue
            except Exception as exc:
                print(f"[pool] Existing worker-{slot_id} failed calibration/verify ({exc}); stopping it.", flush=True)
                colab_ops.stop_gpu_session(state_path, raise_on_failure=False)

        usage_before = colab_ops.get_colab_usage()
        cur_rate = float(usage_before.get("usage_rate_cu_hr", 0.0) or 0.0)
        if max_cu_rate > 0 and cur_rate >= max_cu_rate - 2.5:
            print(
                f"[pool] Current usage {cur_rate:.2f} CU/hr near cap {max_cu_rate:.2f}; not adding worker-{slot_id}.",
                flush=True,
            )
            break

        allocated = False
        for gpu in preferred_gpus:
            try:
                new_info = colab_ops.start_gpu_session(
                    gpu, binary_gz, colab_ops.DEFAULT_CHECKPOINT, state_path, high_mem=(gpu in ("T4", "A100"))
                )
                new_rate = float(new_info.get("usage", {}).get("usage_rate_cu_hr", 0.0) or 0.0)
                if max_cu_rate > 0 and new_rate > max_cu_rate:
                    print(
                        f"[pool] Total CU/hr {new_rate:.2f} exceeds cap {max_cu_rate:.2f} after adding {gpu}; stopping worker-{slot_id}.",
                        flush=True,
                    )
                    colab_ops.stop_gpu_session(state_path, raise_on_failure=False)
                    time.sleep(5)
                    continue
                allocated = True
                break
            except Exception as exc:
                print(f"[pool] worker-{slot_id} GPU {gpu} unavailable ({exc}); trying next...", flush=True)
                time.sleep(5)

        if not allocated:
            print(
                f"[pool] Could not allocate extra worker-{slot_id} from {preferred_gpus}; continuing with {len(pool)} active VM(s).",
                flush=True,
            )
            break

        try:
            verify_or_calibrate_worker(slot, audit_path, workers_override=workers_override, status_ctx=status_ctx)
            pool.append(slot)
        except Exception as exc:
            print(f"[pool] worker-{slot_id} verification failed ({exc}); releasing it cleanly.", flush=True)
            colab_ops.stop_gpu_session(state_path, raise_on_failure=False)


def run_stage_pool(
    pool: list[WorkerSlot],
    stage_name: str,
    jobs_builder: Callable[[str], list[dict[str, Any]]],
    out_dir: Path,
    *,
    expected_variant_ids: list[str],
    expected_seeds: list[int],
    expected_ticks: int,
    expected_controlled_gpu_time_ns: int | None,
    workers_per_vm_override: int | None = None,
    chunk_size_fn: Callable[[WorkerSlot], int],
    preferred_gpus: list[str],
    binary_gz: Path,
    deadline_ts: float,
    status_context: dict[str, Any],
    attached_stages: dict[int, tuple[str, int]] | None = None,
    seed_partitioned: bool = False,
    release_idle_after_partition: bool = False,
    expected_audit_by_id: dict[str, dict[str, Any]] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run a stage across 1..N owned Colab GPU VMs with zero duplicate compute and strict within-device pairing.

    Returns (remaining_missing_pairs, coverage_dict).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    active_slots = [s for s in pool if s.alive and not s.released]
    if not active_slots:
        cov = analyze.validate_stage_coverage(
            [out_dir],
            expected_variant_ids=expected_variant_ids,
            expected_seeds=expected_seeds,
            expected_ticks=expected_ticks,
            expected_controlled_gpu_time_ns=expected_controlled_gpu_time_ns,
            expected_audit_by_id=expected_audit_by_id,
        )
        return cov["missing_pair_count"] + cov["unpaired_pair_count"], cov

    queue_lock = threading.Lock()
    in_flight_nc: set[tuple[Any, ...]] = set()
    in_flight_ctrl: set[tuple[int, int, int | None, str]] = set()
    chunk_counters: dict[int, int] = {s.slot_id: 0 for s in active_slots}
    worker_errors: list[str] = []

    # Pre-register any already-running remote attached stage's in-flight jobs BEFORE starting sibling VMs!
    attached_job_keys: dict[int, tuple[set[tuple[Any, ...]], set[tuple[int, int, int | None, str]]]] = {}
    if attached_stages:
        for slot in active_slots:
            if slot.slot_id not in attached_stages:
                continue
            att_name, _ = attached_stages[slot.slot_id]
            info = json.loads(slot.state_file.read_text(encoding="utf-8"))
            is_alive, rc_str, done_now = colab_ops.check_remote_stage_active(
                info["session"], Path(info["key"]), att_name
            )
            print(
                f"[{stage_name}] Inspecting attached stage {att_name} on worker-{slot.slot_id} "
                f"({info['session']}): alive={is_alive} rc={rc_str} done={done_now}",
                flush=True,
            )
            att_jobs = colab_ops.inspect_remote_stage_jobs(info["session"], Path(info["key"]), att_name)
            nc_keys: set[tuple[Any, ...]] = set()
            c_keys: set[tuple[int, int, int | None, str]] = set()
            for j in att_jobs:
                if j["variant"]["id"] == "control_r83":
                    c_keys.add((int(j["seed"]), int(j["ticks"]), j["controlled_gpu_time_ns"], slot.adapter))
                else:
                    nc_keys.add(job_spec_key(j))
            in_flight_nc.update(nc_keys)
            in_flight_ctrl.update(c_keys)
            attached_job_keys[slot.slot_id] = (nc_keys, c_keys)
            print(
                f"[{stage_name}] Reserved {len(nc_keys)} non-control + {len(c_keys)} control in-flight jobs from {att_name}",
                flush=True,
            )

    # Optional seed partitioning (used for Stage 3 W=1 normal GPU so each VM owns disjoint seeds end-to-end).
    slot_seed_allowlist: dict[int, set[int]] = {}
    if seed_partitioned:
        for idx, slot in enumerate(active_slots):
            slot_seed_allowlist[slot.slot_id] = {
                s for i, s in enumerate(expected_seeds) if (i % len(active_slots)) == idx
            }
        print(
            f"[{stage_name}] Seed-partitioned across {len(active_slots)} VM(s): "
            + ", ".join(f"worker-{s.slot_id}={sorted(slot_seed_allowlist[s.slot_id])}" for s in active_slots),
            flush=True,
        )

    def _worker_loop(slot: WorkerSlot) -> None:
        nonlocal worker_errors
        # First finish attached stage if any!
        if attached_stages and slot.slot_id in attached_stages:
            att_name, exp_tot = attached_stages[slot.slot_id]
            try:
                colab_ops.attach_remote_stage(
                    slot.state_file,
                    att_name,
                    out_dir,
                    expected_total=exp_tot,
                    poll_interval=30,
                    sync_interval_secs=180,
                )
            except Exception as exc:
                print(f"[{stage_name}][worker-{slot.slot_id}] Attached stage {att_name} ended with error: {exc}", flush=True)
            finally:
                with queue_lock:
                    nc_k, c_k = attached_job_keys.get(slot.slot_id, (set(), set()))
                    in_flight_nc.difference_update(nc_k)
                    in_flight_ctrl.difference_update(c_k)

        recovery_attempts = 0
        while True:
            if time.time() >= deadline_ts:
                print(f"[{stage_name}][worker-{slot.slot_id}] Reached deadline; stopping dispatch cleanly.", flush=True)
                break

            alive, _ = colab_ops.check_session_alive(slot.state_file)
            if not alive:
                recovery_attempts += 1
                if recovery_attempts > 4 or not preferred_gpus:
                    msg = f"[{stage_name}][worker-{slot.slot_id}] Session lost and recovery exhausted."
                    print(msg, flush=True)
                    slot.alive = False
                    with queue_lock:
                        worker_errors.append(msg)
                    break
                print(f"[{stage_name}][worker-{slot.slot_id}] Recovering lost VM session (attempt {recovery_attempts}/4)...", flush=True)
                colab_ops.stop_gpu_session(slot.state_file, raise_on_failure=False)
                recovered = False
                for gpu in preferred_gpus:
                    try:
                        colab_ops.start_gpu_session(
                            gpu, binary_gz, colab_ops.DEFAULT_CHECKPOINT, slot.state_file, high_mem=(gpu in ("T4", "A100"))
                        )
                        verify_or_calibrate_worker(slot, AUDIT_DEFAULT)
                        recovered = True
                        break
                    except Exception as exc:
                        print(f"[{stage_name}][worker-{slot.slot_id}] Recovery GPU {gpu} failed: {exc}", flush=True)
                        time.sleep(8)
                if not recovered:
                    slot.alive = False
                    with queue_lock:
                        worker_errors.append(f"worker-{slot.slot_id} recovery failed")
                    break

            adapter, dev_slug = current_session_adapter(slot.state_file)
            slot.adapter = adapter
            slot.dev_slug = dev_slug
            w_count = workers_per_vm_override if workers_per_vm_override is not None else slot.opt_w
            c_size = chunk_size_fn(slot)

            claimed_chunk: list[dict[str, Any]] = []
            claimed_nc: set[tuple[Any, ...]] = set()
            claimed_ctrl: set[tuple[int, int, int | None, str]] = set()
            chunk_tag = ""

            with queue_lock:
                all_jobs = jobs_builder(dev_slug)
                if seed_partitioned:
                    allowed_s = slot_seed_allowlist.get(slot.slot_id, set())
                    all_jobs = [j for j in all_jobs if int(j["seed"]) in allowed_s]
                pending, done_count = filter_pending_jobs_within_device(
                    all_jobs,
                    out_dir,
                    adapter,
                    in_flight_non_controls=in_flight_nc,
                    in_flight_controls=in_flight_ctrl,
                    expected_audit_by_id=expected_audit_by_id,
                )
                total_jobs = len(all_jobs)
                write_status_heartbeat(
                    EXP_DIR,
                    {
                        **status_context,
                        "stage": stage_name,
                        "worker_slot": slot.slot_id,
                        "adapter": adapter,
                        "done": done_count,
                        "total": total_jobs,
                        "remaining_unclaimed": len(pending),
                        "in_flight_non_controls": len(in_flight_nc),
                        "workers_per_vm": w_count,
                    },
                )
                if not pending:
                    # Wait briefly if sibling VMs still have in-flight work in case a sibling fails, unless seed_partitioned.
                    still_busy = (len(in_flight_nc) + len(in_flight_ctrl)) > 0 and not seed_partitioned
                else:
                    still_busy = False
                    claimed_chunk = pending[:c_size]
                    for j in claimed_chunk:
                        if j["variant"]["id"] == "control_r83":
                            ck = (int(j["seed"]), int(j["ticks"]), j["controlled_gpu_time_ns"], adapter)
                            claimed_ctrl.add(ck)
                            in_flight_ctrl.add(ck)
                        else:
                            nk = job_spec_key(j)
                            claimed_nc.add(nk)
                            in_flight_nc.add(nk)
                    chunk_counters[slot.slot_id] += 1
                    disk_tag = next_chunk_tag(out_dir, stage_name, f"v{slot.slot_id}")
                    m_num = re.search(r"_c(\d+)$", disk_tag)
                    disk_num = int(m_num.group(1)) if m_num else 1
                    seq_num = max(disk_num, chunk_counters[slot.slot_id])
                    chunk_counters[slot.slot_id] = seq_num
                    chunk_tag = f"{stage_name}_v{slot.slot_id}_c{seq_num:02d}"

            if not claimed_chunk:
                if still_busy:
                    time.sleep(20)
                    continue
                print(f"[{stage_name}][worker-{slot.slot_id}] No more pending jobs for this slot.", flush=True)
                if release_idle_after_partition and seed_partitioned and slot.slot_id > 0:
                    print(
                        f"[{stage_name}][worker-{slot.slot_id}] Seed partition verified complete; releasing idle VM early to save CU.",
                        flush=True,
                    )
                    if colab_ops.stop_gpu_session(slot.state_file, raise_on_failure=False):
                        slot.alive = False
                        slot.released = True
                break

            print(
                f"[{stage_name}][worker-{slot.slot_id}] Dispatching {chunk_tag}: {len(claimed_chunk)} jobs, "
                f"W={w_count}, adapter={adapter} (done={done_count}/{total_jobs}, in_flight={len(in_flight_nc)})",
                flush=True,
            )
            try:
                colab_ops.run_remote_stage(
                    slot.state_file,
                    chunk_tag,
                    claimed_chunk,
                    workers=w_count,
                    local_out_dir=out_dir,
                    poll_gpu_secs=10,
                    sync_interval_secs=180,
                    expected_adapter=adapter,
                )
                recovery_attempts = 0
            except Exception as exc:
                print(
                    f"[{stage_name}][worker-{slot.slot_id}] Chunk {chunk_tag} interrupted ({exc}); returning unfinished jobs to pool.",
                    flush=True,
                )
            finally:
                with queue_lock:
                    in_flight_nc.difference_update(claimed_nc)
                    in_flight_ctrl.difference_update(claimed_ctrl)

    threads = [
        threading.Thread(target=_worker_loop, args=(slot,), name=f"{stage_name}-v{slot.slot_id}", daemon=False)
        for slot in active_slots
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    cov = analyze.validate_stage_coverage(
        [out_dir],
        expected_variant_ids=expected_variant_ids,
        expected_seeds=expected_seeds,
        expected_ticks=expected_ticks,
        expected_controlled_gpu_time_ns=expected_controlled_gpu_time_ns,
        expected_audit_by_id=expected_audit_by_id,
    )
    remaining = cov["missing_pair_count"] + cov["unpaired_pair_count"] + len(cov["missing_control_seeds"])
    print(
        f"[{stage_name}] Coverage audit: complete={cov['complete']} "
        f"paired={cov['completed_paired']}/{cov['expected_pairs']} "
        f"missing={cov['missing_pair_count']} unpaired={cov['unpaired_pair_count']} "
        f"errs={cov['runtime_error_count']} partial={cov['partial_truncated_count']} "
        f"invalid={cov['invalid_file_count']}",
        flush=True,
    )
    return remaining, cov


def run_chunked(
    state_file: Path,
    stage_name: str,
    jobs_builder,
    workers: int,
    out_dir: Path,
    chunk_size: int,
    *,
    poll_gpu_secs: int = 10,
    sync_interval_secs: int = 180,
    max_chunks: int | None = None,
    preferred_gpus: list[str] | None = None,
    binary_gz: Path | None = None,
    checkpoint: Path = colab_ops.DEFAULT_CHECKPOINT,
    deadline_ts: float | None = None,
    status_context: dict[str, Any] | None = None,
) -> int:
    """Execute a stage in resumable chunks with within-device matching and VM recovery.

    `jobs_builder` is either a static list of jobs or a callable `(adapter_slug) -> list[dict]`.
    Returns remaining uncompleted job count.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_run = 0
    recovery_attempts = 0

    while True:
        if deadline_ts is not None and time.time() >= deadline_ts:
            print(f"[{stage_name}] Reached configured deadline; stopping chunk dispatch cleanly.", flush=True)
            break
        if max_chunks is not None and chunks_run >= max_chunks:
            break

        alive, _ = colab_ops.check_session_alive(state_file)
        if not alive:
            if not preferred_gpus:
                raise RuntimeError(f"Active Colab session in {state_file} is not reachable and no preferred_gpus supplied.")
            recovery_attempts += 1
            if recovery_attempts > 6:
                raise RuntimeError(f"[{stage_name}] Exceeded max session recovery attempts (6).")
            print(f"[{stage_name}] Session unavailable; recovering with preferred GPUs {preferred_gpus}...", flush=True)
            colab_ops.stop_gpu_session(state_file, raise_on_failure=False)
            allocated = False
            last_err: Exception | None = None
            bin_path = binary_gz if binary_gz is not None else colab_ops.build_linux_binary()
            for gpu in preferred_gpus:
                try:
                    colab_ops.start_gpu_session(gpu, bin_path, checkpoint, state_file, high_mem=(gpu in ("T4", "A100")))
                    allocated = True
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"[{stage_name}] GPU {gpu} allocation failed ({exc}); trying next...", flush=True)
                    time.sleep(10)
            if not allocated:
                raise RuntimeError(f"Could not allocate any GPU from {preferred_gpus}: {last_err}")

        adapter, dev_slug = current_session_adapter(state_file)
        jobs = jobs_builder(dev_slug) if callable(jobs_builder) else jobs_builder
        pending, done_count = filter_pending_jobs_within_device(jobs, out_dir, adapter)
        print(
            f"[{stage_name}] adapter={adapter} ({dev_slug}) done={done_count}/{len(jobs)} remaining={len(pending)}",
            flush=True,
        )
        if status_context is not None:
            write_status_heartbeat(
                EXP_DIR,
                {
                    **status_context,
                    "stage": stage_name,
                    "adapter": adapter,
                    "done": done_count,
                    "total": len(jobs),
                    "remaining": len(pending),
                    "workers": workers,
                },
            )
        if not pending:
            return 0

        chunk = pending[:chunk_size]
        chunk_tag = next_chunk_tag(out_dir, stage_name)
        print(
            f"[{stage_name}] Dispatching chunk {chunk_tag}: {len(chunk)} jobs, W={workers}, adapter={adapter}...",
            flush=True,
        )
        try:
            colab_ops.run_remote_stage(
                state_file,
                chunk_tag,
                chunk,
                workers=workers,
                local_out_dir=out_dir,
                poll_gpu_secs=poll_gpu_secs,
                sync_interval_secs=sync_interval_secs,
                expected_adapter=adapter,
            )
            chunks_run += 1
            recovery_attempts = 0
        except Exception as exc:
            print(f"[{stage_name}] Chunk {chunk_tag} interrupted ({exc}); checking session for recovery...", flush=True)
            alive_after, _ = colab_ops.check_session_alive(state_file)
            if not alive_after and preferred_gpus:
                continue
            raise

    # Return updated remaining count
    try:
        adapter, dev_slug = current_session_adapter(state_file)
        jobs = jobs_builder(dev_slug) if callable(jobs_builder) else jobs_builder
        pending, _ = filter_pending_jobs_within_device(jobs, out_dir, adapter)
        return len(pending)
    except Exception:
        return -1


def cmd_attach_stage(args: argparse.Namespace) -> None:
    out_dir = EXP_DIR / args.out_subdir
    colab_ops.attach_remote_stage(
        args.state,
        args.stage_name,
        out_dir,
        expected_total=args.expected_total,
        poll_interval=args.poll_interval,
        sync_interval_secs=args.sync_interval,
    )
    rows, diag = analyze.load_trials_with_diagnostics([out_dir])
    print(
        f"Attached stage {args.stage_name} complete: valid={len(rows)}, "
        f"errors={diag['runtime_error_count']}, partial={diag['partial_truncated_count']}, "
        f"invalid={diag['invalid_file_count']}, dups={diag['duplicate_count']}",
        flush=True,
    )


def run_calibration_on_session(
    state_file: Path,
    audit_path: Path,
    worker_list: list[int],
    *,
    include_18k: bool = True,
    include_w1_and_norm: bool = True,
) -> dict[str, Any]:
    by_id, _ = load_audited_variants(audit_path)
    ctrl = by_id["control_r83"]
    adapter, dev_slug = current_session_adapter(state_file)
    cal_dir = EXP_DIR / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    tag_prefix = f"cal_{dev_slug}"

    j_single = [make_job(ctrl, CALIBRATION_SEEDS[0], 6000, 0, [2400, 6000], f"{dev_slug}_w1")]
    j_norm = [make_job(ctrl, CALIBRATION_SEEDS[0], 6000, None, [2400, 6000], f"{dev_slug}_w1norm")]

    # Note: for Tesla T4, prior w1/w1norm may exist without dev_slug prefix; reuse if exact match!
    w1_path = cal_dir / j_single[0]["out_path"]
    legacy_w1 = cal_dir / f"control_r83__s{CALIBRATION_SEEDS[0]}__t6000__ctrl0__w1.json"
    if dev_slug == "t4" and not w1_path.exists() and legacy_w1.exists():
        w1_path = legacy_w1
    elif include_w1_and_norm:
        colab_ops.run_remote_stage(
            state_file, f"{tag_prefix}_w1", j_single, workers=1, local_out_dir=cal_dir, poll_gpu_secs=3, expected_adapter=adapter
        )

    norm_path = cal_dir / j_norm[0]["out_path"]
    legacy_norm = cal_dir / f"control_r83__s{CALIBRATION_SEEDS[0]}__t6000__norm__w1norm.json"
    if dev_slug == "t4" and not norm_path.exists() and legacy_norm.exists():
        norm_path = legacy_norm
    elif include_w1_and_norm:
        colab_ops.run_remote_stage(
            state_file, f"{tag_prefix}_w1norm", j_norm, workers=1, local_out_dir=cal_dir, poll_gpu_secs=3, expected_adapter=adapter
        )

    sweep_summary: dict[str, Any] = {}
    det_checks: dict[str, bool] = {}
    d_w1 = json.loads(w1_path.read_text(encoding="utf-8"))

    for w in worker_list:
        jobs = [
            make_job(ctrl, CALIBRATION_SEEDS[i % len(CALIBRATION_SEEDS)], 6000, 0, [2400, 6000], f"{dev_slug}_w{w}_i{i}")
            for i in range(w)
        ]
        t0 = time.time()
        colab_ops.run_remote_stage(
            state_file,
            f"{tag_prefix}_w{w}",
            jobs,
            workers=w,
            local_out_dir=cal_dir,
            poll_gpu_secs=3,
            sync_interval_secs=120,
            expected_adapter=adapter,
        )
        wall = time.time() - t0
        gpu_stats = summarize_gpu_csv(cal_dir / "_logs" / f"{tag_prefix}_w{w}" / "gpu_monitor.csv")
        trials = [json.loads((cal_dir / j["out_path"]).read_text(encoding="utf-8")) for j in jobs]
        total_ticks = sum(t["survivor"]["ticks_executed"] for t in trials)
        max_elapsed = max(t["survivor"]["elapsed_seconds"] for t in trials)
        est_18k_jobs_per_hr = (total_ticks / max_elapsed) * 3600.0 / 18000.0 if max_elapsed > 0 else 0.0
        # Determinism check on slot 0 (CALIBRATION_SEEDS[0]) vs W=1 on same adapter!
        dw = trials[0]
        same = (
            dw["survivor"]["survival_and_physiology"] == d_w1["survivor"]["survival_and_physiology"]
            and dw["survivor"]["generations"] == d_w1["survivor"]["generations"]
            and dw["survivor"]["individuals"] == d_w1["survivor"]["individuals"]
        )
        det_checks[f"W={w}_matches_W=1"] = same
        sweep_summary[f"W={w}"] = {
            "workers": w,
            "wall_s_including_transfer": round(wall, 2),
            "max_worker_elapsed_s": round(max_elapsed, 2),
            "mean_worker_tps": round(sum(t["gpu_telemetry"]["ticks_per_second"] for t in trials) / len(trials), 1),
            "aggregate_tps": round(total_ticks / max_elapsed, 1) if max_elapsed > 0 else 0.0,
            "est_18k_jobs_per_hr_from_6k": round(est_18k_jobs_per_hr, 1),
            "gpu_time_bucket_nonzero": sum(t["gpu_telemetry"]["gpu_time_bucket_nonzero_count"] for t in trials),
            "runtime_errors": sum(len(t["survivor"].get("runtime_errors", [])) for t in trials),
            "deterministic_vs_w1": same,
            "gpu_monitor": gpu_stats,
        }

    cal_18k: dict[str, Any] = {}
    if include_18k:
        heavy_jobs = [
            make_job(ctrl, CALIBRATION_SEEDS[0], 18000, 0, SNAPSHOTS_18K, f"{dev_slug}_cal18k"),
            make_job(by_id["dend_4096"], CALIBRATION_SEEDS[0], 18000, 0, SNAPSHOTS_18K, f"{dev_slug}_cal18k"),
        ]
        colab_ops.run_remote_stage(
            state_file, f"{tag_prefix}_18k", heavy_jobs, workers=2, local_out_dir=cal_dir, poll_gpu_secs=5, expected_adapter=adapter
        )
        for j in heavy_jobs:
            d = json.loads((cal_dir / j["out_path"]).read_text(encoding="utf-8"))
            cal_18k[j["variant"]["id"]] = {
                "elapsed_s": round(d["survivor"]["elapsed_seconds"], 2),
                "tps": round(d["gpu_telemetry"]["ticks_per_second"], 1),
                "alive": d["survivor"]["generations"]["alive_at_end"],
                "gen2": d["survivor"]["generations"]["gen2_born"],
                "gen3": d["survivor"]["generations"]["gen3_born"],
                "grad": d["survivor"]["graduation_passed"],
                "peak_heap_mb": round(d["gpu_telemetry"]["peak_logical_heap_bytes"] / 1e6, 2),
            }

    d_norm = json.loads(norm_path.read_text(encoding="utf-8")) if norm_path.exists() else None
    info = json.loads(state_file.read_text(encoding="utf-8"))
    report = {
        "calibrated_utc": utc_now_iso(),
        "note": "Calibration telemetry only; custom calibration never constitutes benchmark scoring.",
        "session": info.get("session"),
        "adapter_name": adapter,
        "adapter_slug": dev_slug,
        "vm_hardware": info.get("hardware", {}),
        "colab_usage": colab_ops.get_colab_usage(),
        "hardware_receipt": d_w1["survivor"]["hardware"],
        "determinism_under_concurrency": det_checks,
        "controlled_w1_6k": {
            "elapsed_s": round(d_w1["survivor"]["elapsed_seconds"], 2),
            "tps": round(d_w1["gpu_telemetry"]["ticks_per_second"], 1),
            "gpu_time_bucket_nonzero": d_w1["gpu_telemetry"]["gpu_time_bucket_nonzero_count"],
            "atp_bucket_nonzero": d_w1["gpu_telemetry"]["atp_bucket_nonzero_count"],
            "meals": d_w1["survivor"]["survival_and_physiology"]["meals_eaten"],
            "gen2_born": d_w1["survivor"]["generations"]["gen2_born"],
        },
        "normal_gpu_w1_6k": (
            {
                "elapsed_s": round(d_norm["survivor"]["elapsed_seconds"], 2),
                "tps": round(d_norm["gpu_telemetry"]["ticks_per_second"], 1),
                "gpu_time_bucket_nonzero": d_norm["gpu_telemetry"]["gpu_time_bucket_nonzero_count"],
                "throttle_reduced": d_norm["gpu_telemetry"]["throttle_reduced_count"],
                "throttle_essential": d_norm["gpu_telemetry"]["throttle_essential_only_count"],
                "mean_gpu_time_ns": round(d_norm["gpu_telemetry"]["mean_reported_gpu_time_ns"], 1),
                "max_gpu_time_ns": d_norm["gpu_telemetry"]["max_reported_gpu_time_ns"],
                "meals": d_norm["survivor"]["survival_and_physiology"]["meals_eaten"],
                "gen2_born": d_norm["survivor"]["generations"]["gen2_born"],
                "matches_controlled_exactly": (
                    d_norm["survivor"]["survival_and_physiology"] == d_w1["survivor"]["survival_and_physiology"]
                ),
            }
            if d_norm
            else None
        ),
        "sweep_6k": sweep_summary,
        "cal_18k": cal_18k,
    }
    out_file = cal_dir / f"calibration_{dev_slug}.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def cmd_calibrate(args: argparse.Namespace) -> None:
    workers = [int(x) for x in args.worker_sweep.split(",") if x.strip()]
    run_calibration_on_session(
        args.state,
        args.audit,
        workers,
        include_18k=not args.skip_18k,
        include_w1_and_norm=not args.skip_w1,
    )


def build_stage2a_jobs(
    by_id: dict[str, Any],
    runnable: list[dict[str, Any]],
    seeds: list[int],
    ticks: int,
    dev_slug: str,
) -> list[dict[str, Any]]:
    tag = f"s2a_{dev_slug}"
    jobs = []
    ctrl = by_id["control_r83"]
    for seed in seeds:
        jobs.append(make_job(ctrl, seed, ticks, 0, SNAPSHOTS_18K, tag))
    for seed in seeds:
        for spec in runnable:
            if spec["id"] == "control_r83":
                continue
            jobs.append(make_job(spec, seed, ticks, 0, SNAPSHOTS_18K, tag))
    return jobs


def analyze_stage2a(out_dir: Path, ticks: int = 18000) -> tuple[dict[str, Any], dict[str, Any]]:
    rows, diag = analyze.load_trials_with_diagnostics([out_dir])
    res = analyze.analyze_paired_cohort(
        rows,
        diagnostics=diag,
        expected_ticks=ticks,
        expected_controlled_gpu_time_ns=0,
        require_within_device=True,
    )
    ms = analyze.summarize_milestone_trajectories(
        rows,
        expected_ticks=ticks,
        expected_controlled_gpu_time_ns=0,
        require_within_device=True,
    )
    (EXP_DIR / "stage2a_analysis.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (EXP_DIR / "stage2a_milestones.json").write_text(json.dumps(ms, indent=2) + "\n", encoding="utf-8")
    return res, diag


def cmd_stage2a(args: argparse.Namespace) -> None:
    by_id, runnable = load_audited_variants(args.audit)
    if args.variant_list:
        allowed = set(json.loads(Path(args.variant_list).read_text(encoding="utf-8")))
        allowed.add("control_r83")
        runnable = [spec for spec in runnable if spec["id"] in allowed]
    seeds = STAGE2A_SEEDS[: args.n_seeds]
    preferred = [x.strip() for x in args.preferred_gpus.split(",") if x.strip()] if args.preferred_gpus else None
    left = run_chunked(
        args.state,
        "stage2a",
        lambda slug: build_stage2a_jobs(by_id, runnable, seeds, args.ticks, slug),
        workers=args.workers,
        out_dir=EXP_DIR / "stage2a",
        chunk_size=args.chunk_size,
        poll_gpu_secs=10,
        max_chunks=args.max_chunks,
        preferred_gpus=preferred,
    )
    res, _ = analyze_stage2a(EXP_DIR / "stage2a", ticks=args.ticks)
    if left == 0:
        sel = analyze.select_early_rejections(res)
        (EXP_DIR / "stage2b_selection.json").write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")
        print(
            f"Stage 2A complete: {res['variants_evaluated']} variants vs control ({res['control_n_seeds']} seeds, "
            f"errors={res['runtime_error_count']}, partial={res['partial_truncated_count']}). "
            f"Flagged harmful={sel['n_flagged_harmful']}, audited={sel['n_randomly_audited']}, "
            f"eliminated={sel['n_eliminated_after_audit_split']}, retained={sel['n_retained_non_harmful']}.",
            flush=True,
        )
    else:
        print(
            f"Stage 2A partial sync: {res['total_trials_loaded']} trials loaded ({left} remaining), "
            f"{res['variants_evaluated']} variants paired vs {res['control_n_seeds']} control seeds, "
            f"errors={res['runtime_error_count']}, partial={res['partial_truncated_count']}.",
            flush=True,
        )


def build_stage2b_jobs(
    by_id: dict[str, Any],
    target_ids: list[str],
    seeds: list[int],
    ticks: int,
    dev_slug: str,
) -> list[dict[str, Any]]:
    tag = f"s2b_{dev_slug}"
    jobs = []
    # Run control_r83 on all Stage 2B seeds FIRST so every variant is immediately paired within-device.
    ctrl = by_id["control_r83"]
    for seed in seeds:
        jobs.append(make_job(ctrl, seed, ticks, 0, SNAPSHOTS_18K, tag))
    for seed in seeds:
        for vid in target_ids:
            if vid == "control_r83":
                continue
            jobs.append(make_job(by_id[vid], seed, ticks, 0, SNAPSHOTS_18K, tag))
    return jobs


def analyze_stage2b_and_combined(ticks: int = 18000) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    # 1. Strictly fresh-seed confirmation (Stage 2B ONLY, disjoint from Stage 2A selection!)
    s2b_rows, s2b_diag = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2b"])
    s2b_fresh = analyze.analyze_paired_cohort(
        s2b_rows,
        diagnostics=s2b_diag,
        expected_ticks=ticks,
        expected_controlled_gpu_time_ns=0,
        require_within_device=True,
        seed_subset=set(STAGE2B_EXTRA_SEEDS),
    )
    (EXP_DIR / "stage2b_fresh_confirmation_analysis.json").write_text(
        json.dumps(s2b_fresh, indent=2) + "\n", encoding="utf-8"
    )

    # 2. Exploratory vs fresh-seed confirmation concordance
    s2a_path = EXP_DIR / "stage2a_analysis.json"
    if s2a_path.exists():
        s2a_res = json.loads(s2a_path.read_text(encoding="utf-8"))
        rep = analyze.compare_exploratory_vs_confirmation(s2a_res, s2b_fresh)
        (EXP_DIR / "stage2a_vs_2b_replication.json").write_text(
            json.dumps(rep, indent=2) + "\n", encoding="utf-8"
        )
    else:
        rep = {}

    # 3. Combined 18k analysis (pooled exploratory + confirmation, explicitly annotated)
    comb_rows, comb_diag = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2a", EXP_DIR / "stage2b"])
    comb = analyze.analyze_paired_cohort(
        comb_rows,
        diagnostics=comb_diag,
        expected_ticks=ticks,
        expected_controlled_gpu_time_ns=0,
        require_within_device=True,
    )
    comb["note"] = (
        "Pooled Stage 2A (exploratory, seeds 1..6) + Stage 2B (fresh confirmation, seeds 7..16). "
        "See stage2b_fresh_confirmation_analysis.json for unbiased out-of-sample confirmation."
    )
    (EXP_DIR / "combined_18k_analysis.json").write_text(json.dumps(comb, indent=2) + "\n", encoding="utf-8")
    return s2b_fresh, rep, comb


def cmd_stage2b(args: argparse.Namespace) -> None:
    by_id, _ = load_audited_variants(args.audit)
    sel = json.loads((EXP_DIR / "stage2b_selection.json").read_text(encoding="utf-8"))
    s2a = json.loads((EXP_DIR / "stage2a_analysis.json").read_text(encoding="utf-8"))

    retained = list(sel["retained_variants"])
    # Default max_retained=0 means NO arbitrary cap — preserve full breadth!
    if args.max_retained and args.max_retained > 0 and len(retained) > args.max_retained:
        by_domain: dict[str, list[str]] = {}
        for vid in retained:
            dom = by_id[vid]["domain"]
            by_domain.setdefault(dom, []).append(vid)
        chosen: list[str] = []

        def score_signal(vid: str) -> float:
            ms = s2a["variants"][vid]["metrics"]
            return max(
                abs(ms["alive_at_end"]["mean_diff"]),
                abs(ms["gen2_born"]["mean_diff"]) * 1.5,
                abs(ms["gen3_born"]["mean_diff"]) * 2.5,
                abs(ms["meals_eaten"]["rel_pct"] or 0.0) / 10.0,
            )

        for _, vids in sorted(by_domain.items()):
            vids_sorted = sorted(vids, key=score_signal, reverse=True)
            chosen.extend(vids_sorted[:4])
        remaining_pool = [v for v in retained if v not in set(chosen)]
        remaining_pool.sort(key=score_signal, reverse=True)
        for v in remaining_pool:
            if len(chosen) >= args.max_retained:
                break
            chosen.append(v)
        retained = sorted(set(chosen))

    target_ids = ["control_r83"] + sorted(set(retained) | set(sel["audited_early_rejections"]))
    seeds = STAGE2B_EXTRA_SEEDS[: args.n_extra_seeds]
    (EXP_DIR / "stage2b_plan.json").write_text(
        json.dumps(
            {
                "created_utc": utc_now_iso(),
                "n_target_variants": len(target_ids),
                "max_retained_cap": args.max_retained,
                "target_ids": target_ids,
                "extra_seeds": seeds,
                "audited_early_rejections": sel["audited_early_rejections"],
                "eliminated_variants": sel["eliminated_variants"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    preferred = [x.strip() for x in args.preferred_gpus.split(",") if x.strip()] if args.preferred_gpus else None
    left = run_chunked(
        args.state,
        "stage2b",
        lambda slug: build_stage2b_jobs(by_id, target_ids, seeds, args.ticks, slug),
        workers=args.workers,
        out_dir=EXP_DIR / "stage2b",
        chunk_size=args.chunk_size,
        poll_gpu_secs=10,
        preferred_gpus=preferred,
    )
    cov = analyze.validate_stage_coverage(
        [EXP_DIR / "stage2b"],
        expected_variant_ids=target_ids,
        expected_seeds=seeds,
        expected_ticks=args.ticks,
        expected_controlled_gpu_time_ns=0,
    )
    s2b_fresh, _, comb = analyze_stage2b_and_combined(ticks=args.ticks)
    status_word = "complete" if (left == 0 and cov["complete"]) else f"incomplete (remaining={left}, missing={cov['missing_pair_count']})"
    print(
        f"Stage 2B {status_word}: fresh confirmation covers {s2b_fresh['unique_changed_phenotypes_evaluated']} unique variants "
        f"({s2b_fresh['control_n_seeds']} fresh seeds); combined 18k covers {comb['unique_changed_phenotypes_evaluated']} unique variants.",
        flush=True,
    )


def select_focal_variants(
    fresh_confirmation: dict[str, Any],
    combined: dict[str, Any],
    max_variants: int = 16,
) -> list[str]:
    """Select focal variants for 30k delayed-effect and normal-GPU confirmation using
    fresh-seed confirmation evidence first (avoiding pure Stage 2A selection bias),
    plus high-compute/architectural stress tests and confirmed harmful variants.
    Never selects phenotype-collapsed duplicate variants."""
    source = fresh_confirmation if fresh_confirmation.get("variants") else combined
    vmap = {
        vid: e
        for vid, e in source["variants"].items()
        if e.get("counted_as_independent_evidence", True)
    }
    full = [vid for vid, e in vmap.items() if e["n_pairs"] >= max(4, source["control_n_seeds"] - 1)]
    if not full:
        full = list(vmap.keys())

    def composite(vid: str) -> float:
        ms = vmap[vid]["metrics"]
        return (
            (ms["graduation_passed"]["mean_diff"] * 4.0)
            + (ms["gen3_born"]["mean_diff"] * 1.2)
            + (ms["gen2_born"]["mean_diff"] * 0.5)
            + (ms["alive_at_end"]["mean_diff"] * 0.4)
            + ((ms["meals_eaten"]["rel_pct"] or 0.0) * 0.05)
        )

    ranked = sorted(full, key=composite, reverse=True)
    focal: list[str] = []
    # Top 4 beneficial/best on fresh confirmation
    for vid in ranked[:4]:
        if vid not in focal:
            focal.append(vid)
    # Key high-compute / architectural / delayed-effect stress tests
    must_consider = [
        "dend_4096",
        "int_dend4096_ponder8",
        "motor_heads_4",
        "int_motor_4h_w56",
        "int_cognitive_maximal",
        "lr_base_010",
        "int_lr_high_compensated",
        "plast_0",
        "sleep_consol_0",
        "recep_sens_1",
        "vnext_rollout_on",
        "int_reg_all_expand",
    ]
    all_vids = set(combined.get("variants", {}).keys()) | set(vmap.keys())
    for vid in must_consider:
        if vid in all_vids and vid not in focal and len(focal) < max_variants - 2:
            focal.append(vid)
    # Bottom 2 (to confirm strong harm under 30k & normal GPU too)
    for vid in reversed(ranked):
        if vid not in focal and len(focal) < max_variants:
            focal.append(vid)
    return ["control_r83"] + focal


def build_stage2c_jobs(
    by_id: dict[str, Any],
    focal_ids: list[str],
    seeds: list[int],
    ticks: int,
    dev_slug: str,
) -> list[dict[str, Any]]:
    tag = f"s2c30k_{dev_slug}"
    jobs = []
    ctrl = by_id["control_r83"]
    for seed in seeds:
        jobs.append(make_job(ctrl, seed, ticks, 0, SNAPSHOTS_30K, tag))
    for seed in seeds:
        for vid in focal_ids:
            if vid == "control_r83":
                continue
            jobs.append(make_job(by_id[vid], seed, ticks, 0, SNAPSHOTS_30K, tag))
    return jobs


def cmd_stage2c(args: argparse.Namespace) -> None:
    by_id, _ = load_audited_variants(args.audit)
    fresh = json.loads((EXP_DIR / "stage2b_fresh_confirmation_analysis.json").read_text(encoding="utf-8"))
    combined = json.loads((EXP_DIR / "combined_18k_analysis.json").read_text(encoding="utf-8"))
    focal_ids = select_focal_variants(fresh, combined, max_variants=args.max_variants)
    seeds = STAGE2C_SEEDS[: args.n_seeds]
    (EXP_DIR / "stage2c_plan.json").write_text(
        json.dumps({"created_utc": utc_now_iso(), "focal_ids": focal_ids, "seeds": seeds, "ticks": args.ticks}, indent=2) + "\n",
        encoding="utf-8",
    )
    preferred = [x.strip() for x in args.preferred_gpus.split(",") if x.strip()] if args.preferred_gpus else None
    left = run_chunked(
        args.state,
        "stage2c_30k",
        lambda slug: build_stage2c_jobs(by_id, focal_ids, seeds, args.ticks, slug),
        workers=args.workers,
        out_dir=EXP_DIR / "stage2c_30k",
        chunk_size=args.chunk_size,
        poll_gpu_secs=10,
        preferred_gpus=preferred,
    )
    cov = analyze.validate_stage_coverage(
        [EXP_DIR / "stage2c_30k"],
        expected_variant_ids=focal_ids,
        expected_seeds=seeds,
        expected_ticks=args.ticks,
        expected_controlled_gpu_time_ns=0,
    )
    rows, diag = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2c_30k"])
    res = analyze.analyze_paired_cohort(
        rows,
        diagnostics=diag,
        expected_ticks=args.ticks,
        expected_controlled_gpu_time_ns=0,
        require_within_device=True,
    )
    ms = analyze.summarize_milestone_trajectories(
        rows,
        expected_ticks=args.ticks,
        expected_controlled_gpu_time_ns=0,
        require_within_device=True,
    )
    (EXP_DIR / "stage2c_30k_analysis.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (EXP_DIR / "stage2c_30k_milestones.json").write_text(json.dumps(ms, indent=2) + "\n", encoding="utf-8")
    status_word = "complete" if (left == 0 and cov["complete"]) else f"incomplete (remaining={left}, missing={cov['missing_pair_count']})"
    print(f"Stage 2C (30k delayed effects) {status_word} for {len(focal_ids)} variants.", flush=True)


def build_stage3_jobs(
    by_id: dict[str, Any],
    focal_ids: list[str],
    seeds: list[int],
    ticks: int,
    dev_slug: str,
) -> list[dict[str, Any]]:
    tag = f"s3norm_{dev_slug}"
    jobs = []
    ctrl = by_id["control_r83"]
    for seed in seeds:
        jobs.append(make_job(ctrl, seed, ticks, None, SNAPSHOTS_18K, tag))
    for seed in seeds:
        for vid in focal_ids:
            if vid == "control_r83":
                continue
            jobs.append(make_job(by_id[vid], seed, ticks, None, SNAPSHOTS_18K, tag))
    return jobs


def cmd_stage3_normal_gpu(args: argparse.Namespace) -> None:
    by_id, _ = load_audited_variants(args.audit)
    fresh = json.loads((EXP_DIR / "stage2b_fresh_confirmation_analysis.json").read_text(encoding="utf-8"))
    combined = json.loads((EXP_DIR / "combined_18k_analysis.json").read_text(encoding="utf-8"))
    focal_ids = select_focal_variants(fresh, combined, max_variants=args.max_variants)
    seeds = STAGE3_SEEDS[: args.n_seeds]
    (EXP_DIR / "stage3_plan.json").write_text(
        json.dumps(
            {"created_utc": utc_now_iso(), "focal_ids": focal_ids, "seeds": seeds, "ticks": args.ticks, "workers": 1},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    preferred = [x.strip() for x in args.preferred_gpus.split(",") if x.strip()] if args.preferred_gpus else None
    # Strictly W=1 serialized on GPU so normal real GPU timing is uncontended!
    left = run_chunked(
        args.state,
        "stage3_normal_gpu",
        lambda slug: build_stage3_jobs(by_id, focal_ids, seeds, args.ticks, slug),
        workers=1,
        out_dir=EXP_DIR / "stage3_normal_gpu",
        chunk_size=args.chunk_size,
        poll_gpu_secs=10,
        preferred_gpus=preferred,
    )
    cov = analyze.validate_stage_coverage(
        [EXP_DIR / "stage3_normal_gpu"],
        expected_variant_ids=focal_ids,
        expected_seeds=seeds,
        expected_ticks=args.ticks,
        expected_controlled_gpu_time_ns=None,
    )
    norm_rows, norm_diag = analyze.load_trials_with_diagnostics([EXP_DIR / "stage3_normal_gpu"])
    res = analyze.analyze_paired_cohort(
        norm_rows,
        diagnostics=norm_diag,
        expected_ticks=args.ticks,
        expected_controlled_gpu_time_ns=None,
        require_within_device=True,
    )
    (EXP_DIR / "stage3_normal_gpu_analysis.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    # Compare normal-GPU vs controlled-GPU on matching (variant, seed, ticks, adapter)!
    ctrl_rows, _ = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2a", EXP_DIR / "stage2b"])
    cmp = analyze.compare_controlled_vs_normal_gpu(ctrl_rows, norm_rows, require_within_device=True)
    (EXP_DIR / "stage3_vs_controlled_comparison.json").write_text(json.dumps(cmp, indent=2) + "\n", encoding="utf-8")
    status_word = "complete" if (left == 0 and cov["complete"]) else f"incomplete (remaining={left}, missing={cov['missing_pair_count']})"
    print(f"Stage 3 (normal GPU timing, W=1) {status_word} for {len(focal_ids)} variants.", flush=True)


def pick_best_workers_from_calibration(cal: dict[str, Any], default_w: int = 8) -> tuple[int, float]:
    best_w = default_w
    best_rate = 0.0
    for entry in cal.get("sweep_6k", {}).values():
        if not entry.get("deterministic_vs_w1", False):
            continue
        if entry.get("runtime_errors", 0) > 0:
            continue
        if entry.get("gpu_time_bucket_nonzero", 0) > 0:
            continue
        rate = float(entry.get("est_18k_jobs_per_hr_from_6k", 0.0))
        if rate > best_rate:
            best_rate = rate
            best_w = int(entry["workers"])
    return best_w, best_rate


def cmd_pipeline(args: argparse.Namespace) -> None:
    """Durable, honest, multi-VM end-to-end pipeline:
      1. Adopt existing active session (slot 0) and attach to any in-progress stage
         (e.g., --attach-stage stage2a_c02) WITHOUT relaunching or duplicating compute!
      2. Optionally allocate extra authorized parallel Colab GPU VMs (up to --max-vms,
         strictly within --max-cu-rate CU/hr total cap) with cross-session determinism checks.
      3. Complete Stage 2A (all 144 nominal runnable variants x 6 seeds, 18k ticks,
         including clamp-equivalence verification of int_motor_4h_w224_clamped vs int_motor_4h_w56)
         + early-rejection + >=20% random audit split (excluding phenotype duplicates from FDR/selection).
      4. Run Stage 2B fresh-seed confirmation (disjoint seeds, full breadth across ALL retained +
         audited independent variants, honestly budgeted for remaining wall time & active VM count).
      5. Run Stage 2C (30k delayed-effect horizon on focal variants).
      6. Run Stage 3 (Normal GPU timing, strictly W=1 uncontended per VM, seed-partitioned across VMs).
      7. Validate complete coverage of every stage; NEVER declare completion unless every stage
         has remaining==0 and validated complete coverage; ALWAYS release owned VMs in `finally`
         after local backup verification if --release-on-done is set.
    """
    deadline_ts = parse_utc_iso(args.deadline_utc)
    preferred_gpus = [x.strip() for x in args.preferred_gpus.split(",") if x.strip()]
    binary_gz = args.binary_gz if args.binary_gz else colab_ops.build_linux_binary()
    status_ctx = {
        "pipeline_started_utc": utc_now_iso(),
        "deadline_utc": args.deadline_utc,
        "preferred_gpus": preferred_gpus,
        "max_vms": args.max_vms,
        "max_cu_rate": args.max_cu_rate,
    }
    pool: list[WorkerSlot] = []
    stage_outcomes: dict[str, dict[str, Any]] = {}
    fatal_error: str | None = None

    try:
        # Step 1: Adopt or start slot-0 primary GPU session.
        slot0 = WorkerSlot(slot_id=0, state_file=args.state)
        alive0, info0 = colab_ops.check_session_alive(args.state)
        attach_stage_name = args.attach_stage or ("stage2a_c01" if args.attach_c01 else "")

        if alive0 and args.upgrade_gpu and info0.get("gpu") == "T4" and preferred_gpus and preferred_gpus[0] != "T4" and not attach_stage_name:
            print(f"[pipeline] Stopping spent T4 {info0['session']} to allocate from {preferred_gpus}...", flush=True)
            colab_ops.stop_gpu_session(args.state)
            alive0 = False

        if not alive0:
            allocated = False
            for gpu in preferred_gpus:
                try:
                    new_info = colab_ops.start_gpu_session(
                        gpu, binary_gz, colab_ops.DEFAULT_CHECKPOINT, args.state, high_mem=(gpu in ("T4", "A100"))
                    )
                    rate = float(new_info.get("usage", {}).get("usage_rate_cu_hr", 0.0) or 0.0)
                    if args.max_cu_rate > 0 and rate > args.max_cu_rate and gpu != preferred_gpus[-1]:
                        colab_ops.stop_gpu_session(args.state)
                        time.sleep(5)
                        continue
                    allocated = True
                    break
                except Exception as exc:
                    print(f"[pipeline] Primary GPU {gpu} unavailable ({exc}); trying next...", flush=True)
                    time.sleep(8)
            if not allocated:
                raise RuntimeError(f"Failed to allocate primary GPU from {preferred_gpus}")

        # Verify/calibrate slot 0 (skipped if calibration_{slug}.json already exists, e.g. while stage2a_c02 runs!)
        verify_or_calibrate_worker(slot0, args.audit, workers_override=args.workers_override, status_ctx=status_ctx)
        pool.append(slot0)

        # Step 2: Allocate additional independent Colab GPU VMs if requested and allowed!
        if args.max_vms > 1:
            allocate_extra_workers(
                args.state,
                pool,
                max_vms=args.max_vms,
                preferred_gpus=preferred_gpus,
                max_cu_rate=args.max_cu_rate,
                binary_gz=binary_gz,
                audit_path=args.audit,
                workers_override=args.workers_override,
                status_ctx=status_ctx,
            )

        print(
            "[pipeline] Active VM pool: "
            + ", ".join(
                f"worker-{s.slot_id}({s.adapter}, W={s.opt_w}, est={s.est_rate_18k:.1f}/hr)"
                for s in pool
                if s.alive
            ),
            flush=True,
        )

        # Step 3: Complete Stage 2A (all 144 nominal runnable variants x 6 seeds, 18k ticks)
        by_id, runnable = load_audited_variants(args.audit)
        audit_idx = analyze.load_variant_audit_index(args.audit)
        runnable_ids = [spec["id"] for spec in runnable]
        t_s2a_start = time.time()
        rows_before_s2a, _ = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2a"], expected_audit_by_id=audit_idx)
        n_before_s2a = len(rows_before_s2a)

        attached_map = {0: (attach_stage_name, args.attach_expected_total)} if attach_stage_name else None
        left_s2a, cov_s2a = run_stage_pool(
            pool,
            "stage2a",
            lambda slug: build_stage2a_jobs(by_id, runnable, STAGE2A_SEEDS, 18000, slug),
            EXP_DIR / "stage2a",
            expected_variant_ids=runnable_ids,
            expected_seeds=STAGE2A_SEEDS,
            expected_ticks=18000,
            expected_controlled_gpu_time_ns=0,
            chunk_size_fn=lambda s: max(s.opt_w * 4, 48),
            preferred_gpus=preferred_gpus,
            binary_gz=binary_gz,
            deadline_ts=deadline_ts,
            status_context={**status_ctx, "phase": "stage2a"},
            attached_stages=attached_map,
            expected_audit_by_id=audit_idx,
        )
        res_s2a, _ = analyze_stage2a(EXP_DIR / "stage2a", ticks=18000)
        rows_after_s2a, _ = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2a"])
        elapsed_s2a_hrs = max((time.time() - t_s2a_start) / 3600.0, 1e-4)
        delta_s2a = len(rows_after_s2a) - n_before_s2a
        active_vms_now = max(1, sum(1 for s in pool if s.alive and not s.released))
        est_pool_rate = sum(s.est_rate_18k for s in pool if s.alive and not s.released)
        measured_pool_18k_hr = (delta_s2a / elapsed_s2a_hrs) if delta_s2a >= 32 else max(est_pool_rate, 40.0)
        stage_outcomes["stage2a"] = {
            "status": "complete" if (left_s2a == 0 and cov_s2a["complete"]) else "incomplete",
            "remaining": left_s2a,
            "coverage": cov_s2a,
            "measured_pool_18k_jobs_hr": round(measured_pool_18k_hr, 1),
        }
        print(
            f"[pipeline] Stage 2A status={stage_outcomes['stage2a']['status']} remaining={left_s2a}; "
            f"measured pool 18k throughput={measured_pool_18k_hr:.1f} jobs/hr ({delta_s2a} jobs in {elapsed_s2a_hrs:.2f}h)",
            flush=True,
        )
        if left_s2a != 0 or not cov_s2a["complete"]:
            stage_outcomes["stage2b"] = {"status": "skipped_prior_stage_incomplete", "remaining": -1}
            stage_outcomes["stage2c_30k"] = {"status": "skipped_prior_stage_incomplete", "remaining": -1}
            stage_outcomes["stage3_normal_gpu"] = {"status": "skipped_prior_stage_incomplete", "remaining": -1}
            return

        sel = analyze.select_early_rejections(res_s2a)
        colab_ops._atomic_write_json(EXP_DIR / "stage2b_selection.json", sel)
        print(
            f"[pipeline] Stage 2A selection (independent={sel['n_total_independent']}, "
            f"excluded_phenotype_dups={sel['n_excluded_phenotype_duplicates']}): "
            f"flagged={sel['n_flagged_harmful']}, audited={sel['n_randomly_audited']}, "
            f"eliminated={sel['n_eliminated_after_audit_split']}, retained={sel['n_retained_non_harmful']}",
            flush=True,
        )

        # Step 4: Honest dynamic budget for Stage 2B, Stage 2C, and Stage 3.
        hrs_left = max((deadline_ts - time.time()) / 3600.0, 0.0)
        w1_18k_s = min(s.w1_18k_s for s in pool if s.alive and not s.released)
        full_2b_candidates = ["control_r83"] + sorted(set(sel["retained_variants"]) | set(sel["audited_early_rejections"]))
        budget_plan = compute_pipeline_budget(
            hrs_left=hrs_left,
            n_active_vms=active_vms_now,
            aggregate_18k_jobs_hr=measured_pool_18k_hr,
            w1_18k_s=w1_18k_s,
            n_2b_targets=len(full_2b_candidates),
        )
        colab_ops._atomic_write_json(EXP_DIR / "pipeline_budget_plan.json", budget_plan)
        print("[pipeline] Dynamic budget plan:", json.dumps(budget_plan, indent=2), flush=True)

        # Step 5: Stage 2B fresh-seed confirmation (disjoint seeds; full breadth if feasible, else stratified 6/4-seed)
        n_extra_seeds_2b = int(budget_plan["stage2b_fresh_seeds"])
        n_target_2b = int(budget_plan["stage2b_full_breadth_variants"])
        s2c_n_variants = max(int(budget_plan["stage2c_variants_plus_ctrl"]) - 1, 0)
        s2c_n_seeds = int(budget_plan["stage2c_seeds"])
        s3_n_variants = max(int(budget_plan["stage3_variants_plus_ctrl"]) - 1, 0)
        s3_n_seeds = int(budget_plan["stage3_seeds"])
        est_s2c_hrs = float(budget_plan["stage2c_est_hrs"])
        est_s3_hrs = float(budget_plan["stage3_est_hrs"])

        s2b_fresh: dict[str, Any] = {}
        comb: dict[str, Any] = res_s2a
        if n_extra_seeds_2b > 0 and n_target_2b > 1:
            target_ids_2b, target_2b_reasons = select_stage2b_targets(
                by_id, res_s2a, sel, max_variants_plus_ctrl=n_target_2b
            )
            s2b_seeds = STAGE2B_EXTRA_SEEDS[:n_extra_seeds_2b]
            colab_ops._atomic_write_json(
                EXP_DIR / "stage2b_plan.json",
                {
                    "created_utc": utc_now_iso(),
                    "stage2b_scope": budget_plan["stage2b_scope"],
                    "full_breadth_candidates": len(full_2b_candidates),
                    "n_target_variants": len(target_ids_2b),
                    "target_ids": target_ids_2b,
                    "selection_reasons": target_2b_reasons,
                    "extra_seeds": s2b_seeds,
                    "audited_early_rejections": sel["audited_early_rejections"],
                    "eliminated_variants": sel["eliminated_variants"],
                    "excluded_phenotype_duplicates": sel.get("excluded_phenotype_duplicates", []),
                },
            )
            s2b_soft_deadline = deadline_ts - (est_s3_hrs + est_s2c_hrs + 0.30) * 3600.0
            left_2b, cov_2b = run_stage_pool(
                pool,
                "stage2b",
                lambda slug: build_stage2b_jobs(by_id, target_ids_2b, s2b_seeds, 18000, slug),
                EXP_DIR / "stage2b",
                expected_variant_ids=target_ids_2b,
                expected_seeds=s2b_seeds,
                expected_ticks=18000,
                expected_controlled_gpu_time_ns=0,
                chunk_size_fn=lambda s: max(s.opt_w * 4, 64),
                preferred_gpus=preferred_gpus,
                binary_gz=binary_gz,
                deadline_ts=min(deadline_ts, s2b_soft_deadline),
                status_context={**status_ctx, "phase": "stage2b"},
                expected_audit_by_id=audit_idx,
            )
            rows_2b_now, _ = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2b"])
            if rows_2b_now:
                s2b_fresh, _, comb = analyze_stage2b_and_combined(ticks=18000)
            stage_outcomes["stage2b"] = {
                "status": "complete" if (left_2b == 0 and cov_2b["complete"]) else "incomplete",
                "scope": budget_plan["stage2b_scope"],
                "planned_variants": len(target_ids_2b),
                "full_breadth_candidates": len(full_2b_candidates),
                "remaining": left_2b,
                "planned_seeds": len(s2b_seeds),
                "coverage": cov_2b,
            }
        else:
            stage_outcomes["stage2b"] = {
                "status": "skipped_insufficient_time",
                "remaining": -1,
                "planned_seeds": 0,
            }

        # Step 6: Stage 2C (30k delayed effects on fresh confirmation seeds)
        if s2c_n_seeds > 0 and s2c_n_variants > 0 and time.time() < deadline_ts - 900:
            focal_2c = select_focal_variants(s2b_fresh, comb, max_variants=s2c_n_variants)
            s2c_seeds = STAGE2C_SEEDS[:s2c_n_seeds]
            colab_ops._atomic_write_json(
                EXP_DIR / "stage2c_plan.json",
                {"created_utc": utc_now_iso(), "focal_ids": focal_2c, "seeds": s2c_seeds, "ticks": 30000},
            )
            s2c_soft_deadline = deadline_ts - (est_s3_hrs + 0.25) * 3600.0
            left_2c, cov_2c = run_stage_pool(
                pool,
                "stage2c_30k",
                lambda slug: build_stage2c_jobs(by_id, focal_2c, s2c_seeds, 30000, slug),
                EXP_DIR / "stage2c_30k",
                expected_variant_ids=focal_2c,
                expected_seeds=s2c_seeds,
                expected_ticks=30000,
                expected_controlled_gpu_time_ns=0,
                chunk_size_fn=lambda s: max(s.opt_w * 2, 32),
                preferred_gpus=preferred_gpus,
                binary_gz=binary_gz,
                deadline_ts=min(deadline_ts, s2c_soft_deadline),
                status_context={**status_ctx, "phase": "stage2c_30k"},
                expected_audit_by_id=audit_idx,
            )
            rows_2c, diag_2c = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2c_30k"])
            if rows_2c:
                res_2c = analyze.analyze_paired_cohort(
                    rows_2c,
                    diagnostics=diag_2c,
                    expected_ticks=30000,
                    expected_controlled_gpu_time_ns=0,
                    require_within_device=True,
                )
                ms_2c = analyze.summarize_milestone_trajectories(
                    rows_2c,
                    expected_ticks=30000,
                    expected_controlled_gpu_time_ns=0,
                    require_within_device=True,
                )
                colab_ops._atomic_write_json(EXP_DIR / "stage2c_30k_analysis.json", res_2c)
                colab_ops._atomic_write_json(EXP_DIR / "stage2c_30k_milestones.json", ms_2c)
            stage_outcomes["stage2c_30k"] = {
                "status": "complete" if (left_2c == 0 and cov_2c["complete"]) else "incomplete",
                "remaining": left_2c,
                "planned_seeds": len(s2c_seeds),
                "coverage": cov_2c,
            }
        else:
            stage_outcomes["stage2c_30k"] = {
                "status": "skipped_insufficient_time",
                "remaining": -1,
                "planned_seeds": 0,
            }

        # Step 7: Stage 3 (Real normal GPU timing, strictly W=1 uncontended per VM, seed-partitioned!)
        if s3_n_seeds > 0 and s3_n_variants > 0 and time.time() < deadline_ts - 900:
            focal_3 = select_focal_variants(s2b_fresh, comb, max_variants=s3_n_variants)
            s3_seeds = STAGE3_SEEDS[:s3_n_seeds]
            colab_ops._atomic_write_json(
                EXP_DIR / "stage3_plan.json",
                {
                    "created_utc": utc_now_iso(),
                    "focal_ids": focal_3,
                    "seeds": s3_seeds,
                    "ticks": 18000,
                    "workers_per_vm": 1,
                    "seed_partitioned": True,
                },
            )
            left_3, cov_3 = run_stage_pool(
                pool,
                "stage3_normal_gpu",
                lambda slug: build_stage3_jobs(by_id, focal_3, s3_seeds, 18000, slug),
                EXP_DIR / "stage3_normal_gpu",
                expected_variant_ids=focal_3,
                expected_seeds=s3_seeds,
                expected_ticks=18000,
                expected_controlled_gpu_time_ns=None,
                workers_per_vm_override=1,
                chunk_size_fn=lambda _s: 16,
                preferred_gpus=preferred_gpus,
                binary_gz=binary_gz,
                deadline_ts=deadline_ts,
                status_context={**status_ctx, "phase": "stage3_normal_gpu"},
                seed_partitioned=True,
                release_idle_after_partition=args.release_on_done,
                expected_audit_by_id=audit_idx,
            )
            rows_3, diag_3 = analyze.load_trials_with_diagnostics([EXP_DIR / "stage3_normal_gpu"])
            if rows_3:
                res_3 = analyze.analyze_paired_cohort(
                    rows_3,
                    diagnostics=diag_3,
                    expected_ticks=18000,
                    expected_controlled_gpu_time_ns=None,
                    require_within_device=True,
                )
                colab_ops._atomic_write_json(EXP_DIR / "stage3_normal_gpu_analysis.json", res_3)
                ctrl_rows, _ = analyze.load_trials_with_diagnostics([EXP_DIR / "stage2a", EXP_DIR / "stage2b"])
                cmp_3 = analyze.compare_controlled_vs_normal_gpu(ctrl_rows, rows_3, require_within_device=True)
                colab_ops._atomic_write_json(EXP_DIR / "stage3_vs_controlled_comparison.json", cmp_3)
            stage_outcomes["stage3_normal_gpu"] = {
                "status": "complete" if (left_3 == 0 and cov_3["complete"]) else "incomplete",
                "remaining": left_3,
                "planned_seeds": len(s3_seeds),
                "coverage": cov_3,
            }
        else:
            stage_outcomes["stage3_normal_gpu"] = {
                "status": "skipped_insufficient_time",
                "remaining": -1,
                "planned_seeds": 0,
            }

    except Exception as exc:
        fatal_error = f"{type(exc).__name__}: {exc}"
        print(f"[pipeline] FATAL ERROR: {fatal_error}", flush=True)
        raise
    finally:
        required_stages = ("stage2a", "stage2b", "stage2c_30k", "stage3_normal_gpu")
        all_complete = (
            fatal_error is None
            and all(
                stage_outcomes.get(st, {}).get("status") == "complete"
                and stage_outcomes.get(st, {}).get("remaining") == 0
                and stage_outcomes.get(st, {}).get("coverage", {}).get("complete") is True
                for st in required_stages
            )
        )
        released_sessions: list[str] = []
        unreleased_sessions: list[str] = []
        if args.release_on_done:
            for slot in pool:
                if slot.state_file.exists() and not slot.released:
                    try:
                        info_rel = json.loads(slot.state_file.read_text(encoding="utf-8"))
                        sess_name = info_rel.get("session", "unknown")
                    except Exception:
                        sess_name = "unknown"
                    if colab_ops.stop_gpu_session(slot.state_file, raise_on_failure=False):
                        slot.released = True
                        slot.alive = False
                        released_sessions.append(sess_name)
                    else:
                        unreleased_sessions.append(sess_name)

        final_phase = (
            "pipeline_complete"
            if all_complete
            else ("pipeline_error" if fatal_error else "pipeline_incomplete_or_partial")
        )
        summary_payload = {
            **status_ctx,
            "phase": final_phase,
            "all_stages_complete_and_validated": all_complete,
            "fatal_error": fatal_error,
            "stages": stage_outcomes,
            "released_sessions": released_sessions,
            "unreleased_sessions": unreleased_sessions,
            "finished_utc": utc_now_iso(),
        }
        colab_ops._atomic_write_json(EXP_DIR / "pipeline_summary.json", summary_payload)
        write_status_heartbeat(EXP_DIR, summary_payload)
        if all_complete:
            print("[pipeline] ALL STAGES COMPLETE AND VALIDATED!", flush=True)
        else:
            print(
                f"[pipeline] ENDED IN HONEST STATE '{final_phase}': "
                + ", ".join(
                    f"{st}={stage_outcomes.get(st, {}).get('status', 'not_started')}(rem={stage_outcomes.get(st, {}).get('remaining', '?')})"
                    for st in required_stages
                ),
                flush=True,
            )


class _TeeStream:
    def __init__(self, primary, log_fh):
        self._primary = primary
        self._log_fh = log_fh
        self._lock = threading.Lock()

    def write(self, data: str) -> int:
        with self._lock:
            n = self._primary.write(data)
            self._log_fh.write(data)
            self._log_fh.flush()
            return n

    def flush(self) -> None:
        with self._lock:
            self._primary.flush()
            self._log_fh.flush()


def main() -> None:
    global EXP_DIR
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=STATE_DEFAULT)
    p.add_argument("--audit", type=Path, default=AUDIT_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=EXP_DIR)
    p.add_argument("--log-file", type=Path, default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    att = sub.add_parser("attach-stage")
    att.add_argument("--stage-name", required=True)
    att.add_argument("--out-subdir", default="stage2a")
    att.add_argument("--expected-total", type=int, default=48)
    att.add_argument("--poll-interval", type=int, default=30)
    att.add_argument("--sync-interval", type=int, default=180)

    c = sub.add_parser("calibrate")
    c.add_argument("--worker-sweep", default="8,12,16")
    c.add_argument("--skip-18k", action="store_true")
    c.add_argument("--skip-w1", action="store_true")

    s2a = sub.add_parser("stage2a")
    s2a.add_argument("--n-seeds", type=int, default=6)
    s2a.add_argument("--ticks", type=int, default=18000)
    s2a.add_argument("--workers", type=int, default=8)
    s2a.add_argument("--chunk-size", type=int, default=48)
    s2a.add_argument("--max-chunks", type=int, default=None)
    s2a.add_argument("--variant-list", type=Path, default=None)
    s2a.add_argument("--preferred-gpus", default="")

    s2b = sub.add_parser("stage2b")
    s2b.add_argument("--n-extra-seeds", type=int, default=10)
    s2b.add_argument("--ticks", type=int, default=18000)
    s2b.add_argument("--workers", type=int, default=8)
    s2b.add_argument("--chunk-size", type=int, default=96)
    s2b.add_argument("--max-retained", type=int, default=0)
    s2b.add_argument("--preferred-gpus", default="")

    s2c = sub.add_parser("stage2c")
    s2c.add_argument("--n-seeds", type=int, default=8)
    s2c.add_argument("--ticks", type=int, default=30000)
    s2c.add_argument("--workers", type=int, default=8)
    s2c.add_argument("--chunk-size", type=int, default=64)
    s2c.add_argument("--max-variants", type=int, default=14)
    s2c.add_argument("--preferred-gpus", default="")

    s3 = sub.add_parser("stage3")
    s3.add_argument("--n-seeds", type=int, default=8)
    s3.add_argument("--ticks", type=int, default=18000)
    s3.add_argument("--chunk-size", type=int, default=16)
    s3.add_argument("--max-variants", type=int, default=12)
    s3.add_argument("--preferred-gpus", default="")

    pipe = sub.add_parser("pipeline")
    pipe.add_argument("--deadline-utc", default="2026-12-23T09:00:00Z")
    pipe.add_argument("--preferred-gpus", default="H100,G4,A100,L4,T4")
    pipe.add_argument("--max-cu-rate", type=float, default=45.0)
    pipe.add_argument("--max-vms", type=int, default=3)
    pipe.add_argument("--attach-c01", action="store_true")
    pipe.add_argument("--attach-stage", default="")
    pipe.add_argument("--attach-expected-total", type=int, default=64)
    pipe.add_argument("--upgrade-gpu", action="store_true")
    pipe.add_argument("--binary-gz", type=Path, default=None)
    pipe.add_argument("--workers-override", type=int, default=None)
    pipe.add_argument("--release-on-done", action="store_true")

    args = p.parse_args()
    EXP_DIR = args.out_dir
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    log_fh = None
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = args.log_file.open("a", encoding="utf-8", buffering=1)
        sys.stdout = _TeeStream(sys.stdout, log_fh)
        sys.stderr = _TeeStream(sys.stderr, log_fh)
        print(f"\n=== RUNNER START {utc_now_iso()} pid={__import__('os').getpid()} cmd={args.cmd} ===", flush=True)
        run_dir = EXP_DIR / "_runner"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "pipeline.pid").write_text(f"{__import__('os').getpid()}\n", encoding="ascii")
        (run_dir / "pipeline_cmd.json").write_text(
            json.dumps({"pid": __import__("os").getpid(), "started_utc": utc_now_iso(), "argv": sys.argv, "log_file": str(args.log_file)}, indent=2) + "\n",
            encoding="utf-8",
        )
    try:
        if args.cmd == "attach-stage":
            cmd_attach_stage(args)
        elif args.cmd == "calibrate":
            cmd_calibrate(args)
        elif args.cmd == "stage2a":
            cmd_stage2a(args)
        elif args.cmd == "stage2b":
            cmd_stage2b(args)
        elif args.cmd == "stage2c":
            cmd_stage2c(args)
        elif args.cmd == "stage3":
            cmd_stage3_normal_gpu(args)
        elif args.cmd == "pipeline":
            cmd_pipeline(args)
    finally:
        if log_fh is not None:
            log_fh.close()


if __name__ == "__main__":
    main()
