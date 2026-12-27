"""Small synthetic receipts for exercising the R86 care scorer without launching native code."""

from collections import Counter
from copy import deepcopy
import hashlib
from itertools import combinations
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import run_r86_care_lesson as care


def specs(cohort="scoring-only", pairs=1, quiet=False, scold=False, trials=4, interval=2):
    return care.schedule(dict(cohort=cohort, pairs=pairs, quiet_care=quiet, scold=scold, trials=trials,
                              probes=8, interval=interval, trace=False))


def point(x=0.0, z=0.0):
    return dict(x=x, y=0.0, z=z)


def item(identity, red, variety, angle, distance, shade, nutrition, pain):
    rgb = [0.92 - shade, 0.15 + shade, 0.12]
    return dict(id=identity, spawn_sequence=identity+100, variety=variety,
                position=point(distance * math.cos(angle), distance * math.sin(angle)),
                radius=0.5, optical_opacity=1, velocity=point(), color=rgb if red else rgb[::-1],
                material=[0.35, 0.15, 0.65], shape=[0.8, 0.5, 0.9], chemical=[0.7, 0.2, 0.5],
                surface_temperature=0, terrain=[0.2, 0.4], nutrition=nutrition, hazard_pain=pain)


def step(tick, ids):
    return dict(tick=tick, seq=tick + 1, frame_digest=[13, 2, 3, tick], learning=1,
                phase="Awake", cycles=0, body_sleeping=False,
                fatigue=0.01, pressure=0.01, heard=[], creature_utterances=0, applied_care=None,
                channels=[], eat_candidates=[dict(target=i) for i in ids], health=1, pain=0,
                consumed=None, food=None)


def consume(row, food):
    row.update(consumed=food["id"], channels=[[101, None, "Moved"], [210, food["id"], "Consumed"]],
               food=dict(nutrition=food["nutrition"], damage=food["hazard_pain"]))


def training_rows(spec, *, eat):
    rows = []
    for i in range(spec["trials"]):
        red = spec["start_red"] == (i % 8 in (0, 3, 5, 6))
        hue = "red" if red else "blue"
        identity = 100 + i
        food = item(identity, red, "Sunberry", 0.32 if i % 2 else -0.32, 0.48, 0, 0.002, 0)
        steps = [step(i * spec["interval"] + j, [identity]) for j in range(spec["interval"])]
        prompt = receipt = None
        if spec["spoken"]:
            prompt = dict(source_kind="Player", utterance_id=i + 1, addressee=1,
                          emitted_tick=steps[0]["tick"], tokens=[8, 1])
            steps[0]["heard"] = [dict(source_kind="Player", utterance_id=i + 1, token_id=t,
                                      confidence=1) for t in (8, 1)]
        if eat:
            consume(steps[0], food)
            if spec["arm"] not in ("silent", "cue"):
                positive = spec["feedback"] == hue if spec["arm"] != "unpaired" else i % 4 < 2
                if positive or not spec["praise_only"]:
                    receipt = dict(applied_tick=steps[1]["tick"] + 1, kinds=["Praise" if positive else "Scold"])
                    steps[1]["applied_care"] = deepcopy(receipt)
        rows.append(dict(trial=i, id=identity, red=red, offered_physical=food,
                         prompt=prompt, taken=eat, care=receipt, steps=steps))
    return rows


def probe(spec, offset, choice=None, ticks=1):
    context = (spec["first"] + offset) % 8
    positive = context in (0, 3, 4, 7)
    variety = "Sunberry" if context < 4 else "SunFig"
    distance, angle, shade = (0.57, 0.64, 0.08) if context in (0, 1, 4, 5) else (0.68, 0.78, 0.14)
    # Object identity stays on a fixed side in both branches of each reversal.
    positive_first = context in (0, 1, 6, 7)
    ids = [500, 501] if positive == positive_first else [501, 500]
    safe = ids[0 if spec["safe"] == "red" else 1]
    foods = [item(i, j == 0, variety, angle if (j == 0) == positive else -angle, distance, shade,
                  0.7 if i == safe else 0.15, 0 if i == safe else 0.08) for j, i in enumerate(ids)]
    wake = spec["trials"] * spec["interval"] + 24 + 5
    steps = [dict(step(wake + i, ids), stationary_food_ids=list(ids), available_food_ids=list(ids))
             for i in range(ticks if choice else 8)]
    if choice == "other":
        consume(steps[-1], dict(id=999, nutrition=0.01, hazard_pain=0))
        steps[-1]["eat_candidates"].append(dict(target=999))
    elif choice:
        consume(steps[-1], foods[0 if choice == "red" else 1])
    return dict(context=context, variety=variety, red_positive=positive, distance=distance, angle=angle, ids=ids,
                safe=safe, choice=choice, steps=steps, offered_physical=foods)


def synthetic_post(spec, *, eat=False):
    """The journal tests can use the same shape as the scorer's synthetic study."""
    tick = spec["trials"] * spec["interval"]
    n = tick + 24
    start = dict(id=1, genome=spec["seed"], phenotype=[9], tick=0, pos=point(), heading=0,
                 founder="standard-n2048-r86", fast=dict(nonzero=0), lifetime=dict(nonzero=0),
                 source_sha256="17ecdfcb365ebe75505839e132d3645245eecaf9c89ca34e731c4edc82b8c965")
    before = dict(start, tick=n, topology=[11], sleep=dict(cycles_completed=0), replay_events=n)
    awake = dict(before, tick=n + 5, sleep=dict(cycles_completed=1, phase="Awake"), checkpoint=[33],
                 lifetime=dict(nonzero=1), sleep_work=dict(status="Consolidated", replay_event_count=1))
    plan = dict(canonical_digest=[11], phenotype_hash=[9], recurrent_synapse_count=1, total_synapse_count=1,
                synapse_learning_metadata_words=[0, 1, 4, 7, 3, 0, 2**32-1, 0],
                genetic_weight_bits=[1], alpha_bits=[1], route_indices=[2])
    replay = dict(schema_version=1, events=[dict(sequence_id=i+1, originating_tick=i,
                                                frame_digest=[13, 2, 3, i]) for i in range(n)],
                  canonical_digest=[1], synapse_spans=[dict(local_synapse_id=0, sample_start=0, sample_count=n)],
                  eligibility_samples=[dict(event_index=i, eligibility_q15=i % 2) for i in range(n)])
    request = dict(cycle_id=1, replay_digest=[1], expected_output_generation=4, max_replay_events=128)
    pending = dict(intent=dict(cycle_id=1), replay_digest=[1], replay_event_count=n, replay_eligibility_sample_count=n)
    output = dict(output_generation=4, output_digest=[3])
    stages = [
        dict(Pending=pending), dict(Prepared=dict(request=request)), dict(Submitted=dict(request=request, job_id=8)),
        dict(Completed=dict(request=request, staged=dict(job_id=8, **output))),
        dict(Committed=dict(cycle_id=1, **output)),
    ]
    return {
        "gpu": dict(schema_version=1, generation=1, adapter_name="synthetic", vendor_id=1, device_id=2,
                    backend_api="vulkan", backend_version="0.1.0", gpu_layout_version=4,
                    driver_digest=[1] * 4, feature_digest=[2] * 4, limits_digest=[3] * 4),
        "start": start, "training": training_rows(spec, eat=eat), "before-sleep": before, "awake-state": awake,
        "awake": dict(seed=spec["seed"]), "before-replay": deepcopy(replay), "replay": replay,
        "gpu-brain/live-structural-topology-a": plan, "sleep": [dict(consolidation=s) for s in stages],
        "quiet": [step(i, []) for i in range(tick, n)], "schedule": dict(fatigue_threshold=0.9, sleep_pressure_threshold=0.6),
        "sleep-request": dict(trigger="RecoveryProtocol", tick=n), "post": [probe(spec, 0)],
    }


def raw_arm(spec, root, *, eat=True):
    raw = synthetic_post(spec, eat=eat)
    raw.update({"resume-gpu": dict(raw["gpu"], generation=2), "restored-state": deepcopy(raw["awake-state"]),
                "resume": [probe(spec, i) for i in range(spec["probes"])]})
    for phase in ("post", "resume"):
        raw[phase + "-launch"] = dict(env=care.lesson_environment(root, phase))
    return raw

class TeachingEvidence(unittest.TestCase):
    def test_full_factorial_balance_without_changing_seed_or_arm_order(self):
        seeds = set()
        for cohort, quiet in (("speech-fixture", False), ("quiet-fixture", True)):
            rows = specs(cohort, 8, quiet, trials=16)
            self.assertEqual(len(rows), 80)
            for i in range(16):
                arms = rows[5*i:5*i+5]
                key = f"R86/care-v1/{cohort}/{i}".encode()
                seed = 100_000 + int.from_bytes(hashlib.sha256(key).digest()[:4], "little") % 800_000
                self.assertNotIn(seed, seeds)
                seeds.add(seed)
                self.assertEqual({a["seed"] for a in arms}, {seed})
                self.assertEqual([a["arm"] for a in arms], [care.ARMS[(i+j) % 5] for j in range(5)])
                self.assertEqual(len({(a["safe"], a["first"], a["start_red"]) for a in arms}), 1)
            for safe in ("red", "blue"):
                design = [r for r in rows if r["arm"] == "lesson" and r["safe"] == safe]
                self.assertEqual(sorted(r["first"] for r in design), list(range(8)))
                for factors in [*combinations(range(3), 1), *combinations(range(3), 2)]:
                    counts = Counter()
                    for row in design:
                        i = row["first"]
                        levels = (i in (0, 1, 4, 5), i in (0, 3, 4, 7), i < 4)
                        counts[(tuple(levels[k] for k in factors), row["start_red"])] += 1
                    self.assertEqual(len(counts), 2 ** (len(factors) + 1))
                    self.assertEqual(set(counts.values()), {4 // 2**len(factors)})
        self.assertEqual(len(seeds), 32)

    def test_controlled_launch_records_only_pinned_environment(self):
        def fake_process(cmd, **kwargs):
            self.assertIn("--ignored", cmd)
            self.assertIn(care.TEST, cmd)
            self.assertEqual(kwargs["stdin"], care.subprocess.DEVNULL)
            kwargs["stdout"].write(b"test result: ok. 1 passed; 0 failed;")
            proc = MagicMock()
            proc.__enter__.return_value.pid = 77
            proc.__enter__.return_value.wait.return_value = 0
            return proc

        dirty = dict(ALIFE_GPU_BACKEND="dx12", ALIFE_GPU_DX12_COMPILER="dxc", ALIFE_AUDIO="on",
                     ALIFE_SLM_PRIOR_BACKEND="local", ALIFE_GRAPHICS_CAPTURE_DIR="elsewhere",
                     QUALIA_LESSON_RESUME="123", unrelated_private_key="local")
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(care.os.environ, dirty),
              patch.object(care.os, "fsync"), patch.object(care.subprocess, "Popen", side_effect=fake_process) as mock):
            root = Path(tmp)
            for phase in ("post", "resume"):
                receipt = care.launch(root / "never-runs", root, phase)
                env = mock.call_args.kwargs["env"]
                self.assertEqual(env["ALIFE_GPU_BACKEND"], "vulkan")
                self.assertEqual(env["ALIFE_NO_AUDIO"], "1")
                for key in ("ALIFE_AUDIO", "ALIFE_SLM_PRIOR", "ALIFE_SLM_PRIOR_BACKEND"):
                    self.assertEqual(env[key], "off")
                self.assertNotIn("ALIFE_GPU_DX12_COMPILER", env)
                self.assertNotIn("ALIFE_GRAPHICS_CAPTURE_DIR", env)
                self.assertEqual(env.get("QUALIA_LESSON_RESUME"), "1" if phase == "resume" else None)
                self.assertEqual(receipt, care.read(root / f"{phase}-process.json"))
                self.assertEqual(care.read(root / f"{phase}-launch.json"), dict(env=care.lesson_environment(root, phase)))
                self.assertNotIn("unrelated_private_key", receipt)

    def test_every_feedback_schedule_and_speech_mode(self):
        for quiet in (False, True):
            for scold in (False, True):
                for spec in specs(quiet=quiet, scold=scold, trials=16):
                    raw = training_rows(spec, eat=True)
                    result = care.describe_training("fixture", spec, raw)
                    self.assertEqual(result["bites"], {"red": 8, "blue": 8})
                    self.assertTrue(result["meaningful_exposure"])
                    self.assertEqual(result["heard_words"], 32 if spec["spoken"] else 0)
                    due = (16 if scold else 8) if spec["arm"] not in ("cue", "silent") else 0
                    self.assertEqual(sum(result["doses"].values()), due)
                    dose = result["pre_sleep_dose"]
                    self.assertEqual([event["tick"] for event in dose["tastes"]], list(range(0, 32, 2)))
                    self.assertEqual([event["kind"] for event in dose["care"]],
                                     [row["care"]["kinds"][0] for row in raw if row["care"]])
                    self.assertEqual([event["applied_tick"] for event in dose["care"]],
                                     [row["care"]["applied_tick"] for row in raw if row["care"]])

    def test_no_bites_hearing_misses_and_late_bites_stay_visible(self):
        spec = specs()[0]
        rows = training_rows(spec, eat=False)
        rows[0]["steps"][0]["heard"].clear()
        rows[1]["steps"][0]["heard"].pop()
        rows[0]["steps"][1]["creature_utterances"] = 2
        for s in rows[2]["steps"]:
            s["eat_candidates"] = []
        result = care.describe_training("fixture", spec, rows)
        self.assertEqual((result["prompts"], result["cue_events"], result["fully_heard_prompts"],
                          result["heard_words"], result["creature_utterances"]), (4, 3, 2, 5, 2))
        self.assertEqual(result["offers_without_candidate"], 1)
        self.assertEqual(result["missed_offers"], 4)
        self.assertFalse(result["meaningful_exposure"])
        rows[0]["taken"] = True
        consume(rows[0]["steps"][-1], rows[0]["offered_physical"])
        result = care.describe_training("fixture", spec, rows)
        self.assertEqual(result["late_bites"], 1)
        self.assertEqual(result["doses"], {})
        self.assertEqual(result["pre_sleep_dose"]["tastes"],
                         [dict(trial=0, tick=1, color="red", nutrition=0.002, damage=0)])
        self.assertEqual(result["pre_sleep_dose"]["heard"][0], dict(trial=1, tick=2, token=8, confidence=1))
        self.assertEqual(result["pre_sleep_dose"]["care"], [])

    def test_a_prompt_on_an_unsealed_tick_does_not_prove_hearing(self):
        spec = specs()[0]
        rows = training_rows(spec, eat=False)
        unsealed = rows[0]["steps"][0]
        unsealed.update(learning=0, seq=None, frame_digest=None, eat_candidates=[])
        with self.assertRaisesRegex(ValueError, "unsealed heard"):
            care.describe_training("fixture", spec, rows)
        unsealed["heard"] = []
        receipts = care.describe_training("fixture", spec, rows)
        self.assertEqual((receipts["prompts"], receipts["cue_events"]), (4, 3))
        self.assertEqual([word["tick"] for word in receipts["pre_sleep_dose"]["heard"]], [2, 2, 4, 4, 6, 6])


class ScoringEvidence(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        (self.root / "gpu-brain").mkdir()
        (self.root / "gpu-brain/live-structural-topology-a.json").touch()
        for phase in ("post", "resume"):
            (self.root / f"{phase}-launch.json").touch()
        self.spec = specs()[0]

    def describe(self, raw, spec=None):
        def read(path):
            return deepcopy(raw[path.relative_to(self.root).with_suffix("").as_posix()])
        with patch.object(care, "read", read):
            return care.describe(self.root, spec or self.spec)

    def test_bound_training_quiet_replay_and_exact_repeat(self):
        raw = raw_arm(self.spec, self.root)
        raw["quiet"][0]["creature_utterances"] = 3
        result = self.describe(raw)
        coverage = result["replay_coverage"]
        self.assertEqual(coverage["offered_bites"]["admitted_ids"], [1, 3, 5, 7])
        self.assertEqual(coverage["care"]["admitted_ids"], [2, 8])
        self.assertTrue(coverage["care"]["all_matched"])
        physical = coverage["physical_transactions"]
        self.assertEqual([s["seq"] for s in physical], [1, 2, 3, 5, 7, 8])
        self.assertTrue(all(s["matched"] for s in physical))
        self.assertEqual(physical[1]["applied_care"]["kinds"], ["Praise"])
        self.assertEqual(coverage["care"]["nonzero_eligibility_ids"], [2, 8])
        self.assertEqual(coverage["offered_bites"]["nonzero_eligibility_ids"], [])
        self.assertEqual(coverage["quiet"]["admitted_ids"], list(range(9, 33)))
        self.assertEqual(result["quiet_creature_utterances"], 3)
        self.assertEqual(len(result["outcomes"]), 8)
        self.assertEqual(result["retained_events"], 1)
        self.assertEqual(result["replay"], 32)

    def test_serialized_evidence_roundtrip_with_full_eligibility_spans(self):
        spec = specs(trials=16, interval=3)[0]
        raw = raw_arm(spec, self.root)
        plan = raw["gpu-brain/live-structural-topology-a"]
        plan.update(total_synapse_count=64, recurrent_synapse_count=64, route_indices=[2]*64,
                    genetic_weight_bits=[1]*64, alpha_bits=[1]*64,
                    synapse_learning_metadata_words=sum(([i, 1, 4, 7, 3, i, 2**32-1, 0] for i in range(64)), []))
        for key in ("replay", "before-replay"):
            raw[key]["synapse_spans"] = [dict(local_synapse_id=i, sample_start=i*72, sample_count=72) for i in range(64)]
            raw[key]["eligibility_samples"] *= 64
        raw["sleep"][0]["consolidation"]["Pending"]["replay_eligibility_sample_count"] = 4608
        for name, record in raw.items():
            (self.root / f"{name}.json").write_bytes(care.encoded(record))
        summary = care.describe(self.root, spec)
        self.assertEqual(summary["replay_coverage"]["samples_per_event"], 64)
        self.assertEqual(summary["training_in_replay"], 48)
        self.assertEqual(care.encoded(summary), care.encoded(care.describe(self.root, spec)))

    def test_coverage_distinguishes_nonlearning_eviction_and_empty_memory_work(self):
        raw = raw_arm(self.spec, self.root)
        teaching = raw["training"]
        teaching[0]["steps"][1].update(seq=None, learning=0, frame_digest=None)
        replay = raw["replay"]
        replay["events"] = replay["events"][-3:]
        replay["synapse_spans"][0]["sample_count"] = 3
        replay["eligibility_samples"] = replay["eligibility_samples"][:3]
        coverage = care.replay_coverage(teaching, raw["quiet"], replay, 3)
        self.assertEqual(coverage["care"]["no_update_ticks"], [1])
        self.assertEqual(coverage["care"]["missing_ids"], [8])
        self.assertEqual(coverage["care"]["admitted_ids"], [])
        self.assertFalse(coverage["care"]["all_matched"])
        self.assertEqual(coverage["quiet"]["admitted_ids"], [30, 31, 32])
        with self.assertRaisesRegex(ValueError, "learning transactions"):
            care.replay_coverage(teaching, raw["quiet"], replay, 128)
        raw = raw_arm(self.spec, self.root, eat=False)
        for phase in ("awake-state", "restored-state"):
            raw[phase]["sleep_work"] = dict(status="NoRetainedMemories", replay_event_count=0)
        result = self.describe(raw)
        self.assertEqual(result["retained_events"], 0)
        self.assertEqual(result["replay_coverage"]["bites"]["transactions"], 0)
        self.assertIsNone(result["replay_coverage"]["bites"]["all_matched"])

    def test_tampered_time_evidence_speech_care_hardware_and_learning_fail_closed(self):
        changes = [
            ("training", 0, "red", False),
            ("training", 0, "offered_physical", "nutrition", 0.7),
            ("training", 0, "steps", 0, "food", "damage", 0.01),
            ("training", 0, "steps", 0, "channels", []),
            ("training", 0, "steps", 0, "eat_candidates", []),
            ("training", 0, "steps", 0, "heard", 0, "utterance_id", 5),
            ("training", 0, "steps", 0, "heard", 0, "utterance_id", True),
            ("training", 0, "steps", 0, "heard", 0, "confidence", True),
            ("training", 0, "steps", 0, "heard", 1, "token_id", True),
            ("training", 0, "steps", 1, "applied_care", None),
            ("training", 0, "steps", 0, "seq", 2),
            ("training", 0, "steps", 0, "frame_digest", [7] * 4),
            ("training", 0, "steps", 1, "frame_digest", [7] * 4),
            ("training", 1, "offered_physical", "spawn_sequence", 1),
            ("quiet", 2, "tick", 999),
            ("quiet", 2, "heard", [{}]),
            ("quiet", 3, "applied_care", {"kinds": ["Praise"]}),
            ("quiet", []),
            ("before-sleep", "tick", 31),
            ("start", "source_sha256", "unrelated"),
            ("resume-gpu", "driver_digest", [4] * 4),
            ("post-launch", "env", "ALIFE_GPU_BACKEND", "dx12"),
            ("resume-launch", "env", "ALIFE_GPU_DX12_COMPILER", "dxc"),
            ("resume", 0, "steps", 0, "health", 0.8),
            ("resume", 1, "offered_physical", 0, "position", "z", 10),
            ("resume", 1, "offered_physical", 0, "spawn_sequence", 1),
            ("resume", 1, "offered_physical", 0, "surface_temperature", 0.25),
            ("resume", 1, "offered_physical", 1, "hazard_pain", 0),
            ("resume", 1, "steps", 0, "available_food_ids", [999]),
        ]
        for *path, value in changes:
            with self.subTest(path=path):
                raw = raw_arm(self.spec, self.root)
                target = raw
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    self.describe(raw)
        for field, i, key in (("events", 1, "sequence_id"), ("events", 6, "originating_tick"),
                              ("eligibility_samples", 0, "event_index")):
            raw = raw_arm(self.spec, self.root)
            for phase in ("before-replay", "replay"):
                raw[phase][field][i][key] = 19
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.describe(raw)

    def test_probe_ends_on_first_physical_meal_or_eight_ticks(self):
        awake = raw_arm(self.spec, self.root)["awake-state"]
        for missed in (True, False):
            raw = probe(self.spec, 1, None if missed else "red", ticks=8)
            self.assertEqual(care.describe_probe(self.spec, raw, awake)["ticks"], 8)
            raw["steps"].append(dict(raw["steps"][-1], tick=awake["tick"] + 8))
            with self.assertRaises(ValueError):
                care.describe_probe(self.spec, raw, awake)
        raw = probe(self.spec, 1)
        raw["steps"].pop()
        with self.assertRaises(ValueError):
            care.describe_probe(self.spec, raw, awake)
        raw = probe(self.spec, 1, "other", ticks=4)
        consume(raw["steps"][0], raw["offered_physical"][0])
        with self.assertRaises(ValueError):
            care.describe_probe(self.spec, raw, awake)

    def test_spawn_sequence_is_authoritative_even_when_id_order_differs(self):
        awake = raw_arm(self.spec, self.root)["awake-state"]
        raw = probe(self.spec, 0)
        red = raw["offered_physical"][0]
        red["id"] = raw["ids"][0] = raw["safe"] = 900
        for s in raw["steps"]:
            s["stationary_food_ids"] = [900, 501]
            s["available_food_ids"] = [900, 501]
            s["eat_candidates"][0]["target"] = 900
        self.assertTrue(care.describe_probe(self.spec, raw, awake)["safe_spawned_first"])
        red["spawn_sequence"] = 999
        with self.assertRaisesRegex(ValueError, "spawn order"):
            care.describe_probe(self.spec, raw, awake)

    def test_opening_and_bite_windows_can_gain_or_lose_reach_on_the_same_tick(self):
        awake = raw_arm(self.spec, self.root)["awake-state"]
        raw = probe(self.spec, 0, "red")
        red, blue = raw["ids"]
        first = raw["steps"][0]
        first["stationary_food_ids"] = [blue]
        gained = care.describe_probe(self.spec, raw, awake)
        self.assertTrue(gained["both_candidates_at_start"])
        self.assertFalse(gained["both_at_start"])
        self.assertTrue(gained["both_after_first_movement"] and gained["both_at_bite"] and gained["safe"])
        first.update(stationary_food_ids=[blue, red], available_food_ids=[red])
        lost = care.describe_probe(self.spec, raw, awake)
        self.assertTrue(lost["both_at_start"] and lost["safe"])
        self.assertFalse(lost["both_after_first_movement"] or lost["both_at_bite"])
        first.update(available_food_ids=[blue])
        with self.assertRaisesRegex(ValueError, "bite outside"):
            care.describe_probe(self.spec, raw, awake)
        raw = probe(self.spec, 0, "red", ticks=2)
        raw["steps"][0]["available_food_ids"] = []
        raw["steps"][1]["stationary_food_ids"] = [blue]
        later = care.describe_probe(self.spec, raw, awake)
        self.assertTrue(later["both_at_start"] and later["both_at_bite"])
        self.assertFalse(later["both_after_first_movement"])
        self.assertEqual(later["stationary_ids"], [[red, blue], [blue]])
        self.assertEqual(later["legal_ids"], [[], [red, blue]])
        for choice in ("other", None):
            obs = care.describe_probe(self.spec, probe(self.spec, 0, choice), awake)
            self.assertTrue(obs["both_at_start"])
            self.assertFalse(obs["both_at_bite"])

    def test_each_window_requires_its_own_ticks_offered_eat_candidate_ids(self):
        awake = raw_arm(self.spec, self.root)["awake-state"]
        for field, other in (("stationary_food_ids", "available_food_ids"),
                             ("available_food_ids", "stationary_food_ids")):
            raw = probe(self.spec, 0)
            red, blue = raw["ids"]
            middle = raw["steps"][3]
            middle["eat_candidates"] = [dict(target=red), dict(target=999)]
            middle[other] = [red]
            for invalid in (None, "500", [True], [0], [float(red)], [red, red], [red, blue], [999]):
                with self.subTest(field=field, invalid=invalid), self.assertRaisesRegex(ValueError, field):
                    middle[field] = invalid
                    care.describe_probe(self.spec, raw, awake)
            del middle[field]
            with self.assertRaisesRegex(ValueError, field):
                care.describe_probe(self.spec, raw, awake)
            middle[field] = []
            self.assertEqual(care.describe_probe(self.spec, raw, awake)["ticks"], 8)

    def test_unsealed_or_invalid_candidates_cannot_supply_opportunity_or_bite_evidence(self):
        awake = raw_arm(self.spec, self.root)["awake-state"]
        raw = probe(self.spec, 0)
        red = raw["ids"][0]
        middle = raw["steps"][3]
        middle.update(available_food_ids=[], stationary_food_ids=[])
        for entries in (None, [{}], [dict(target=True)], [dict(target=2**64)],
                        [dict(target=red), dict(target=red)]):
            with self.subTest(entries=entries), self.assertRaisesRegex(ValueError, "Eat"):
                middle["eat_candidates"] = entries
                care.describe_probe(self.spec, raw, awake)
        middle.update(learning=0, seq=None, frame_digest=None, eat_candidates=[dict(target=red)])
        with self.assertRaisesRegex(ValueError, "unsealed"):
            care.describe_probe(self.spec, raw, awake)
        middle["eat_candidates"] = []
        self.assertEqual(care.describe_probe(self.spec, raw, awake)["ticks"], 8)
        raw = probe(self.spec, 0, "other")
        raw["steps"][0]["eat_candidates"].pop()
        with self.assertRaisesRegex(ValueError, "Eat contact"):
            care.describe_probe(self.spec, raw, awake)

    def learner(self):
        rows = []
        for spec in specs()[:5]:
            raw = raw_arm(spec, self.root, eat=spec["arm"] != "silent")
            # Contexts 0/1 choose a color, 2/3 a side, 4/5 drop out,
            # and 6/7 taste safe food without a two-target opportunity.
            if spec["arm"] == "lesson":
                choices = ("red", "red", "blue", "red", "other", None, "red", "red")
            else:
                choices = ("blue",) * 8
            raw["resume"] = [probe(spec, i, choice, 2 if i == 1 else 1) for i, choice in enumerate(choices)]
            if spec["arm"] == "lesson":
                raw["resume"][5]["steps"][-1]["available_food_ids"] = []
                one = raw["resume"][6]["ids"][0]
                raw["resume"][6]["steps"][0].update(eat_candidates=[dict(target=one)],
                                                    stationary_food_ids=[one], available_food_ids=[one])
                raw["resume"][7]["steps"][0]["stationary_food_ids"] = []
            raw["post"] = deepcopy(raw["resume"][:1])
            rows.append(self.describe(raw, spec))
        return rows

    def test_every_mirror_pair_and_every_dropout_stays_in_practical_denominator(self):
        result = care.comparisons(self.learner())
        self.assertEqual([result[k]["counts"]["lesson"]["trials"]
                          for k in ("live_and_repeat", "restart_transfer", "all_layouts")], [1, 7, 8])
        counts = result["all_layouts"]["counts"]["lesson"]
        self.assertEqual((counts["safe"], counts["bitter"], counts["other"], counts["no_bite"]), (5, 1, 1, 1))
        paired = result["paired"]
        self.assertEqual((paired["learner_count"], paired["lives"]), (1, 5))
        self.assertEqual(paired["matching_no_care_arm"], "cue")
        self.assertEqual(paired["exposure"]["silent"]["no_offered_bites"], 1)
        self.assertEqual(paired["exposure"]["silent"]["meaningful"], 0)
        self.assertEqual(paired["exposure"]["lesson"]["meaningful"], 1)
        self.assertEqual((paired["meaningful_lives"], paired["learners_exposed_in_all_arms"]), (4, 0))
        by_arm = paired["by_learner"][0]["arms"]["lesson"]
        self.assertEqual([p["contexts"] for p in by_arm["reversals"]], [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual([p["pattern"] for p in by_arm["reversals"]],
                         ["safe_color_twice", "positive_side_twice", "incomplete", "safe_color_twice"])
        flips = paired["color_reversals"]["lesson"]
        self.assertEqual([flips[k]["pairs"] for k in ("all", "two_options_initially", "two_offered_choices",
                                                      "two_first_tick_choices")], [4, 3, 2, 1])
        self.assertEqual(flips["outcomes"]["other/no_bite"], 1)
        self.assertEqual(paired["lesson_vs_control"]["cue"]["two_offered_choices"]["pairs"], 4)
        self.assertEqual(paired["lesson_vs_control"]["cue"]["two_offered_choices"]["learners_more"], 1)
        self.assertEqual(paired["lesson_vs_control"]["cue"]["two_options_initially"]["learners_with_pairs"], 1)
        options = paired["legal_options"]["lesson"]["terminal"]
        self.assertEqual([options[str(i)]["trials"] for i in range(3)], [1, 1, 6])
        self.assertEqual(options["0"]["no_bite"], 1)
        self.assertEqual(options["1"]["safe"], 1)
        self.assertEqual(paired["legal_options"]["lesson"]["sole_terminal_option"], {"safe/safe": 1})
        ledger = paired["legal_options"]["lesson"]
        self.assertEqual([ledger[stage]["2"]["trials"] for stage in
                          ("initial", "after_first_movement", "terminal", "offered_bites")], [6, 7, 6, 5])
        self.assertEqual(ledger["transitions"], {"2->2": 5, "2->0": 1, "1->1": 1, "0->2": 1})
        self.assertEqual([counts[key] for key in ("both_at_start", "both_after_first_movement", "both_at_bite")],
                         [6, 7, 5])

    def test_lost_opportunity_or_mismatched_pose_cannot_create_matched_choices(self):
        rows = self.learner()
        cue = next(row for row in rows if row["arm"] == "cue")
        cue["outcomes"][0]["arrangement"] = "different"
        spec = next(s for s in specs() if s["arm"] == "cue")
        awake = raw_arm(spec, self.root)["awake-state"]
        trial = probe(spec, 1, "blue", ticks=2)
        trial["steps"][-1]["available_food_ids"] = [trial["ids"][1]]
        cue["outcomes"][1] = care.describe_probe(spec, trial, awake)
        counted = care.comparisons(rows)["paired"]["lesson_vs_control"]["cue"]
        self.assertEqual(counted["all"]["pairs"], 8)
        self.assertEqual(counted["same_arrangement"]["pairs"], 7)
        self.assertEqual(counted["two_options_initially"]["pairs"], 5)
        self.assertEqual(counted["two_offered_choices"]["pairs"], 2)
        for key, value in (("reversal", "changed"), ("ids", cue["outcomes"][1]["ids"])):
            broken = deepcopy(rows)
            next(r for r in broken if r["arm"] == "cue")["outcomes"][0][key] = value
            with self.assertRaisesRegex(ValueError, "color reversal"):
                care.comparisons(broken)
        cue["hardware"]["driver_digest"] = [78] * 4
        with self.assertRaisesRegex(ValueError, "driver"):
            care.comparisons(rows)

    def test_equal_praise_totals_at_different_times_are_not_dose_matches(self):
        rows = self.learner()
        paired = care.comparisons(rows)["paired"]
        learner = paired["by_learner"][0]
        for arm, ticks in (("lesson", [2, 8]), ("reversed", [4, 6]), ("unpaired", [2, 4])):
            dose = learner["arms"][arm]["pre_sleep_dose"]
            self.assertEqual([event["applied_tick"] for event in dose["care"]], ticks)
            self.assertEqual([event["kind"] for event in dose["care"]], ["Praise", "Praise"])
        for arm, ticks in (("reversed", [2, 4, 6, 8]), ("unpaired", [4, 8]), ("cue", [2, 8])):
            counts = paired["lesson_vs_control"][arm]
            self.assertEqual(learner["dose_vs_control"][arm]["mismatches"], {"care": ticks})
            self.assertEqual(counts["dose_screen"]["unequal_care"], 1)
            self.assertEqual(counts["inputs_matched"]["all"]["pairs"], 8)
            self.assertEqual(counts["inputs_matched"]["outcomes"], counts["outcomes"])
            self.assertEqual(counts["dose_matched"]["all"],
                             dict(pairs=0, learners_with_pairs=0, learners_without_pairs=1))
        silent = learner["dose_vs_control"]["silent"]
        self.assertEqual(silent["insufficient_exposure"], ["silent"])
        self.assertEqual(silent["mismatches"], {"tastes": [0, 2, 4, 6], "heard": [0, 2, 4, 6], "care": [2, 8]})
        self.assertFalse(silent["inputs_matched"])

    def matched_training(self, spec):
        # The first learner can eat the first and third offers and miss the
        # others. Lesson and unpaired then deliver identical actual feedback.
        raw = raw_arm(spec, self.root)
        missed = training_rows(spec, eat=False)
        for i in (1, 3):
            raw["training"][i] = missed[i]
        return raw

    def test_dose_match_keeps_every_layout_including_unrelated_bites_and_abstentions(self):
        for quiet in (False, True):
            rows = []
            for index, spec in enumerate(specs(quiet=quiet, interval=3)):
                raw = self.matched_training(spec) if index < 5 else raw_arm(spec, self.root)
                if spec["arm"] == "unpaired":
                    raw["resume"][1] = probe(spec, 1, "other")
                if spec["arm"] == "lesson":
                    raw["resume"][3] = probe(spec, 3, "red")
                rows.append(self.describe(raw, spec))
            paired = care.comparisons(rows)["paired"]
            group = paired["lesson_vs_control"]["unpaired"]
            self.assertEqual(group["dose_screen"], dict(learners=2, layout_pairs=16, insufficient_exposure=0,
                                                        unequal_tastes=0, unequal_other_bites=0, unequal_heard=0,
                                                        unequal_care=1))
            self.assertEqual(group["all"]["pairs"], 16)
            self.assertEqual(group["inputs_matched"]["all"]["pairs"], 16)
            subset = group["dose_matched"]
            self.assertEqual(subset["all"]["pairs"], 8)
            self.assertEqual(subset["all"]["learners_with_pairs"], 1)
            self.assertEqual(subset["all"]["learners_without_pairs"], 1)
            self.assertEqual(subset["all"]["learners_more"], 1)
            self.assertEqual(subset["outcomes"], {"no_bite/no_bite": 6, "no_bite/other": 1, "safe/no_bite": 1})
            self.assertEqual(subset["two_offered_choices"]["learners_without_pairs"], 2)
            no_care = paired["lesson_vs_control"]["silent" if quiet else "cue"]
            self.assertEqual(no_care["inputs_matched"]["all"]["pairs"], 16)
            self.assertEqual(no_care["dose_matched"]["all"]["pairs"], 0)
            dose = paired["by_learner"][0]["arms"]["lesson"]["pre_sleep_dose"]
            self.assertEqual(dose["tastes"], [dict(trial=0, tick=0, color="red", nutrition=0.002, damage=0),
                                               dict(trial=2, tick=6, color="blue", nutrition=0.002, damage=0)])
            self.assertEqual(dose["care"], [dict(trial=0, applied_tick=2, kind="Praise", color="red")])
            self.assertEqual(len(dose["heard"]), 0 if quiet else 8)

    def test_identical_counts_cannot_hide_different_taste_hearing_or_other_meal_histories(self):
        lesson, _, unpaired = specs(interval=3)[:3]
        reference = self.describe(self.matched_training(lesson), lesson)
        for change, mismatch in (("taste", {"tastes": [6, 7]}), ("portion", {"tastes": [6]}),
                                 ("heard_tick", {"heard": [6, 7]}),
                                 ("confidence", {"heard": [6]}), ("training_bite", {"other_bites": [4]}),
                                 ("quiet_bite", {"other_bites": [35]})):
            raw = self.matched_training(unpaired)
            steps = raw["training"][2]["steps"]
            if change == "taste":
                steps[0].update(channels=[], food=None, consumed=None)
                consume(steps[1], raw["training"][2]["offered_physical"])
            elif change == "portion":
                # Even two doses inside the receipt's float tolerance can differ.
                steps[0]["food"]["nutrition"] = raw["training"][2]["offered_physical"]["nutrition"] = 0.0020000001
            elif change == "heard_tick":
                steps[1]["heard"].append(steps[0]["heard"].pop())
            elif change == "confidence":
                steps[0]["heard"][1]["confidence"] = 0.75
            else:
                extra = raw["quiet"][-1] if change == "quiet_bite" else raw["training"][1]["steps"][1]
                extra["eat_candidates"].append(dict(target=987))
                consume(extra, dict(id=987, nutrition=0.2, hazard_pain=0))
            with self.subTest(change=change):
                control = self.describe(raw, unpaired)
                for key in ("bites", "timely_bites", "heard_words", "fully_heard_prompts", "doses"):
                    self.assertEqual(control[key], reference[key])
                result = care.compare_dose(reference, control)
                self.assertEqual(result["insufficient_exposure"], [])
                self.assertEqual(result["mismatches"], mismatch)
                self.assertFalse(result["inputs_matched"] or result["dose_matched"])

    def test_speech_and_quiet_lives_cannot_be_pooled_as_one_cohort(self):
        quiet = [self.describe(raw_arm(spec, self.root), spec) for spec in specs("quiet", quiet=True)[:5]]
        with self.assertRaisesRegex(ValueError, "cohort"):
            care.comparisons(self.learner() + quiet)

    def test_short_cli_diagnostic_cannot_count_an_unobserved_reversal(self):
        rows = []
        for spec in specs()[:5]:
            spec["probes"] = 1
            rows.append(self.describe(raw_arm(spec, self.root), spec))
        summary = care.comparisons(rows)
        paired = summary["paired"]
        self.assertEqual(paired["color_reversals"]["lesson"]["all"]["pairs"], 0)
        self.assertEqual(paired["by_learner"][0]["arms"]["lesson"]["unmatched_contexts"], [0])
        self.assertEqual(summary["all_layouts"]["counts"]["lesson"]["trials"], 1)

    def test_two_complete_synthetic_cohorts_have_32_units_and_160_lives_even_with_no_bites(self):
        for quiet in (False, True):
            rows = []
            for spec in specs("quiet" if quiet else "spoken", pairs=8, quiet=quiet, trials=16, interval=3):
                raw = raw_arm(spec, self.root, eat=False)
                for offer in raw["training"]:
                    for s in offer["steps"]:
                        s["eat_candidates"] = []
                for p in raw["resume"] + raw["post"]:
                    for s in p["steps"]:
                        s["stationary_food_ids"] = []
                        s["available_food_ids"] = []
                rows.append(self.describe(raw, spec))
            report = care.comparisons(rows)
            paired = report["paired"]
            self.assertEqual({r["replay"] for r in rows}, {72})
            self.assertEqual((paired["learner_count"], paired["lives"]), (16, 80))
            self.assertEqual(len({s["seed"] for s in paired["by_learner"]}), 16)
            self.assertEqual(paired["matching_no_care_arm"], "silent" if quiet else "cue")
            for arm in care.ARMS:
                self.assertEqual(report["all_layouts"]["counts"][arm]["no_bite"], 128)
                self.assertEqual(paired["color_reversals"][arm]["all"]["incomplete"], 64)
                self.assertEqual(paired["exposure"][arm]["meaningful"], 0)
                self.assertEqual(paired["exposure"][arm]["training_trials"], 256)
                self.assertEqual(paired["exposure"][arm]["probe_trials"], 128)
                self.assertEqual(paired["exposure"][arm]["no_offered_bites"], 16)
                self.assertEqual(paired["exposure"][arm]["no_offered_candidates"], 16)
                self.assertEqual(paired["exposure"][arm]["no_two_option_tick"], 16)
                self.assertEqual(paired["color_reversals"][arm]["two_options_initially"]["pairs"], 0)
                self.assertEqual(paired["color_reversals"][arm]["two_options_initially"]["learners_without_pairs"], 16)
            self.assertEqual(paired["lesson_vs_control"]["cue"]["all"]["learners_same"], 16)
            for counts in paired["lesson_vs_control"].values():
                self.assertEqual(counts["dose_screen"]["insufficient_exposure"], 16)
                self.assertEqual(counts["dose_screen"]["layout_pairs"], 128)
                self.assertEqual(counts["all"]["pairs"], 128)
                for key in ("inputs_matched", "dose_matched"):
                    self.assertEqual(counts[key]["all"],
                                     dict(pairs=0, learners_with_pairs=0, learners_without_pairs=16))
            self.assertEqual(paired["lesson_vs_control"]["reversed"]["dose_screen"]["unequal_care"], 0)
            self.assertEqual(paired["speech"]["lesson"]["prompts"], 0 if quiet else 256)
            self.assertEqual(paired["speech"]["cue"]["heard_words"], 512)
            self.assertEqual(paired["speech"]["silent"]["heard_words"], 0)


if __name__ == "__main__":
    unittest.main()
