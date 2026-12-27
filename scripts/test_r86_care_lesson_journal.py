"""Synthetic R86 journal tests. No binary, GPU, player files or live saves are used."""
import contextlib
import io
from pathlib import Path
import stat
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_r86_care_lesson as care


STARTED = f"\nrunning 1 test\ntest {care.TEST} ... "
PASSED = STARTED + "ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 70 filtered out; finished in 1.2s\n"


def synthetic_post(spec):
    """The smallest useful raw fixture for the real describe() and comparisons() paths."""
    start = dict(id=1, genome=spec["seed"], phenotype=[9])
    before = dict(start, tick=8, topology=[11], sleep=dict(cycles_completed=0), replay_events=1)
    awake = dict(before, tick=24, sleep=dict(cycles_completed=1), checkpoint=[33], lifetime=dict(nonzero=1),
                 sleep_work=dict(status="Consolidated", replay_event_count=1))
    replay = dict(schema_version=1, events=[dict(sequence_id=1)], canonical_digest=[1],
                  synapse_spans=[], eligibility_samples=[])
    request = dict(cycle_id=1, replay_digest=[1], expected_output_generation=4)
    pending = dict(intent=dict(cycle_id=1), replay_digest=[1], replay_event_count=1, replay_eligibility_sample_count=0)
    output = dict(output_generation=4, output_digest=[3])
    stages = [
        dict(Pending=pending), dict(Prepared=dict(request=request)), dict(Submitted=dict(request=request, job_id=8)),
        dict(Completed=dict(request=request, staged=dict(job_id=8, **output))),
        dict(Committed=dict(cycle_id=1, **output)),
    ]
    training = []
    step = dict(phase="Awake", cycles=0, body_sleeping=False, fatigue=0.01, pressure=0.01,
                consumed=None, heard=[], eat_candidates=[dict(target=5)])
    for i in range(spec["trials"]):
        heard = [dict(source_kind="Player", utterance_id=i, token_id=t, confidence=1) for t in (8, 1)]
        steps = [dict(step, tick=2 * i + j, seq=2 * i + j + 1) for j in range(2)]
        if spec["spoken"]:
            steps[0]["heard"] = heard
        training.append(dict(trial=i, red=(i in (0, 3)), id=5, taken=False, care=None,
                             prompt=dict(utterance_id=i) if spec["spoken"] else None, steps=steps))
    return {
        "gpu": dict(adapter_name="synthetic", vendor_id=1, device_id=2, backend_api="vulkan"),
        "start": start, "training": training, "before-sleep": before, "awake-state": awake, "place-setting": [],
        "awake": dict(seed=spec["seed"]), "before-replay": replay, "replay": replay,
        "gpu-brain/live-structural-topology-a": dict(canonical_digest=[11], phenotype_hash=[9]),
        "sleep": [dict(consolidation=s) for s in stages], "quiet": [dict(step, tick=8)],
        "schedule": dict(fatigue_threshold=0.9, sleep_pressure_threshold=0.6),
        "sleep-request": dict(trigger="RecoveryProtocol"), "post": [probe(spec, 0)],
    }


def probe(spec, offset):
    step = dict(heard=[], eat_candidates=[dict(target=1), dict(target=2)], health=1, pain=0, consumed=None, food=None)
    return dict(context=(spec["first"] + offset) % 8, ids=[1, 2], safe=1 if spec["safe"] == "red" else 2,
                variety="Sunberry", red_positive=True, choice=None, steps=[step])


class JournalTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="qualia-care-journal-")
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name).resolve()
        self.out = self.base / "run"
        self.exe = self.base / "dummy.exe"
        self.exe.write_bytes(b"synthetic input only")
        self.args = ["--exe", str(self.exe), "--out", str(self.out), "--cohort", "script-fixture",
                     "--pairs", "1", "--probes", "2", "--interval", "2", "--trials", "4"]
        self.audit = ["--out", str(self.out), "--audit-only"]
        self.retry = self.args + ["--resume", "--retry-interrupted"]
        self.calls = []
        self.interrupt = None
        self.plan = list(care.design("script-fixture", 1))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(care.subprocess, "Popen", side_effect=AssertionError("unexpected process")))
        self.enterContext(patch.object(care, "launch", self.synthetic_launch))
        # Keep the fixture suite light on spinning disks. The real file contents,
        # exclusive lock and atomic renames still exercise Windows filesystem semantics.
        self.enterContext(patch.object(care.os, "fsync", lambda fd: None))

    def arm(self, i):
        return care.arm_dir(self.out, self.plan[i])

    def synthetic_launch(self, exe, root, phase):
        self.assertEqual(exe, self.out / "care-lesson.exe")
        self.assertFalse(exe.samefile(self.exe))
        self.calls.append((root, phase))
        if self.interrupt == len(self.calls):
            (root / f"{phase}.log").write_text(STARTED, encoding="utf-8")
            raise KeyboardInterrupt
        spec = care.read(root / "spec.json")
        if phase == "post":
            (root / "gpu-brain").mkdir()
            rows = synthetic_post(spec)
            (root / "gpu-brain" / "bank.bin").write_bytes(b"raw weights fixture")
        else:
            rows = {"resume-gpu": care.read(root / "gpu.json"), "restored-state": care.read(root / "awake-state.json"),
                    "resume": [probe(spec, i) for i in range(spec["probes"])]}
        for name, data in rows.items():
            (root / (name + ".json")).write_bytes(care.encoded(data))
        stamp = time.time_ns()
        status = PASSED
        if phase == "post":
            status = status.replace("... ok", "... adapter=synthetic GPU phenotype=9 class=Standard2048 authority=true\nok")
        (root / f"{phase}.log").write_text(status, encoding="utf-8")
        care.write(root / f"{phase}-process.json", dict(pid=len(self.calls), started_ns=stamp, finished_ns=stamp, status=0))

    def refused(self, args):
        prior = list(self.calls)
        with self.assertRaises((OSError, ValueError)):
            care.main(args)
        self.assertEqual(prior, self.calls)

    def stop_after_child(self, number, torn=None):
        def finish_then_interrupt(exe, root, phase):
            self.synthetic_launch(exe, root, phase)
            if len(self.calls) == number:
                receipt = root / f"{phase}-process.json"
                if torn == "missing":
                    receipt.unlink()
                elif torn is not None:
                    receipt.write_bytes(receipt.read_bytes()[:torn])
                raise KeyboardInterrupt

        with patch.object(care, "launch", finish_then_interrupt), self.assertRaises(KeyboardInterrupt):
            care.main(self.args)

    def stop_before_publish(self, predicate, args=None):
        replace = care.os.replace

        def stop(pending, live):
            if predicate(care.read(pending)["state"]):
                raise KeyboardInterrupt
            replace(pending, live)

        with patch.object(care.os, "replace", stop), self.assertRaises(KeyboardInterrupt):
            care.main(self.args if args is None else args)

    def stop_at_second_arm(self, retry=False):
        self.interrupt = 3
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.retry if retry else self.args + ["--resume"])
        self.assertEqual(self.calls, [(self.arm(0), "post"), (self.arm(0), "resume"), (self.arm(1), "post")])

    def test_stop_after_native_post_before_phase_checkpoint(self):
        self.stop_after_child(1)
        post = care.inventory(self.arm(0))
        self.stop_at_second_arm()
        self.assertTrue(post.items() <= care.inventory(self.arm(0)).items())
        self.assertEqual(care.read(self.out / "journal.json")["state"]["interrupted"], [])

    def test_clean_named_post_log_can_replace_missing_receipt_without_inventing_exit(self):
        self.stop_after_child(1, "missing")
        root = self.arm(0)
        post = care.inventory(root)
        log = root / "post.log"
        raw = log.read_bytes()
        for malformed in (PASSED.replace(care.TEST, "other_test"), PASSED + PASSED, PASSED + "error: diagnostic",
                          PASSED.split(" 0 ignored;")[0], PASSED.replace("... ok", "... unknown\nok")):
            log.write_text(malformed, encoding="utf-8")
            self.refused(self.retry)
        log.write_bytes(raw)
        awake = root / "awake-state.json"
        state = awake.read_bytes()
        awake.unlink()
        self.refused(self.retry)
        awake.write_bytes(state)
        care.main(self.args + ["--resume"])
        self.assertTrue(post.items() <= care.inventory(root).items())
        self.assertFalse((root / "post-process.json").exists())
        proof = care.read(root / "post-recovered.json")
        self.assertEqual(proof["log_sha256"], care.digest(log))
        self.assertFalse({"status", "pid", "finished_ns", "started_ns"} & proof.keys())
        self.assertEqual(self.calls.count((root, "post")), 1)
        care.main(self.audit)
        (root / "post-recovered.json").unlink()
        self.refused(self.audit)
        self.refused(self.retry)

    def test_torn_post_receipt_is_retained_exactly(self):
        self.stop_after_child(1, 22)
        root = self.arm(0)
        path = root / "post-process.json"
        fragment = path.read_bytes()
        for malformed in (b'{"status": 1', b'not a process record', b'{"status":0,"status":1}'):
            path.write_bytes(malformed)
            self.refused(self.retry)
        path.write_bytes(fragment)
        self.stop_at_second_arm(retry=True)
        self.assertEqual(path.read_bytes(), fragment)
        self.assertEqual(care.read(root / "post-recovered.json")["torn_receipt_sha256"], care.digest(path))

    def test_no_new_birth_or_restart_when_both_native_processes_completed(self):
        self.stop_after_child(2)
        root = self.arm(0)
        original = care.inventory(root)
        self.stop_at_second_arm()
        self.assertTrue(original.items() <= care.inventory(root).items())
        self.assertTrue((root / "observations.json").exists())

    def test_completed_restart_with_missing_receipt_needs_both_log_and_real_output(self):
        self.stop_after_child(2, "missing")
        root = self.arm(0)
        log = root / "resume.log"
        log.write_text(STARTED, encoding="utf-8")
        self.refused(self.retry)
        log.write_text(PASSED, encoding="utf-8")
        output = root / "resume.json"
        original = output.read_bytes()
        output.unlink()
        self.refused(self.retry)
        output.write_bytes(original)
        observations = root / "observations.json"
        observations.write_bytes(b"{}")
        before = care.inventory(root)
        self.refused(self.retry)
        self.assertEqual(before, care.inventory(root))
        observations.unlink()
        self.stop_at_second_arm()
        self.assertTrue((root / "resume-recovered.json").exists())
        self.assertFalse((root / "resume-process.json").exists())

    def test_reconcile_observations_written_before_completion_checkpoint(self):
        original = care.checkpoint

        def stop_after_observations(out, journal):
            if journal["completed"]:
                raise KeyboardInterrupt
            original(out, journal)

        with patch.object(care, "checkpoint", stop_after_observations), self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        path = self.arm(0) / "observations.json"
        correct = path.read_bytes()
        path.write_bytes(b"{}")
        self.refused(self.retry)
        path.write_bytes(correct)
        stamp = path.stat().st_mtime_ns
        self.stop_at_second_arm()
        self.assertEqual(stamp, path.stat().st_mtime_ns)
        self.assertEqual(correct, path.read_bytes())

    def test_pending_post_checkpoint_requires_unchanged_predecessor_and_raw_files(self):
        self.stop_before_publish(lambda state: (state["active"] or {}).get("phase") == "resume")
        pending = self.out / "journal.pending"
        live = self.out / "journal.json"
        current, candidate = live.read_bytes(), pending.read_bytes()
        self.refused(self.audit)
        for bad in (candidate[:-9], current, b'{"state": 0}'):
            pending.write_bytes(bad)
            self.refused(self.retry)
            self.assertEqual(live.read_bytes(), current)
            self.assertEqual(pending.read_bytes(), bad)
        pending.write_bytes(candidate)
        post = self.arm(0) / "post.json"
        original = post.read_bytes()
        post.write_bytes(b"{}")
        self.refused(self.retry)
        self.assertEqual(live.read_bytes(), current)
        self.assertEqual(pending.read_bytes(), candidate)
        post.write_bytes(original)
        self.stop_at_second_arm()
        self.assertFalse(pending.exists())

    def test_pending_arm_seal_cannot_repair_missing_measurements(self):
        self.stop_before_publish(lambda state: bool(state["completed"]))
        report = self.arm(0) / "observations.json"
        original = report.read_bytes()
        report.unlink()
        self.refused(self.retry)
        self.assertTrue((self.out / "journal.pending").exists())
        report.write_bytes(original)
        self.stop_at_second_arm()

    def test_pending_archive_boundaries_never_rerun_post(self):
        self.interrupt = 2
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        root = self.arm(0)
        post = care.read(self.out / "journal.json")["state"]["active"]["post"]
        self.stop_before_publish(lambda state: "archiving" in state["active"], self.retry)
        self.assertTrue((root / "resume.log").exists())
        self.stop_before_publish(lambda state: bool(state["interrupted"]), self.retry)
        self.assertEqual(post, care.inventory(root))
        self.assertTrue((care.archive_path(root, 1) / "resume.log").exists())
        self.interrupt = 4
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args + ["--resume"])
        self.assertEqual(self.calls[:3], [(root, "post"), (root, "resume"), (root, "resume")])

    def test_pending_identity_cannot_roll_back_a_completed_prefix(self):
        self.stop_before_publish(lambda state: len(state["completed"]) == 1 and state["active"] is not None)
        pending = self.out / "journal.pending"
        record = care.read(pending)
        record["state"]["completed"] = []
        record["sha256"] = care.fingerprint(record["state"])
        pending.write_bytes(care.encoded(record))
        before = care.inventory(self.out)
        self.refused(self.retry)
        self.refused(self.audit)
        self.assertEqual(before, care.inventory(self.out))

    def test_final_pending_journal_can_be_audited_without_publishing_it(self):
        self.stop_before_publish(lambda state: state["finished"])
        before = care.inventory(self.out)
        care.main(self.audit)
        self.assertEqual(before, care.inventory(self.out))
        care.main(self.args + ["--resume"])
        self.assertFalse((self.out / "journal.pending").exists())
        care.main(self.audit)
        self.assertEqual(len(self.calls), 20)

    def test_complete_and_read_only_audit_do_not_launch_or_rewrite(self):
        care.main(self.args)
        self.assertEqual(self.calls, [(self.arm(i), phase) for i in range(10) for phase in ("post", "resume")])
        before = care.inventory(self.out)
        times = {k: (self.out / k).stat().st_mtime_ns for k in before}
        self.refused(self.args)  # Never start over in an existing root.
        care.main(self.args + ["--resume"])
        self.exe.unlink()  # Audit must not open the recorded command's input path.
        care.main(self.audit)
        self.assertEqual(len(self.calls), 20)
        self.assertEqual(before, care.inventory(self.out))
        self.assertEqual(times, {k: (self.out / k).stat().st_mtime_ns for k in before})

    def test_verified_prefix_and_explicit_interruption_keep_original_attempt(self):
        self.interrupt = 6
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        partial = care.inventory(self.arm(2))
        self.refused(self.args + ["--resume"])
        self.refused(self.audit)
        with care.exclusive_run(self.out):
            self.refused(self.retry)
        for flag in (["--cohort", "different"], ["--pairs", "2"], ["--quiet-care"], ["--scold"],
                     ["--trace"], ["--interval", "3"], ["--trials", "8"], ["--probes", "3"]):
            self.refused(self.retry + flag)
        with patch.object(care, "__file__", str(self.exe)):
            self.refused(self.retry)
        self.exe.write_bytes(b"changed")
        self.refused(self.retry)
        self.exe.write_bytes(b"synthetic input only")
        self.assertEqual(partial, care.inventory(self.arm(2)))
        care.main(self.retry)
        self.assertEqual(self.calls[6], (self.arm(2), "resume"))
        self.assertEqual(self.calls[7:], [(self.arm(i), phase) for i in range(3, 10) for phase in ("post", "resume")])
        archive = care.archive_path(self.arm(2), 1)
        self.assertEqual({"resume.log": partial.pop("resume.log")}, care.inventory(archive))
        self.assertTrue(partial.items() <= care.inventory(self.arm(2)).items())
        care.main(self.audit)
        (archive / "resume.log").write_bytes(b"changed")
        self.refused(self.audit)

    def test_clean_pause_at_an_arm_boundary_needs_no_retry_flag(self):
        original = care.collect_arm

        def pause(*args):
            if len(self.calls) == 2:
                raise KeyboardInterrupt
            return original(*args)

        with patch.object(care, "collect_arm", pause), self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        care.main(self.args + ["--resume"])
        self.assertEqual(len(self.calls), 20)
        self.assertEqual(self.calls[2], (self.arm(1), "post"))
        self.assertEqual(care.read(self.out / "journal.json")["state"]["interrupted"], [])

    def test_repeated_interruption_preserves_distinct_attempts_even_during_rename(self):
        self.interrupt = 1
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        root = self.arm(0)
        original = care.inventory(root)
        rename = Path.rename

        def stop_after_rename(path, destination):
            rename(path, destination)
            raise KeyboardInterrupt

        with patch.object(Path, "rename", stop_after_rename), self.assertRaises(KeyboardInterrupt):
            care.main(self.retry)
        self.interrupt = 2
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.retry)
        (root / "post.log").write_bytes(b"running 1 test")
        second = care.inventory(root)
        self.interrupt = 3
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.retry)
        self.assertEqual(original, care.inventory(care.archive_path(root, 1)))
        self.assertEqual(second, care.inventory(care.archive_path(root, 2)))
        self.assertEqual(self.calls, [(root, "post")] * 3)

    def test_archived_birth_still_binds_identity_before_first_completed_arm(self):
        self.interrupt = 1
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        root = self.arm(0)
        original = synthetic_post(care.read(root / "spec.json"))["start"]
        care.write(root / "start.json", original)
        self.interrupt = 2
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.retry)
        care.write(root / "start.json", dict(original, phenotype=[7]))
        before = care.inventory(self.out)
        self.refused(self.retry)
        self.assertEqual(before, care.inventory(self.out))

    def test_interrupted_restart_preserves_the_live_probe_even_if_archiving_itself_stops(self):
        self.interrupt = 2
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        root = self.arm(0)
        original_post = care.read(self.out / "journal.json")["state"]["active"]["post"]
        original_stat = (root / "post.json").stat()
        for name, source in (("restored-state.json", "awake-state.json"), ("resume-gpu.json", "gpu.json")):
            (root / name).write_bytes((root / source).read_bytes())
        abort = {k: v for k, v in care.inventory(root).items() if k not in original_post}
        rename = Path.rename

        def stop_after_first_move(path, destination):
            rename(path, destination)
            raise KeyboardInterrupt

        with patch.object(Path, "rename", stop_after_first_move), self.assertRaises(KeyboardInterrupt):
            care.main(self.retry)
        archive = care.archive_path(root, 1)
        self.assertEqual(len(care.inventory(archive)), 1)
        self.refused(self.args + ["--resume"])
        care.main(self.retry)
        self.assertEqual(abort, care.inventory(archive))
        self.assertTrue(original_post.items() <= care.inventory(root).items())
        final_stat = (root / "post.json").stat()
        self.assertEqual((original_stat.st_ino, original_stat.st_mtime_ns), (final_stat.st_ino, final_stat.st_mtime_ns))
        self.assertEqual(self.calls[:3], [(root, "post"), (root, "resume"), (root, "resume")])
        care.main(self.audit)

    def test_guard_termination_retains_exit_receipt_and_retries_only_restart(self):
        def stopped(exe, root, phase):
            if phase == "post":
                self.synthetic_launch(exe, root, phase)
                return
            self.calls.append((root, phase))
            (root / "resume.log").write_text(STARTED, encoding="utf-8")
            stamp = time.time_ns()
            care.write(root / "resume-process.json", dict(pid=2, started_ns=stamp, finished_ns=stamp, status=-9))
            raise RuntimeError("killed")

        with patch.object(care, "launch", stopped), self.assertRaises(RuntimeError):
            care.main(self.args)
        root = self.arm(0)
        self.refused(self.args + ["--resume"])
        log = root / "resume.log"
        original = log.read_bytes()
        log.write_bytes(b"")
        self.refused(self.retry)
        log.write_bytes(original)
        self.interrupt = 4
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.retry)
        self.assertEqual(self.calls[:3], [(root, "post"), (root, "resume"), (root, "resume")])
        archive = care.archive_path(root, 1)
        self.assertEqual(care.read(archive / "resume-process.json")["status"], -9)
        self.assertEqual(care.read(root / "resume-process.json")["status"], 0)

    def test_guard_flag_cannot_reroll_a_written_choice_or_unknown_exit(self):
        self.interrupt = 1
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        root = self.arm(0)
        log = root / "post.log"
        for text in (STARTED + "error: device lost", STARTED + "panicked at file.rs",
                     STARTED + "ok\ntest result: ok. 1 passed", STARTED + "unidentified diagnostic"):
            log.write_text(text, encoding="utf-8")
            self.refused(self.retry)
        log.write_text(STARTED, encoding="utf-8")
        receipt = root / "post-process.json"
        for status in (0, 1, 101, False, 0xC0000005):
            receipt.write_bytes(care.encoded(dict(pid=1, started_ns=1, finished_ns=2, status=status)))
            self.refused(self.retry)
        receipt.unlink()
        for fragment in (b"", b"[", care.encoded([probe(care.read(root / "spec.json"), 0)])):
            (root / "post.json").write_bytes(fragment)
            self.refused(self.retry)

    def test_unknown_restart_artifacts_and_failed_restore_are_terminal(self):
        self.interrupt = 2
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        for filename in ("resume.json", "observations.json", "foreign.json", "restored-state.json"):
            path = self.arm(0) / filename
            path.write_bytes(b"{}")
            self.refused(self.retry)
            self.assertEqual(path.read_bytes(), b"{}")
            path.unlink()
        hardware = care.read(self.arm(0) / "gpu.json")
        care.write(self.arm(0) / "resume-gpu.json", dict(hardware, device_id=999))
        self.refused(self.retry)
        self.assertFalse(care.archive_path(self.arm(0), 1).exists())

    def test_a_bad_process_is_not_an_interruption(self):
        with patch.object(care, "launch", side_effect=RuntimeError("test failure")), self.assertRaises(RuntimeError):
            care.main(self.args)
        self.refused(self.retry)
        self.assertTrue((self.arm(0) / "spec.json").exists())

    def test_modified_complete_or_partial_files_block_resumption_before_any_launch(self):
        self.interrupt = 4
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        for path in (self.out / "care-lesson.exe", self.out / "protocol.json", self.out / "journal.json",
                     self.arm(0) / "observations.json", self.arm(0) / "gpu-brain/bank.bin",
                     self.arm(0) / "post.log", self.arm(1) / "awake.json", self.arm(1) / "spec.json"):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(b"{}")
                self.refused(self.retry)
                path.write_bytes(original)
        (self.arm(1) / "resume.log").write_text("test result: FAILED", encoding="utf-8")
        self.refused(self.retry)
        (self.arm(1) / "resume.log").write_text(STARTED, encoding="utf-8")
        (self.arm(0) / "observations.json").unlink()
        self.refused(self.retry)

    def test_audit_recomputes_summaries_and_matching_even_with_resealed_files(self):
        care.main(self.args)
        journal = care.read(self.out / "journal.json")["state"]
        root = self.arm(1)
        for relative, update in (
            ("observations.json", lambda v: v.update(cue_events=999)),
            ("start.json", lambda v: v.update(extra="unmatched")),
            ("resume-process.json", lambda v: v.update(status=1)),
            ("resume.json", lambda v: v[1]["steps"][0].update(health=0.75)),
        ):
            with self.subTest(path=relative):
                path = root / relative
                original = path.read_bytes()
                raw = care.read(path)
                update(raw)
                path.write_bytes(care.encoded(raw))
                journal["completed"][1] = care.arm_fingerprint(journal, care.inventory(root))
                care.checkpoint(self.out, journal)
                self.refused(self.audit)
                path.write_bytes(original)
        journal["completed"][1] = care.arm_fingerprint(journal, care.inventory(root))
        care.checkpoint(self.out, journal)
        for name in care.REPORTS:
            path = self.out / name
            original = path.read_bytes()
            path.write_bytes(b"{}")
            self.refused(self.audit)
            self.refused(self.retry)
            path.unlink()
            self.refused(self.audit)
            self.refused(self.retry)
            path.write_bytes(original)
        protocol = care.read(self.out / "protocol.json")
        protocol["plan"].reverse()
        (self.out / "protocol.json").write_bytes(care.encoded(protocol))
        journal["protocol_sha256"] = care.digest(self.out / "protocol.json")
        care.checkpoint(self.out, journal)
        self.refused(self.audit)

    def test_reject_unplanned_paths_and_external_hardlinks(self):
        self.interrupt = 1
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        self.arm(4).mkdir()
        self.refused(self.retry)
        self.arm(4).rmdir()
        (self.arm(0) / "external").hardlink_to(self.exe)
        self.refused(self.retry)
        self.assertEqual(self.exe.read_bytes(), b"synthetic input only")

    def test_unsealed_or_relocated_output_cannot_launch(self):
        self.interrupt = 1
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        moved = self.base / "copy"
        self.out.rename(moved)
        self.refused(self.retry + ["--out", str(moved)])
        moved.rename(self.out)
        (self.out / "journal.json").unlink()
        self.refused(self.retry)
        self.refused(self.audit)

    def test_symlink_cannot_retarget_a_seed_directory(self):
        self.interrupt = 1
        with self.assertRaises(KeyboardInterrupt):
            care.main(self.args)
        parent = self.arm(0).parent
        target = self.base / "redirected"
        parent.rename(target)
        try:
            parent.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows can deny the symlink creation privilege. Exercise the
            # junction check without requesting elevation or running mklink.
            target.rename(parent)
            original = Path.lstat

            def reparse(path):
                if path == parent:
                    return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
                return original(path)

            with patch.object(Path, "lstat", reparse):
                self.refused(self.retry)
            target = parent
        else:
            self.refused(self.retry)
        self.assertTrue((target / self.arm(0).name / "post.log").exists())


if __name__ == "__main__":
    unittest.main()
