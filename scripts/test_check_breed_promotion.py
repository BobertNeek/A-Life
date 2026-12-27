"""Fail-closed checks for the optional public breed comparison."""
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import check_breed_promotion as gate
import run_world_epoch as epoch_runner


def selection():
    return dict(breed_manifest_blake3="m", genome_blake3="g", lifetime_blake3="l", nonzero_lifetime_weights=9,
                organism_id=29, source_tick=6145)


def candidate():
    return dict(role="candidate", parent_sha256=gate.PARENT, source_sha256="subject", source_blake3="m",
                genome_blake3="g", lifetime_blake3="l", nonzero_lifetime_weights=9,
                selected_adult=dict(organism_id=29, source_tick=6145))


def native_export():
    actor = dict(organism_id=29, genome_id=83, genome_blake3="g", lifetime_blake3="l", fast_blake3="f",
                 nonzero_lifetime_weights=9, gpu_cycles_completed=1, gpu_last_trigger="RestOnsetV1")
    source = dict(world_seed=11, tick=6145, source_anchor="anchor", save_blake3="save", test_fixture=False,
                  authority_generation=3, journal_blake3="journal", journal_entries_after_base=0,
                  residents=[dict(actor, eligible=True, alive=True, adult=True, nonzero_fast_weights=2,
                                  checkpoint_blake3="cp", active_weight_generation=4, last_consolidated_cycle_id=1)])
    manifest = dict(name="Meadow", origin=dict(source_checkpoint_blake3="cp", completed_sleep_cycles=1,
                                             last_consolidated_cycle_id=1))
    birth = dict(world_seed=81, birth_tick=0, organism_id=1, sealed_tick=1, cold_admission_verified=True,
                 genetic_rebuild_nonzero_lifetime=0, nonzero_lifetime_after_durable_admission=9,
                 genome_blake3="g", lifetime_blake3="l")
    receipt = dict(actor, schema="qualia.breed.selection.v1", mode="durable-learned-founder",
                   source_kind="standalone-save", uninterrupted_history_verified=False, source_seed=11,
                   source_tick=6145, source_anchor="anchor", source_save_blake3="save", test_fixture=False,
                   source_authority_generation=3, journal_blake3="journal", journal_entries_after_base=0,
                   source_weight_generation=4, discarded_nonzero_fast_weights=2, origin=manifest["origin"],
                   verified_birth=birth, topology_blake3="graph", breed_manifest_blake3="m")
    return source, manifest, receipt


def arm():
    suite = dict(unresolved_count=0, forbidden_count=0, calibrated_v2_pct=75.0)
    return dict(
        tier_zero=dict(passed=True, frozen_ungraded=0, frozen_opening_diffs=0, frozen_score=99.0,
                       frozen_imperfect_rooms=[], retention_errors=[], retention_by_room={str(i): 1 for i in range(63)}),
        capability={str(s): {str(i): dict(suite) for i in range(14)} for s in gate.DEV},
        survival=dict(benchmark="n2048-survival-v2", measured_points=100, qualification=False,
                      deployment_ready=False, blockers=[], score=99.99,
                      skills={k: {"earned": v} for k, v in gate.survival.WEIGHTS.items()}))


class BreedGateTests(unittest.TestCase):
    @patch("check_breed_promotion.subprocess.check_output")
    def test_epoch_member_needs_both_nomination_and_sealed_learning(self, run):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        snapshot = Path(tmp.name) / "epoch"
        snapshot.mkdir()
        evidence = dict(birth_anchor=None, birth_bank_observed=False, lifetime_changed_from_birth=None,
                        birth=dict(tick=55, manifest="birth"), admission=dict(manifest="birth", on_resume=False),
                        fast_only=False, gpu_cycles_completed=1)
        actor = dict(organism_id=7, eligible=True, learning_evidence=evidence, birth_tick=55,
                     gpu_cycles_completed=1, gpu_last_trigger="FatigueThreshold")
        epoch = dict(reviewed_ids=[7], native_snapshot_verified=True, run_blake3="a"*64, save_blake3="b"*64,
                     run=dict(declared_protocol="ordinary", resumed=False, start_tick=0))
        inspected = dict(world_epoch=epoch, residents=[actor], test_fixture=False, save_blake3=epoch["save_blake3"])

        def publish(legacy=False):
            start = epoch["run"]["start_tick"]
            parent = dict(snapshot="never-opened", receipt_blake3="c"*64) if epoch["run"]["resumed"] else None
            record = dict(schema="qualia.world_epoch.run.v1", start_tick=start, continuation_of=parent,
                          until_tick=120, seed=5)
            observed = dict(lives={"7": dict(death_tick=None)}, tick=120, seed=5)
            receipt = dict(schema=epoch_runner.LEGACY if legacy else epoch_runner.BOUND,
                           summary=dict(seed=5, tick=120), exact_residents=1, archive_manifests_this_run=1,
                           run_blake3=epoch["run_blake3"], save_blake3=epoch["save_blake3"])
            if not legacy:
                record.update(snapshot_schema=epoch_runner.BOUND, protocol="ordinary", hold_completed=False)
                observed["execution"] = dict(protocol="ordinary", hold_completed=False, start_tick=start,
                                             continuation_receipt_blake3=parent and parent["receipt_blake3"],
                                             run_blake3=epoch["run_blake3"], save_blake3=epoch["save_blake3"])
            for name, data in (("run", record), ("observations", observed), ("receipt", receipt)):
                (snapshot / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
            epoch["publication"] = dict(snapshot_schema=receipt["schema"], execution=observed.get("execution"),
                                        protocol_evidence="legacy-declaration" if legacy else "bound-segment",
                                        archive_manifests_this_run=1, deaths_this_run=0)

        def review(organism=7, **kwargs):
            run.return_value = json.dumps(inspected)
            return gate.reviewed_member("exe", snapshot, organism, **kwargs)

        publish(legacy=True)
        self.assertEqual(gate.source_kind(review()), "legacy-epoch")
        publish()
        self.assertEqual(review()["world_epoch"]["selected_evidence"], evidence)
        self.assertEqual(gate.source_kind(inspected), "epoch-publication")
        for trigger in ("FatigueThreshold", "SeizureHyperactivity", "CatatoniaEnergyHypoplasia"):
            with self.subTest(trigger=trigger), patch.dict(actor, gpu_last_trigger=trigger):
                review()
        with self.assertRaises(ValueError):
            review(recovery=True)
        with self.assertRaises(ValueError):
            review(8)
        for obj, key, bad in [(epoch, "native_snapshot_verified", False), (inspected, "test_fixture", True),
                              (epoch["run"], "declared_protocol", "matched-control"),
                              (epoch["run"], "declared_protocol", "rest-onset-v1"),
                              (epoch["publication"], "protocol_evidence", "legacy-declaration"),
                              (epoch["publication"], "archive_manifests_this_run", 2),
                              (epoch, "run_blake3", "changed"),
                              (evidence["birth"], "tick", 1), (evidence["admission"], "manifest", "other"),
                              (evidence, "birth_bank_observed", True), (evidence, "lifetime_changed_from_birth", False),
                              *((actor, "gpu_last_trigger", t) for t in (None, "RestOnsetV1", "ForcedRequest",
                                 "RecoveryProtocol", "ExtremeFatigue", "UnsafeActiveState", "unknown"))]:
            with self.subTest(key=key, bad=bad), patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                review()
        evidence.update(birth_anchor="opening", birth_bank_observed=True, lifetime_changed_from_birth=False)
        with self.assertRaises(ValueError):
            review()
        evidence.update(lifetime_changed_from_birth=True)
        review()
        epoch["run"].update(resumed=True, start_tick=100)
        evidence.update(birth_anchor=None, birth_bank_observed=False, lifetime_changed_from_birth=None,
                        admission=dict(manifest="readmission", on_resume=True))
        publish()
        self.assertEqual(gate.source_kind(review()), "epoch-continuation")
        evidence.update(fast_only=True, gpu_cycles_completed=0)
        actor.update(eligible=False, gpu_cycles_completed=0, gpu_last_trigger=None)
        self.assertEqual(review(recovery=True)["residents"], [actor])
        with self.assertRaises(ValueError):
            review()

    def test_source_and_cold_identity_are_independent_of_the_receipt(self):
        source, manifest, receipt = native_export()
        for trigger in ("RestOnsetV1", "ExtremeFatigue", "UnsafeActiveState"):
            with patch.dict(source["residents"][0], gpu_last_trigger=trigger):
                gate.validate_selection(dict(receipt, gpu_last_trigger=trigger), source, manifest, 29, 81)
        for key in ("source_seed", "source_tick", "source_anchor", "source_save_blake3", "source_kind",
                    "source_authority_generation", "source_weight_generation", "journal_blake3", "gpu_last_trigger",
                    "journal_entries_after_base", "uninterrupted_history_verified", "world_epoch", "origin"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.validate_selection(dict(receipt, **{key: "changed"}), source, manifest, 29, 81)
        for key in receipt["verified_birth"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                birth = dict(receipt["verified_birth"], **{key: False})
                gate.validate_selection(dict(receipt, verified_birth=birth), source, manifest, 29, 81)
        with self.assertRaises(ValueError):
            gate.validate_selection(receipt, source, manifest, 29, 82)
        manifest["origin"]["source_checkpoint_blake3"] = "different"
        with self.assertRaises(ValueError):
            gate.validate_selection(receipt, source, manifest, 29, 81)

    @patch("check_breed_promotion.subprocess.check_output")
    def test_reuse_reselects_and_pins_original_inputs(self, run):
        source, breed, receipt = native_export()

        def native(cmd):
            if cmd[1] == "inspect":
                return json.dumps(source)
            self.assertEqual(cmd[1], "select")
            self.assertEqual(cmd[2:6], [root / "save", root / "assets", "29", "Meadow"])
            self.assertEqual(cmd[7], "81")
            folder = cmd[6]
            (folder / "assets").mkdir(parents=True)
            (folder / "assets" / "bank").write_bytes(b"weights")
            gate.write(folder / "breed.json", breed)
            return json.dumps(receipt)

        run.side_effect = native
        with TemporaryDirectory() as tmp, patch.object(sys, "path", list(sys.path)):
            root = Path(tmp).resolve()
            (root / "save").write_bytes(b"source")
            (root / "exe").write_bytes(b"binary")
            args = SimpleNamespace(snapshot=None, save=root / "save", assets=root / "assets", exe=root / "exe",
                                   lab=root, organism_id=29, verification_seed=81, output=root / "new",
                                   breed=None, selection=None, name="Meadow", select_only=True, smoke=False)
            access = SimpleNamespace(ROOT=root, lab_gpu=nullcontext)
            with patch.dict(sys.modules, lab_gpu_access=access):
                args.breed, _, _, _ = gate.select(args)
                args.selection = args.output / "selection.json"
                args.output, args.select_only, args.name = root / "reuse", False, None
                manifest, selected, original, pins = gate.select(args)
                self.assertEqual(selected["source_kind"], "standalone-save")
                self.assertFalse(selected["uninterrupted_history_verified"])
                gate.recheck_source(args, original, pins)
                with patch.dict(source, source_anchor="changed"), self.assertRaises(ValueError):
                    gate.recheck_source(args, original, pins)
                bank = manifest.parent / "assets" / "bank"
                bank.write_bytes(b"altered")
                with self.assertRaises(ValueError):
                    gate.recheck_source(args, original, pins)
                args.output = root / "bad-bank"
                with self.assertRaises(ValueError):
                    gate.select(args)
                bank.write_bytes(b"weights")
                args.selection.write_text(json.dumps(dict(receipt, topology_blake3="other")), encoding="utf-8")
                args.output = root / "bad-receipt"
                with self.assertRaises(ValueError):
                    gate.select(args)
                with self.assertRaises(ValueError):
                    gate.recheck_source(args, original, pins)
                args.selection.write_text(json.dumps(receipt), encoding="utf-8")
                args.output = root / "fixture"
                with patch.dict(source, test_fixture=True), self.assertRaisesRegex(ValueError, "Fixtures"):
                    gate.select(args)

    def test_smoke_reopens_the_source_and_checks_final_pins_before_reporting(self):
        source, _, receipt = native_export()
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            manifest = root / "breed.json"
            manifest.write_bytes(b"selected")
            pins = gate.pin([manifest])
            args = SimpleNamespace(output=root, smoke=True, lab=root, exe="exe", slots=1)

            def panel(exe, parent, subject, slots, g4):
                subject = (dict(candidate(), source_sha256=gate.sha(manifest)) if subject == manifest else
                           dict(role="parent", source_sha256=gate.PARENT, parent_sha256=gate.PARENT,
                                nonzero_lifetime_weights=0, selected_adult=None))
                return nullcontext((args, dict(subject=subject, topology_blake3="graph", hardware={}, sampler={})))

            def lab(path):
                return "parent", None, 0, None, dict, SimpleNamespace(lab_gpu=nullcontext), []

            def late_change(args):
                manifest.write_bytes(b"replaced")
                return source

            with patch.multiple(gate, open_lab=lab, panel=panel, hardware=dict, tier_zero=lambda *_: {},
                                capability=lambda *_: {}, survival_rooms=lambda *_: {},
                                island=lambda *_: ({"opening_blake3": "same"}, None)):
                with patch.object(gate, "inspect_source", return_value=source):
                    report = gate.measure(args, manifest, receipt, source, pins)
                self.assertEqual(report["provenance"]["evidence_scope"], "smoke")
                self.assertFalse(report["official"])
                args.output = root / "second"
                args.output.mkdir()
                with patch.object(gate, "inspect_source", late_change), self.assertRaisesRegex(ValueError, "inputs"):
                    gate.measure(args, manifest, receipt, source, pins)
                self.assertFalse((args.output / "comparison.json").exists())

    def test_reject_wrong_parent_or_bank_even_if_scores_match(self):
        gate.bind(candidate(), "candidate", "subject", selection())
        for field in candidate():
            fake = candidate()
            fake[field] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate.bind(fake, "candidate", "subject", selection())
        swapped = dict(candidate(), source_sha256=gate.PARENT)
        with self.assertRaises(ValueError):
            gate.bind(swapped, "candidate", gate.PARENT, selection())
        with self.assertRaises(ValueError):
            gate.bind(candidate(), "parent", "subject", selection())
        for key in ("organism_id", "source_tick"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                gate.bind(candidate(), "candidate", "subject", dict(selection(), **{key: 42}))
        parent = dict(candidate(), role="parent", source_sha256=gate.PARENT, nonzero_lifetime_weights=0)
        with self.assertRaises(ValueError):
            gate.bind(parent, "parent", "subject", selection())
        gate.bind(dict(parent, selected_adult=None), "parent", "subject", selection())

    def test_coverage_and_plasticity(self):
        row = dict(room_id="a", decisions_executed=2, decision_traces=[1, 2],
                   world_ticks_executed=2, alive_at_end=True)
        data = dict(cut_id="x", revision="0", plasticity_mode="active", rooms=[row])
        self.assertEqual(gate.checked_rows(data, "x", ["a"], 2), [row])
        for bad in (dict(data, revision="1"), dict(data, cut_id="y"), dict(data, plasticity_mode="frozen"),
                    dict(data, rooms=[row, row]), dict(data, rooms=[]),
                    dict(data, rooms=[dict(row, decision_traces=[])])):
            with self.assertRaises(ValueError):
                gate.checked_rows(bad, "x", ["a"], 2)
        with self.assertRaises(ValueError):
            gate.checked_rows(data, "x", ["a"], 3)

    def test_public_design_allowlist_and_alternation(self):
        self.assertEqual(gate.DEV, (11, 29))
        with self.assertRaises(ValueError):
            gate.capability(None, None, None, None, None, None, 999, None, False)
        for i in range(gate.ROUNDS):
            self.assertEqual(gate.order(i, 0), gate.order(i, 1)[::-1])
            self.assertEqual(gate.order(i, 0), gate.order(i + 1, 0)[::-1])

    def test_room_loss_visible_at_equal_suite_score(self):
        hit = dict(condition="food", atoms=[True, True, True, True], forbidden=False, unresolved=None)
        miss = dict(hit, atoms=[True, True, False, False])
        quiet = dict(hit, condition="silence", atoms=[])
        parent = dict(a=hit, b=miss, c=quiet, d=hit)
        breed = dict(a=miss, b=hit, c=dict(quiet, forbidden=True), d=dict(hit, atoms=None, unresolved="no cue"))
        losses = gate.lost_observations(parent, breed)
        self.assertEqual(set(losses), {"a", "c"})
        self.assertEqual(losses["a"]["lost_atoms"], [3, 4])
        self.assertTrue(losses["c"]["new_forbidden_response"])
        with self.assertRaises(ValueError):
            gate.lost_observations(parent, dict(breed, a=quiet))
        breed.pop("d")
        with self.assertRaises(ValueError):
            gate.lost_observations(parent, breed)

    def test_no_partial_or_official_score(self):
        rounds = [{"parent": arm(), "candidate": arm()} for _ in range(gate.ROUNDS)]
        self.assertEqual(gate.compare(rounds)["observed_drops"], [])
        self.assertTrue(gate.HOLDS)
        with self.assertRaises(ValueError):
            gate.compare(rounds[:-1])
        incomplete = copy.deepcopy(rounds)
        incomplete[0]["candidate"]["capability"].pop("11")
        with self.assertRaises(ValueError):
            gate.compare(incomplete)
        incomplete = copy.deepcopy(rounds)
        incomplete[0]["parent"]["survival"]["qualification"] = True
        with self.assertRaises(ValueError):
            gate.compare(incomplete)
        rounds[0]["candidate"]["survival"]["skills"]["flinch"]["earned"] = 0
        rounds[0]["candidate"]["tier_zero"]["frozen_imperfect_rooms"] = ["miss"]
        rounds[1]["candidate"]["capability"]["11"]["2"]["unresolved_count"] = 1
        rounds[2]["candidate"]["tier_zero"].update(passed=False, frozen_opening_diffs=1)
        result = gate.compare(rounds)
        self.assertEqual(result["new_frozen_misses"], [{"round": 1, "frozen": "miss"}])
        self.assertEqual(result["observed_drops"], ["survival/flinch"])
        self.assertTrue(result["public_issues"])
        self.assertNotIn("capability/11/2", result["paired_means"])
        self.assertNotIn("frozen", result["paired_means"])

    @patch("check_breed_promotion.subprocess.check_output")
    def test_reject_mismatched_hardware_or_island_founder(self, run):
        adapter = {k: "device" for k in ("backend_api", "adapter_name", "vendor_id", "device_id", "driver_digest",
                                          "feature_digest", "limits_digest", "gpu_layout_version", "backend_version")}
        adapter.update(backend_api="vulkan", adapter_name="NVIDIA RTX", vendor_id=0x10DE)
        for bad in (dict(adapter, backend_api="dx12"), dict(adapter, adapter_name="SwiftShader"),
                    dict(adapter, vendor_id=1)):
            with self.assertRaises(ValueError):
                gate.hardware(bad)
        report = dict(hardware=adapter, checkpoint_sha256="subject", seed=21419, ticks_requested=2, ticks_executed=2,
                      eat_interaction_protocol=gate.rooms.EAT_INTERACTION_PROTOCOL, execution_backend="gpu_authoritative",
                      natural_supplies=True, mutations_disabled=True, adult_founders=False, effective_hatch_limit=24,
                      runtime_errors=[], ecology={"initial_edible_foods": gate.survival.INITIAL_EDIBLE_FOODS},
                      individuals={str(i): {"generation": 1} for i in range(4)})
        data = dict(schema="qualia.breed.island.v1", report=report,
                    subjects=[dict(candidate(), organism_id=i, birth_tick=0) for i in range(1, 5)])
        run.return_value = json.dumps(data)
        call = ("exe", "base", "manifest", "candidate", 21419, True, selection(), "subject")
        self.assertIsNone(gate.island(*call, adapter)[1])
        with self.assertRaises(ValueError):
            gate.island(*call, dict(adapter, vendor_id=0))
        data["subjects"][2]["lifetime_blake3"] = "wrong"
        run.return_value = json.dumps(data)
        with self.assertRaises(ValueError):
            gate.island(*call, adapter)


if __name__ == "__main__":
    unittest.main()
