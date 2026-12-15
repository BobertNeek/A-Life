"""Run with python -B -m unittest discover -s .codex/skills/weight-space-workbench/scripts."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import inspect_recipe as inspector


EDIT = dict(index=0, old_bits=0x3F800000, new_bits=0x3F000000)
PATCH = dict(expected_revision="0", scope="recurrent_only", edits=[EDIT])
BRANCH = dict(target=288, threshold=0, output_gain=1, inputs=[dict(source=256, weight=1)])


class RecipeTests(unittest.TestCase):
    def run_cli(self, doc, *extra_args):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            with patch("sys.argv", ["inspect_recipe", "validate", str(path), *extra_args]):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    return inspector.main()

    def test_invalid_patches_fail_cleanly(self):
        for doc in (
            None, {"scope": "recurrent_only"}, dict(PATCH, schema=1, v11_membrane_biases=[]),
            dict(PATCH, expected_revision=0), dict(PATCH, expected_revision="01"),
            dict(PATCH, expected_revision=str(2**64)), dict(PATCH, edits=None),
            dict(PATCH, edits=[None]), dict(PATCH, edits=[dict(index=0, new_bits=0)]),
            dict(PATCH, edits=[dict(EDIT, new_bits="0")]), dict(PATCH, edits=[dict(EDIT, index=False)]),
            dict(PATCH, edits=[EDIT, EDIT]), dict(PATCH, edits=[dict(EDIT, new_bits=0x7F800000)]),
            dict(PATCH, v11_dendritic_branches=[]), dict(PATCH, v11_dendritic_branches={"branches": [None]}),
            dict(PATCH, v11_dendritic_branches={"branches": [dict(BRANCH, inputs=[None])]}),
            dict(PATCH, v11_dendritic_branches={"branches": [BRANCH] * 17}),
            dict(PATCH, v11_sparse_edges=[None]), dict(PATCH, v11_sparse_edges=1),
            dict(PATCH, vnext_config={"ponder_conflict_margin": -1}),
            dict(PATCH, vnext_config={"kv_scratchpad_enabled": True, "kv_write_gate_neuron": 2048}),
            dict(PATCH, vnext_config={"silent_inner_speech": 1}),
            dict(PATCH, vnext_config={"inner_speech_gain": 1e40}),
            dict(PATCH, guardrails={"max_edited_synapses": 0}),
            dict(PATCH, guardrails={"max_abs_weight": 0.25}),
        ):
            with self.subTest(doc=doc):
                self.assertEqual(self.run_cli(doc), 1)

    def test_patch_and_export_formats(self):
        self.assertEqual(self.run_cli({"patch": PATCH}), 0)
        self.assertEqual(self.run_cli(dict(PATCH, edits=[], vnext_config={"kv_decay": 0.5})), 0)
        export = dict(schema=1, revision="1", policy_version="0", source_sha256="a"*64,
                      base_phenotype_hash="b"*64, target_phenotype_hash="c"*64,
                      edits=[EDIT], scope="recurrent_only", guardrails={},
                      v11_dendritic_branches={"branches": [BRANCH]})
        self.assertEqual(self.run_cli({"recipe": export, "written_path": None}), 0)
        self.assertEqual(self.run_cli(dict(export, unexpected=True)), 1)

    def test_template_mode_accepts_lab_recipes_strictly(self):
        raw_template = dict(scope="recurrent_only", edits=[EDIT])
        wrapped_template = dict(name="r62_final", base="R61", patch=raw_template)
        # Strict mode rejects revision-agnostic and metadata-wrapped templates
        self.assertEqual(self.run_cli(raw_template), 1)
        self.assertEqual(self.run_cli(wrapped_template), 1)
        # --template accepts both while keeping payload checks strict
        self.assertEqual(self.run_cli(raw_template, "--template"), 0)
        self.assertEqual(self.run_cli(wrapped_template, "--template"), 0)
        self.assertEqual(self.run_cli(dict(raw_template, expected_revision="3"), "--template"), 0)
        for bad in (
            dict(raw_template, expected_revision=0),
            dict(raw_template, expected_revision=None),
            dict(raw_template, expected_revision="01"),
            dict(raw_template, unknown_field=1),
            dict(name="bad_inner", patch=dict(raw_template, v11_membrane_biases=[])),
            dict(patch=raw_template, recipe=raw_template),
            dict(scope="recurrent_only", edits=[]),
        ):
            with self.subTest(bad=bad):
                self.assertEqual(self.run_cli(bad, "--template"), 1)

    def test_base_checks_use_scoped_weights(self):
        pheno = {
            "synapses": [
                dict(kind="Recurrent", genetic_weight=1.0, route_index=0),
                dict(kind={"Decoder": {"head": "MemoryContext"}}, genetic_weight=10, route_index=0),
            ],
            "projections": [{"projection_type": "Homeostatic"}],
            "foundation_abi_selection": {"abi_selection": "CanonicalV2"},
        }
        inspector.validate_edits(dict(PATCH, guardrails={"max_relative_l2_delta": 0.5}), pheno, [])
        for change in (
            dict(scope="decoder_all"), dict(edits=[dict(EDIT, old_bits=0)]),
            dict(edits=[dict(EDIT, new_bits=0xBF800000)]), dict(edits=[dict(EDIT, index=2)]),
            dict(guardrails={"max_edited_fraction": 0.5}),
            dict(guardrails={"max_relative_l2_delta": 0.49}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                inspector.validate_edits(dict(PATCH, **change), pheno, [])
