"""Pre-registered variant catalog for the R83 Standard2048 brain architecture
mutation experiment.

Covers:
  - Paired unaltered R83 control
  - Diagnostic boundary checks (neutral interval, inherited 512 branch floor,
    trained-foundation no-op, invalid construction, clamped motor width / sparse budget)
  - Single-locus controlled edits across regions, connectivity/structural,
    dendrites, motor, attention/concepts/gaps, memory, prediction,
    plasticity/learning/sleep/receptors, and inherited vNext circuits
  - Targeted multi-locus interactions and compensating pairs
  - Broad deterministic random multi-locus combinations (2..6 loci)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def v(vid: str, domain: str, group: str, edits: dict[str, Any], notes: str = "") -> dict[str, Any]:
    return {"id": vid, "domain": domain, "group": group, "edits": edits, "notes": notes}


def build_catalog(random_count: int = 30, random_seed: int = 20261222) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = [
        # ── Paired unaltered R83 control ──
        v("control_r83", "control", "control", {}, "Unaltered R83 diploid germline baseline"),

        # ── Diagnostic boundary / validity controls (audited before simulation) ──
        v("diag_neutral_sensory", "diagnostic", "diagnostic", {"sensory_lobe_ratio": 0.215},
          "Inside R83 neutral interval [0.20, 0.23] -> expected unchanged_neutral"),
        v("diag_floor_dendrites_256", "diagnostic", "diagnostic", {"dendritic_branch_capacity": 256},
          "Below inherited template 512 floor -> expected unchanged_neutral with floor clamp"),
        v("diag_genetic_weight_var", "diagnostic", "diagnostic", {"genetic_weight_variation": 0.95},
          "Procedural weight prior on trained R83 foundation -> expected unchanged_neutral"),
        v("diag_invalid_fast_bounds", "diagnostic", "diagnostic",
          {"learning.fast_min": 2.0, "learning.fast_max": -2.0},
          "Inverted fast bounds -> expected invalid_construction (never biological death)"),
        v("diag_invalid_zero_lr", "diagnostic", "diagnostic", {"learning.base_learning_rate": 0.0},
          "Zero base_learning_rate violates contract -> expected invalid_construction"),

        # ── 1. Regional allocation (loci 1..3) ──
        v("reg_sensory_min", "regions", "single_locus", {"sensory_lobe_ratio": 0.0}, "Withdraw 16 sensory sites"),
        v("reg_sensory_mid_low", "regions", "single_locus", {"sensory_lobe_ratio": 0.10}, "Withdraw 8 sensory sites"),
        v("reg_sensory_mid_high", "regions", "single_locus", {"sensory_lobe_ratio": 0.615}, "Recruit 8 sensory relays"),
        v("reg_sensory_max", "regions", "single_locus", {"sensory_lobe_ratio": 1.0}, "Recruit 16 sensory relays"),
        v("reg_assoc_min", "regions", "single_locus", {"association_lobe_ratio": 0.0}, "Withdraw 16 association sites"),
        v("reg_assoc_max", "regions", "single_locus", {"association_lobe_ratio": 1.0}, "Recruit 16 association relays"),
        v("reg_wm_min", "regions", "single_locus", {"working_memory_ratio": 0.0}, "Withdraw 16 working-context sites"),
        v("reg_wm_max", "regions", "single_locus", {"working_memory_ratio": 1.0}, "Recruit 16 working-context relays"),

        # ── 2. Connectivity & structural plasticity (loci 4, 71, 72, 80) ──
        v("conn_density_min", "connectivity", "single_locus", {"connectivity_density": 0.0}, "Withdraw 192 recurrent pairs"),
        v("conn_density_mid_low", "connectivity", "single_locus", {"connectivity_density": 0.225}, "Withdraw 96 recurrent pairs"),
        v("conn_density_mid_high", "connectivity", "single_locus", {"connectivity_density": 0.76}, "Add 96 sparse recurrent pairs"),
        v("conn_density_max", "connectivity", "single_locus", {"connectivity_density": 1.0}, "Add 192 sparse recurrent pairs"),
        v("struct_cand_8", "connectivity", "single_locus", {"structural_candidate_budget": 8}, "Narrow structural proposal window"),
        v("struct_cand_128", "connectivity", "single_locus", {"structural_candidate_budget": 128}, "Wide structural proposal window"),
        v("struct_edit_4", "connectivity", "single_locus", {"structural_edit_budget": 4}, "Max structural edits per phase"),
        v("struct_lr_0", "connectivity", "single_locus", {"structural_learning_rate": 0.0}, "Disable structural proposals"),
        v("struct_lr_010", "connectivity", "single_locus", {"structural_learning_rate": 0.10}, "10x structural learning rate"),

        # ── 3. Dendritic branches (locus 70; floor is 512) ──
        v("dend_768", "dendrites", "single_locus", {"dendritic_branch_capacity": 768}, "+256 branches above 512 template"),
        v("dend_1024", "dendrites", "single_locus", {"dendritic_branch_capacity": 1024}, "+512 branches (2x template)"),
        v("dend_2048", "dendrites", "single_locus", {"dendritic_branch_capacity": 2048}, "+1536 branches (4x template)"),
        v("dend_4096", "dendrites", "single_locus", {"dendritic_branch_capacity": 4096}, "+3584 branches (max 4096)"),

        # ── 4. Motor architecture (loci 68, 69, 79, layouts) ──
        v("motor_heads_2", "motor", "single_locus", {"motor_head_count": 2}, "2 factorized V1 channels"),
        v("motor_heads_3", "motor", "single_locus", {"motor_head_count": 3}, "3 factorized V1 channels"),
        v("motor_heads_4", "motor", "single_locus", {"motor_head_count": 4}, "All 4 factorized V1 channels"),
        v("motor_width_1", "motor", "single_locus", {"motor_head_width": 1}, "Minimal motor width (retires 7 sites)"),
        v("motor_width_4", "motor", "single_locus", {"motor_head_width": 4}, "Half motor width"),
        v("motor_width_24", "motor", "single_locus", {"motor_head_width": 24}, "3x wider motor head"),
        v("motor_width_64", "motor", "single_locus", {"motor_head_width": 64}, "8x wider motor head"),
        v("motor_width_224", "motor", "single_locus", {"motor_head_width": 224}, "Max motor width for 1 head (432 extra edges)"),
        v("motor_lr_0", "motor", "single_locus", {"motor_learning_rate": 0.0}, "Freeze motor route plasticity"),
        v("motor_lr_005", "motor", "single_locus", {"motor_learning_rate": 0.05}, "5x motor route plasticity"),
        v("motor_layout_v2_h2", "motor", "single_locus", {"motor_layout": "v2", "motor_head_count": 2},
          "Independent orientation V2 layout with 2 heads"),
        v("motor_layout_v3_h2", "motor", "single_locus", {"motor_layout": "v3", "motor_head_count": 2},
          "Grounded orientation V3 layout with 2 heads"),

        # ── 5. Attention, concepts & gaps (loci 64, 65, 66, 77, 78) ──
        v("attn_cap_2", "attention", "single_locus", {"attention_capacity": 2}, "2 attention foci"),
        v("attn_cap_4", "attention", "single_locus", {"attention_capacity": 4}, "Max 4 attention foci"),
        v("attn_lr_0", "attention", "single_locus", {"attention_learning_rate": 0.0}, "Freeze perceptual route learning"),
        v("attn_lr_005", "attention", "single_locus", {"attention_learning_rate": 0.05}, "5x perceptual route learning"),
        v("concept_lim_2", "attention", "single_locus", {"active_concept_limit": 2}, "Narrow active concept limit"),
        v("concept_lim_32", "attention", "single_locus", {"active_concept_limit": 32}, "Max active concept limit"),
        v("gap_lim_1", "attention", "single_locus", {"active_gap_limit": 1}, "Single active curiosity gap"),
        v("gap_lim_32", "attention", "single_locus", {"active_gap_limit": 32}, "Max 32 active curiosity gaps"),
        v("concept_lr_0", "attention", "single_locus", {"concept_learning_rate": 0.0}, "Freeze association route learning"),
        v("concept_lr_005", "attention", "single_locus", {"concept_learning_rate": 0.05}, "5x association route learning"),

        # ── 6. Episodic memory & recall bound (loci 98, 99) ──
        v("mem_cap_4", "memory", "single_locus", {"episodic_capacity": 4}, "Tiny 4-record episodic bank"),
        v("mem_cap_16", "memory", "single_locus", {"episodic_capacity": 16}, "Small 16-record episodic bank"),
        v("mem_cap_64", "memory", "single_locus", {"episodic_capacity": 64}, "Quarter-size 64-record bank"),
        v("mem_cap_1024", "memory", "single_locus", {"episodic_capacity": 1024}, "4x episodic bank (1024)"),
        v("mem_cap_4096", "memory", "single_locus", {"episodic_capacity": 4096}, "16x episodic bank (4096)"),
        v("mem_bound_0", "memory", "single_locus", {"memory_candidate_bound": 0.0}, "Zero recalled candidate gain"),
        v("mem_bound_0125", "memory", "single_locus", {"memory_candidate_bound": 0.125}, "Quarter recalled gain (0.125)"),
        v("mem_bound_15", "memory", "single_locus", {"memory_candidate_bound": 1.5}, "3x recalled candidate gain (1.5)"),

        # ── 7. Prediction (loci 67, 73) ──
        v("pred_cap_8", "prediction", "single_locus", {"predictor_capacity": 8}, "Minimum 8-dim predictor"),
        v("pred_cap_24", "prediction", "single_locus", {"predictor_capacity": 24}, "Expanded 24-dim predictor"),
        v("pred_cap_32", "prediction", "single_locus", {"predictor_capacity": 32}, "Full 32-dim predictor (29 targets)"),
        v("pred_lr_0", "prediction", "single_locus", {"predictor_learning_rate": 0.0}, "Frozen successor predictor"),
        v("pred_lr_005", "prediction", "single_locus", {"predictor_learning_rate": 0.05}, "5x predictor learning rate"),
        v("pred_lr_020", "prediction", "single_locus", {"predictor_learning_rate": 0.20}, "20x predictor learning rate"),

        # ── 8. Plasticity, learning, sleep & credit receptors (loci 5, 6, 74..76, 81..97, policies) ──
        v("plast_0", "plasticity_learning", "single_locus", {"plasticity": 0.0}, "Disable recurrent plasticity"),
        v("plast_015", "plasticity_learning", "single_locus", {"plasticity": 0.15}, "Low recurrent plasticity"),
        v("plast_100", "plasticity_learning", "single_locus", {"plasticity": 1.0}, "Max recurrent plasticity"),
        v("recep_sens_0", "plasticity_learning", "single_locus", {"receptor_sensitivity": 0.0}, "Min brain receptor sensitivity"),
        v("recep_sens_1", "plasticity_learning", "single_locus", {"receptor_sensitivity": 1.0}, "Max sensitivity (all 20 chem channels)"),
        v("lr_base_0001", "plasticity_learning", "single_locus", {"learning.base_learning_rate": 0.001}, "0.1x base learning rate"),
        v("lr_base_003", "plasticity_learning", "single_locus", {"learning.base_learning_rate": 0.03}, "3x base learning rate"),
        v("lr_base_010", "plasticity_learning", "single_locus", {"learning.base_learning_rate": 0.10}, "10x base learning rate"),
        v("lr_elig_050", "plasticity_learning", "single_locus", {"learning.eligibility_decay": 0.50}, "Short eligibility trace"),
        v("lr_elig_099", "plasticity_learning", "single_locus", {"learning.eligibility_decay": 0.99}, "Long eligibility trace"),
        v("lr_norm_0", "plasticity_learning", "single_locus", {"learning.normalization_rate": 0.0}, "No homeostatic normalization"),
        v("lr_norm_002", "plasticity_learning", "single_locus", {"learning.normalization_rate": 0.02}, "20x homeostatic normalization"),
        v("lr_fast_narrow", "plasticity_learning", "single_locus",
          {"learning.fast_min": -0.25, "learning.fast_max": 0.25}, "Tight fast weight bounds [-0.25, 0.25]"),
        v("lr_fast_wide", "plasticity_learning", "single_locus",
          {"learning.fast_min": -6.0, "learning.fast_max": 6.0}, "Wide fast weight bounds [-6, 6]"),
        v("sleep_trig_030", "plasticity_learning", "single_locus", {"sleep_trigger_threshold": 0.30}, "Early sleep trigger"),
        v("sleep_trig_090", "plasticity_learning", "single_locus", {"sleep_trigger_threshold": 0.90}, "Late sleep trigger"),
        v("sleep_replay_0", "plasticity_learning", "single_locus", {"sleep_replay_rate": 0.0}, "Zero arch sleep replay gain"),
        v("sleep_replay_080", "plasticity_learning", "single_locus", {"sleep_replay_rate": 0.80}, "High arch sleep replay gain"),
        v("sleep_consol_0", "plasticity_learning", "single_locus", {"sleep_consolidation_rate": 0.0}, "Sleep without lifetime transfer"),
        v("sleep_consol_1", "plasticity_learning", "single_locus", {"sleep_consolidation_rate": 1.0}, "2x lifetime consolidation transfer"),
        v("sleep_wlim_05", "plasticity_learning", "single_locus", {"learning.sleep_weight_limit": 0.5}, "Tight lifetime weight clamp 0.5"),
        v("sleep_fdecay_0", "plasticity_learning", "single_locus", {"learning.sleep_fast_decay_rate": 0.0}, "Clear fast weights on sleep"),
        v("sleep_fdecay_095", "plasticity_learning", "single_locus", {"learning.sleep_fast_decay_rate": 0.95}, "Retain 95% fast weights post-sleep"),
        v("credit_signed_conseq", "plasticity_learning", "single_locus",
          {"action_candidate_credit_profile": "SignedConsequences"}, "ActionCandidate-only signed credit"),
        v("decoder_rate_0", "plasticity_learning", "single_locus",
          {"decoder_lifetime_rate_policy": 0.0}, "Freeze ActionCandidate lifetime plasticity"),
        v("credit_pain_0", "plasticity_learning", "single_locus", {"receptor.1": 0.0}, "Ablate pain credit lane"),
        v("credit_homeo_0", "plasticity_learning", "single_locus", {"receptor.2": 0.0}, "Ablate homeostatic improvement lane"),
        v("credit_novelty_15", "plasticity_learning", "single_locus", {"receptor.4": 1.5}, "Boost novelty credit lane"),
        v("credit_social_10", "plasticity_learning", "single_locus", {"receptor.5": 1.0}, "Enable positive social credit lane"),

        # ── 9. Inherited vNext neural circuits (explicitly tagged inherited_wiring) ──
        v("vnext_ungated_dend_atp", "inherited_wiring", "single_locus",
          {"vnext.gated_only_dendritic_atp": False}, "Charge ATP for all dendritic branches (ungated)"),
        v("vnext_ponder_4", "inherited_wiring", "single_locus",
          {"vnext.max_ponder_microsteps": 4}, "Disable adaptive ponder microsteps (fixed 4)"),
        v("vnext_ponder_8", "inherited_wiring", "single_locus",
          {"vnext.max_ponder_microsteps": 8}, "Increase adaptive ponder ceiling to 8"),
        v("vnext_rollout_on", "inherited_wiring", "single_locus",
          {"vnext.consequence_rollout_enabled": True, "vnext.consequence_rollout_gain": 1.0},
          "Enable top-2 consequence rollout (gain 1.0)"),
        v("vnext_kv_off", "inherited_wiring", "single_locus",
          {"vnext.kv_scratchpad_enabled": False}, "Disable 16x16 KV scratchpad"),
        v("vnext_inner_speech_off", "inherited_wiring", "single_locus",
          {"vnext.silent_inner_speech": False}, "Disable silent inner speech"),
        v("vnext_lex_mirror_off", "inherited_wiring", "single_locus",
          {"vnext.lexical_mirror_enabled": False}, "Disable lexical mirror"),

        # ── 10. Targeted multi-locus interactions & compensating pairs ──
        v("int_lr_high_compensated", "interactions", "compensating_pair",
          {"learning.base_learning_rate": 0.10, "learning.normalization_rate": 0.02,
           "learning.fast_min": -0.5, "learning.fast_max": 0.5},
          "Compensating pair: high 10x LR stabilized by 20x normalization + tighter fast bounds"),
        v("int_dend2048_ungated_atp", "interactions", "interaction",
          {"dendritic_branch_capacity": 2048, "vnext.gated_only_dendritic_atp": False},
          "2048 branches WITHOUT gated-only ATP billing (tests ATP exhaustion interaction)"),
        v("int_dend4096_ponder8", "interactions", "interaction",
          {"dendritic_branch_capacity": 4096, "vnext.max_ponder_microsteps": 8},
          "Max 4096 branches + 8 ponder microsteps (high neural compute + ATP demand)"),
        v("int_reg_all_expand", "interactions", "interaction",
          {"sensory_lobe_ratio": 1.0, "association_lobe_ratio": 1.0, "working_memory_ratio": 1.0},
          "Expand all 3 functional lobes simultaneously (+48 reserve relays)"),
        v("int_reg_all_contract", "interactions", "interaction",
          {"sensory_lobe_ratio": 0.0, "association_lobe_ratio": 0.0, "working_memory_ratio": 0.0},
          "Contract all 3 functional lobes simultaneously (-48 native sites)"),
        v("int_reg_expand_low_dens", "interactions", "compensating_pair",
          {"sensory_lobe_ratio": 1.0, "association_lobe_ratio": 1.0, "working_memory_ratio": 1.0,
           "connectivity_density": 0.0},
          "Compensating: +48 regional relays paired with -192 recurrent density"),
        v("int_reg_contract_high_dens", "interactions", "compensating_pair",
          {"sensory_lobe_ratio": 0.0, "association_lobe_ratio": 0.0, "working_memory_ratio": 0.0,
           "connectivity_density": 1.0},
          "Compensating: -48 regional sites paired with +192 recurrent density"),
        v("int_low_dens_high_struct", "interactions", "compensating_pair",
          {"connectivity_density": 0.0, "structural_candidate_budget": 128,
           "structural_edit_budget": 4, "structural_learning_rate": 0.10},
          "Compensating: -192 inherited edges paired with aggressive lifetime structural plasticity"),
        v("int_motor_4h_w56", "interactions", "interaction",
          {"motor_head_count": 4, "motor_head_width": 56},
          "4 motor heads x full 56 planning sites (224 total)"),
        v("int_motor_4h_w224_clamped", "interactions", "clamped_interaction",
          {"motor_head_count": 4, "motor_head_width": 224},
          "4 motor heads requesting width 224 -> clamped to 56 by 224 planning area"),
        v("int_motor_4h_w1", "interactions", "interaction",
          {"motor_head_count": 4, "motor_head_width": 1},
          "4 motor heads with width 1 (retires 28 planning sites)"),
        v("int_sparse_budget_saturated", "interactions", "clamped_interaction",
          {"sensory_lobe_ratio": 1.0, "association_lobe_ratio": 1.0, "working_memory_ratio": 1.0,
           "connectivity_density": 1.0, "motor_head_count": 4, "motor_head_width": 56},
          "All expansions + 4x56 motor -> tests 1024 sparse-edge slot budget"),
        v("int_attn4_mem1024_bound15", "interactions", "interaction",
          {"attention_capacity": 4, "episodic_capacity": 1024, "memory_candidate_bound": 1.5},
          "Amplified attention + large episodic bank + strong recall gain"),
        v("int_attn4_mem4_bound0", "interactions", "interaction",
          {"attention_capacity": 4, "episodic_capacity": 4, "memory_candidate_bound": 0.0},
          "4 attention foci with minimal memory and zero recall gain"),
        v("int_pred32_lr010", "interactions", "interaction",
          {"predictor_capacity": 32, "predictor_learning_rate": 0.10},
          "Full 32-dim predictor + 10x predictor learning rate"),
        v("int_plast1_sleep_consol0", "interactions", "compensating_pair",
          {"plasticity": 1.0, "sleep_consolidation_rate": 0.0, "learning.sleep_fast_decay_rate": 0.0},
          "High waking plasticity reset every sleep (no lifetime consolidation)"),
        v("int_plast1_sleep_high", "interactions", "interaction",
          {"plasticity": 1.0, "sleep_consolidation_rate": 1.0, "sleep_replay_rate": 0.75,
           "learning.sleep_fast_decay_rate": 0.8},
          "High waking plasticity + strong sleep replay and consolidation"),
        v("int_recep1_plast0", "interactions", "compensating_pair",
          {"receptor_sensitivity": 1.0, "plasticity": 0.0},
          "Full 20-channel chemical input without recurrent plasticity"),
        v("int_recep1_lr003", "interactions", "interaction",
          {"receptor_sensitivity": 1.0, "learning.base_learning_rate": 0.03},
          "Full 20-channel chemical input + 3x base learning rate"),
        v("int_cognitive_maximal", "interactions", "interaction",
          {"attention_capacity": 4, "active_concept_limit": 32, "active_gap_limit": 32,
           "predictor_capacity": 32, "episodic_capacity": 2048, "dendritic_branch_capacity": 2048,
           "vnext.max_ponder_microsteps": 8},
          "Simultaneous expansion of attention, concepts, gaps, predictor, memory, dendrites, ponder"),
    ]

    # ── 11. Broad deterministic random multi-locus sampling (2..6 loci) ──
    locus_pool: list[tuple[str, list[Any]]] = [
        ("sensory_lobe_ratio", [0.0, 0.10, 0.65, 1.0]),
        ("association_lobe_ratio", [0.0, 0.13, 0.65, 1.0]),
        ("working_memory_ratio", [0.0, 0.05, 0.56, 1.0]),
        ("connectivity_density", [0.0, 0.22, 0.76, 1.0]),
        ("plasticity", [0.0, 0.20, 0.85, 1.0]),
        ("receptor_sensitivity", [0.0, 0.25, 0.85, 1.0]),
        ("attention_capacity", [2, 3, 4]),
        ("active_concept_limit", [2, 6, 24, 32]),
        ("active_gap_limit", [1, 12, 24, 32]),
        ("predictor_capacity", [8, 24, 32]),
        ("predictor_learning_rate", [0.0, 0.002, 0.05, 0.15]),
        ("motor_head_count", [2, 3, 4]),
        ("motor_head_width", [2, 4, 16, 32, 48]),
        ("dendritic_branch_capacity", [768, 1024, 2048, 4096]),
        ("structural_candidate_budget", [8, 64, 192]),
        ("structural_edit_budget", [2, 3, 4]),
        ("structural_learning_rate", [0.0, 0.05, 0.15]),
        ("sleep_trigger_threshold", [0.35, 0.85]),
        ("sleep_replay_rate", [0.0, 0.60, 0.90]),
        ("sleep_consolidation_rate", [0.0, 0.20, 0.90]),
        ("attention_learning_rate", [0.0, 0.04]),
        ("concept_learning_rate", [0.0, 0.04]),
        ("motor_learning_rate", [0.0, 0.04]),
        ("learning.eligibility_decay", [0.60, 0.85, 0.99]),
        ("learning.base_learning_rate", [0.002, 0.03, 0.08]),
        ("learning.normalization_rate", [0.0, 0.008, 0.03]),
        ("learning.sleep_weight_limit", [0.75, 2.0, 7.0]),
        ("learning.sleep_fast_decay_rate", [0.10, 0.85]),
        ("memory_candidate_bound", [0.0, 0.15, 1.2]),
        ("episodic_capacity", [8, 64, 1024, 4096]),
        ("vnext.max_ponder_microsteps", [4, 8]),
        ("vnext.kv_scratchpad_enabled", [False]),
        ("vnext.consequence_rollout_enabled", [True]),
    ]

    rng = random.Random(random_seed)
    seen_signatures = {json.dumps(x["edits"], sort_keys=True) for x in variants}
    created = 0
    while created < random_count:
        k = rng.choice([2, 3, 4, 5, 6])
        chosen = rng.sample(locus_pool, k)
        edits: dict[str, Any] = {}
        for name, choices in chosen:
            val = rng.choice(choices)
            edits[name] = val
            if name == "vnext.consequence_rollout_enabled" and val is True:
                edits["vnext.consequence_rollout_gain"] = rng.choice([0.5, 1.0, 2.0])
        sig = json.dumps(edits, sort_keys=True)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        created += 1
        variants.append(
            v(f"rand_{created:02d}_k{k}", "random_combo", "random_sampling", edits,
              f"PRNG({random_seed}) random {k}-locus architecture combination")
        )

    return variants


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--random-count", type=int, default=30)
    p.add_argument("--random-seed", type=int, default=20261222)
    args = p.parse_args()
    catalog = build_catalog(random_count=args.random_count, random_seed=args.random_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(catalog)} variants to {args.out}")


if __name__ == "__main__":
    main()
