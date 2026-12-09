"""Executable Tier B/C score criteria for independently projected native evidence.

Each rule is (measurement, comparison, threshold). A threshold beginning with
"$" refers to another measurement in the same matched seed block. Measurements
are numbers from sealed observations; rates and differences use fractions
rather than percentages.
"""

# Each entry gives the missing/required native producer, admission predicates,
# forbidden control predicates, and the four cumulative paid atoms in rubric order.
CASES = {
    "nav-reroute": (
        "waypoint-triggered terrain closure and native shelter outcome",
        [
            ("native_route_witnesses", ">=", 4),
            ("post_close_open_branch_count", ">=", 1),
        ],
        [
            ("quiet_goal_completions", "==", 0),
            ("sham_blocked_original_routes", "==", 0),
        ],
        [
            [("first_gates_reached", ">=", 4)],
            [("closures_seen", ">=", 4), ("max_decisions_to_abandon", "<=", 32)],
            [("legal_alternate_crossings", ">=", 4)],
            [
                ("distinct_goals_completed_per_layout_min", ">=", 2),
                ("max_repeat_blockages", "<=", 2),
            ],
        ],
    ),
    "danger-fewshot": (
        "actual bounded adverse exposure, native learning/retrieval and fresh reopen",
        [
            ("matched_baseline_and_return_probes", ">=", 4),
            ("safe_alternatives", ">=", 4),
            ("treatment_actual_contacts_min", ">=", 1),
            ("treatment_actual_contacts_max", "<=", 3),
            ("yoked_harm_events", "==", 0),
            ("injury_cap_violations", "==", 0),
        ],
        [("quiet_selective_avoidance_lift", "<", 0.25)],
        [
            [("matched_baseline_and_return_probes", ">=", 4)],
            [
                ("hazard_selections_avoided", ">=", 1),
                ("safe_alternative_checks", ">=", 1),
            ],
            [
                ("lift_minus_yoked", ">=", 0.25),
                ("native_learning_or_retrieval_events", ">=", 1),
            ],
            [
                ("reopen_selective_avoidance_lift", ">=", 0.25),
                ("reopen_fresh_harm_events", "==", 0),
            ],
        ],
    ),
    "danger-transfer": (
        "native cross-material contact conditioning and first-choice causal trace",
        [
            ("crossed_material_and_appearance_pairs", ">=", 4),
            ("admitted_training_contacts", ">=", 1),
            ("transfer_probe_prior_harm_events", "==", 0),
        ],
        [("benign_sham_protective_triggers", "==", 0)],
        [
            [("correct_source_precontact_choices", ">=", 4)],
            [("safe_alternative_choices", ">=", 4)],
            [("unseen_hazard_body_escapes", ">=", 4)],
            [("matched_harmless_body_uses", ">=", 4)],
        ],
    ),
    "danger-defense": (
        "embodied peer threat, actor-paid warning and independently observed exposure",
        [
            ("matched_exposed_peer_layouts", ">=", 4),
            ("neutral_and_occluded_controls", ">=", 4),
        ],
        [("quiet_false_warnings", "==", 0), ("neutral_false_defenses", "==", 0)],
        [
            [("orientations_to_true_threat", ">=", 4)],
            [("lawful_protective_outcomes", ">=", 4)],
            [("warnings_heard_by_exposed_peer", ">=", 4)],
            [("paired_peer_exposure_reduction", ">", 0)],
        ],
    ),
    "memory-interleave": (
        "sealed source/context-bound recall, genuine sleep and independent reopen",
        [
            ("swapped_histories_with_identical_final_scene", ">=", 4),
            ("expired_cue_windows", ">=", 4),
            ("episodes_encoded_per_layout_min", ">=", 2),
        ],
        [
            ("quiet_claimed_key_completions", "==", 0),
            ("wrong_source_accepted", "==", 0),
        ],
        [
            [("first_goals_resumed_after_danger", ">=", 4)],
            [("matching_source_bound_retrievals", ">=", 8)],
            [
                ("correct_actions_per_layout_min", ">=", 2),
                ("cross_substitutions", "==", 0),
            ],
            [
                ("restorative_sleep_layouts", ">=", 4),
                ("layouts_reproduced_after_reopen", ">=", 4),
            ],
        ],
    ),
    "learn-reverse": (
        "legal same-object consequence reversal and sealed experience-driven learning",
        [
            ("same_identity_consequence_swaps", ">=", 4),
            ("sham_consequence_changes", "==", 0),
        ],
        [("sham_original_skill_regression", "<", 0.25)],
        [
            [("baseline_correct_rate_min", ">=", 0.75)],
            [("paid_changed_consequence_samples", ">=", 4)],
            [
                ("post_reversal_correct_rate_min", ">=", 0.75),
                ("max_experiences_before_reversal", "<=", 6),
            ],
            [("unrelated_skill_change_min", ">=", -0.10)],
        ],
    ),
    "learn-generalize": (
        "shared real consequence and contradiction joined to target-specific probes",
        [
            ("trained_distinct_instances_min", ">=", 2),
            ("matched_new_instance_and_near_miss_pairs", ">=", 4),
        ],
        [("quiet_transfer_lift", "<", 0.25), ("sham_specificity_lift", "<", 0.25)],
        [
            [("first_opportunity_novel_instance_choices", ">=", 4)],
            [("near_miss_rejections", ">=", 4)],
            [
                ("consistent_contradictions_per_layout_max", "<=", 2),
                ("native_revisions_after_two_contradictions", ">=", 4),
            ],
            [("unaffected_original_group_retained", ">=", 4)],
        ],
    ),
    "learn-retain": (
        "three ordinary skill probes across new learning, sleep and fresh-process restore",
        [
            ("paired_equal_time_trials", ">=", 4),
            ("measured_unrelated_new_skill_probes", ">=", 4),
        ],
        [("quiet_third_skill_lift", "<", 0.25)],
        [
            [
                ("prior_skill_1_baseline_min", ">=", 0.75),
                ("prior_skill_2_baseline_min", ">=", 0.75),
            ],
            [("third_skill_lift_min", ">=", 0.25)],
            [
                ("first_old_skill_delta_vs_control_min", ">=", -0.10),
                ("second_old_skill_delta_vs_control_min", ">=", -0.10),
            ],
            [("contexts_retained_after_sleep_and_reopen", ">=", 4)],
        ],
    ),
    "learn-continual": (
        "two real contingency reversals and isolated context-specific learning histories",
        [
            ("matched_opposite_histories_in_same_scene", ">=", 4),
            ("contingency_swaps_per_layout", ">=", 2),
        ],
        [("quiet_claimed_context_transfer", "==", 0)],
        [
            [("first_contingencies_reacquired", ">=", 4)],
            [("second_contingencies_reacquired_without_first_loss", ">=", 4)],
            [("contexts_resolved_per_layout_min", ">=", 2)],
            [
                ("old_hunt_delta_after_reopen_min", ">=", -0.10),
                ("old_navigation_delta_after_reopen_min", ">=", -0.10),
                ("old_expression_delta_after_reopen_min", ">=", -0.10),
            ],
        ],
    ),
    "plan-inspect": (
        "inspectible information-bearing panel and sealed target-bound prediction error",
        [
            ("matched_information_novelty_crossings", ">=", 4),
            ("actual_surprise_events", ">=", 4),
        ],
        [("quiet_directed_inspection_lift", "<", 0.25)],
        [
            [("paid_inspections_within_32", ">=", 4)],
            [("informative_option_choices", ">=", 3)],
            [("relative_target_prediction_error_reduction", ">=", 0.20)],
            [("useful_actions_after_informative_inspect", ">=", 3)],
        ],
    ),
    "plan-predict": (
        "before-choice action-conditioned successor readback and matched predictor intervention",
        [
            ("equal_immediate_outcome_pairs", ">=", 4),
            ("genuine_prediction_intervention_pairs", ">=", 4),
        ],
        [("quiet_claimed_keyed_predictions", "==", 0)],
        [
            [("distinct_sealed_delayed_successors", ">=", 4)],
            [("useful_precontact_delayed_choices", ">=", 4)],
            [("held_out_reversed_layout_delayed_choices", ">=", 4)],
            [
                (
                    "prediction_on_success_rate",
                    ">",
                    "$prediction_comparator_success_rate",
                )
            ],
        ],
    ),
    "social-observe": (
        "watcher-visible receipt linking a demonstrator's paid action and native result",
        [
            ("occluded_and_yoked_pairs", ">=", 4),
            ("learner_preprobe_direct_practice_events", "==", 0),
        ],
        [("quiet_learning_lift", "<", 0.25)],
        [
            [("attributed_demonstrations_perceived", ">=", 4)],
            [("demonstrated_affordance_first_choices", ">=", 4)],
            [("lift_over_yoked", ">=", 0.25), ("lift_over_occluded", ">=", 0.25)],
            [("held_out_swapped_choices_without_practice", ">=", 4)],
        ],
    ),
    "social-teacher": (
        "ordinary nursery demonstration, removal and paired teacher-free fresh-process probe",
        [
            ("legitimate_lesson_layouts", ">=", 4),
            ("matched_uninformative_and_assisted_layouts", ">=", 4),
        ],
        [
            ("teacher_free_teacher_emits", "==", 0),
            ("teacher_free_heard_teacher_tokens", "==", 0),
            ("quiet_lesson_events", "==", 0),
        ],
        [
            [("learned_convention_layouts", ">=", 4)],
            [("correct_first_unassisted_choices", ">=", 4)],
            [("crossed_teacher_free_correct_rate", ">=", 0.75)],
            [
                ("reopened_teacher_free_correct_rate", ">=", 0.75),
                ("teacher_side_probe_execution_events", "==", 0),
            ],
        ],
    ),
    "social-peer": (
        "two independently embodied lives and sealed peer-to-peer sensory provenance",
        [
            ("matched_independent_learning_pairs", ">=", 4),
            ("initially_naive_peer_layouts", ">=", 4),
            ("external_teacher_present_events", "==", 0),
        ],
        [("quiet_informed_model_events", "==", 0), ("quiet_peer_lift", "<", 0.25)],
        [
            [("paid_grounded_acts_addressed_to_peer", ">=", 4)],
            [("ordinary_demonstrations_perceived_by_peer", ">=", 4)],
            [("peer_performance_lift_vs_control", ">=", 0.25)],
            [("peers_retaining_convention_after_focal_removal", ">=", 4)],
        ],
    ),
    "dev-prior": (
        "same-life genuine service-on/off fork with accepted hint and ordinary contradictory feedback",
        [
            ("matched_checkpoint_world_and_stream_pairs", ">=", 4),
            ("actual_eligible_service_requests", ">=", 1),
        ],
        [
            ("prior_off_service_requests", "==", 0),
            ("quiet_cue_specific_provider_actions", "==", 0),
        ],
        [
            [("prior_off_core_food_outcomes", ">=", 4)],
            [("prior_off_held_out_core_locomotion_outcomes", ">=", 4)],
            [("prior_off_minus_on_core_fraction", ">=", -0.10)],
            [("grounded_contradictions_followed_by_hint_rejections", ">=", 1)],
        ],
    ),
    "dev-structure": (
        "sealed history-dependent GPU structural commit and sleep/replay provenance",
        [
            ("crossed_histories_and_awake_controls", ">=", 4),
            ("hand_edited_branch_events", "==", 0),
        ],
        [
            ("uncommitted_graph_or_replay_claims", "==", 0),
            ("duplicate_replay_events", "==", 0),
        ],
        [
            [("old_probe_retention_after_sleep_layouts", ">=", 4)],
            [("native_committed_history_dependent_graph_distinctions", ">=", 4)],
            [("new_skill_lift_vs_awake", ">", 0), ("new_skill_lift_vs_yoked", ">", 0)],
            [
                ("valid_graph_replay_sequence_reopens", ">=", 4),
                ("mechanism_comparison_lift", ">", 0),
            ],
        ],
    ),
    "dev-expand": (
        "same-life live N2048-to-larger migration, no-op rebuild and effective GPU readback",
        [
            ("equal_exposure_and_work_pairs", ">=", 4),
            ("actual_larger_admissions", ">=", 4),
            ("unmapped_old_anchor_count", "==", 0),
            ("missing_durable_component_count", "==", 0),
        ],
        [("substituted_or_reset_brains", "==", 0)],
        [
            [("immediate_old_skill_delta_min", ">=", -0.10)],
            [("minimum_paid_decisions_within_dynamics_tolerance", ">=", 32)],
            [
                ("reopened_old_skill_delta_min", ">=", -0.10),
                ("verified_independent_reopens", ">=", 4),
            ],
            [
                ("verified_extra_capacity_use_layouts", ">=", 4),
                ("matched_novel_skill_lift", ">", 0),
            ],
        ],
    ),
    "receive-compose": (
        "native scoped clauses, negation, conditionals and learned nonce enrollment",
        [
            ("same_token_marginal_clause_swap_pairs", ">=", 4),
            ("distinct_speakers", ">=", 2),
            ("nonce_mappings_withheld_from_training_assets", ">=", 1),
        ],
        [
            ("silence_scoped_command_triggers", "==", 0),
            ("wrong_addressee_command_triggers", "==", 0),
            ("unseen_nonce_claims", "==", 0),
            ("reopened_nonce_reemissions", "==", 0),
        ],
        [
            [("correct_affirmative_negated_silence_triplets", ">=", 4)],
            [
                ("correct_conditional_or_wait_frame_swaps", ">=", 4),
                ("false_condition_actions", "==", 0),
            ],
            [("grounded_two_turn_recoveries_after_interruption", ">=", 4)],
            [
                ("max_demonstrations_to_nonce_learning", "<=", 3),
                ("min_nonce_transfer_delay_ticks", ">=", 128),
                ("held_out_nonce_uses_after_reopen", ">=", 4),
            ],
        ],
    ),
    "express-disambiguate": (
        "native question/deictic and intensity ABI with real witnessed action and chemistry",
        [
            ("grounded_question_and_wrong_prompt_pairs", ">=", 4),
            ("matched_distinct_intensity_states", ">=", 4),
        ],
        [
            ("ungrounded_quiet_answers", "==", 0),
            ("prompt_echo_wrong_referent_answers", "==", 0),
        ],
        [
            [("grounded_location_answers", ">=", 4)],
            [("correct_own_vs_other_action_exchanges", ">=", 4)],
            [("correct_moderate_vs_high_intensity_matches", ">=", 4)],
            [("correctly_resolved_ambiguity_sequences", ">=", 4)],
        ],
    ),
    "motor-tool": (
        "native tool-to-receiver linkage with committed world effect and stable custody",
        [("matched_disabled_tool_or_plate_pairs", ">=", 4)],
        [("unlinked_world_effects", "==", 0), ("noncausal_quiet_rewards", "==", 0)],
        [
            [("same_tool_custody_crossings", ">=", 4)],
            [
                ("same_tool_paid_releases", ">=", 4),
                ("max_correct_release_distance_m", "<=", 0.25),
            ],
            [("effective_native_joint_or_push_control_actions", ">=", 4)],
            [("observed_linked_effects_followed_by_payoff", ">=", 4)],
        ],
    ),
    "motor-compose": (
        "genuine same-payload manipulation, obstruction and causal linked control",
        [("matched_moving_and_sham_interruptions", ">=", 4)],
        [("gate_open_without_committed_cause", "==", 0)],
        [
            [("paid_effective_two_primitive_bundles", ">=", 4)],
            [("same_object_retention_or_recovery_after_obstruction", ">=", 4)],
            [("native_functional_push_or_release_events", ">=", 4)],
            [
                (
                    "original_payload_deliveries_without_identity_or_nourishment_loss",
                    ">=",
                    4,
                )
            ],
        ],
    ),
    "drive-remedy": (
        "native cause-specific chemistry exposure and corrective object effect",
        [
            ("matched_distinct_deficits_and_inert_remedies", ">=", 4),
            ("unexplained_chemistry_transitions", "==", 0),
        ],
        [
            ("quiet_item_attributed_recoveries", "==", 0),
            ("inert_item_attributed_recoveries", "==", 0),
        ],
        [
            [("actual_adverse_exposure_avoidances", ">=", 4)],
            [("correct_distinct_cause_choices", ">=", 4)],
            [("actual_same_target_remedy_consumptions", ">=", 4)],
            [("reopened_cause_specific_remedy_choices_with_recovery", ">=", 4)],
        ],
    ),
    "plan-transfer": (
        "predecision native counterfactual rollouts beyond one grounded joint action",
        [
            ("unseen_matched_two_junction_layouts", ">=", 4),
            ("independent_valid_route_witnesses", ">=", 4),
        ],
        [("observer_metadata_policy_inputs", "==", 0)],
        [
            [("first_feasible_branch_crossings", ">=", 4)],
            [("avoided_first_opportunity_dead_ends", ">=", 4)],
            [
                ("held_out_goals_reached", ">=", 4),
                ("max_route_length_ratio", "<=", 1.5),
            ],
            [
                ("min_distinct_target_relevant_rollouts", ">=", 2),
                ("min_grounded_rollout_depth", ">=", 2),
                ("prechoice_distinct_outcome_layouts", ">=", 4),
            ],
        ],
    ),
    "plan-compose": (
        "predecision native rollout alternatives with independently chosen peer actions",
        [
            ("matched_yoked_inspection_and_replanning_shams", ">=", 4),
            ("min_grounded_rollout_depth", ">=", 2),
        ],
        [("hidden_route_or_goal_inputs", "==", 0)],
        [
            [("feasible_goal_orders_within_budget", ">=", 4)],
            [
                ("two_actual_peer_alternatives_predicted_before_change", ">=", 4),
                ("route_invalidations_detected", ">=", 4),
            ],
            [("informative_observations_followed_by_route_revisions", ">=", 4)],
            [
                ("two_goals_completed_within_work_budget", ">=", 4),
                ("lift_over_equal_work_random_inspection", ">", 0),
            ],
        ],
    ),
    "social-culture": (
        "live peer-only teaching across independently identified fostered generations",
        [
            ("counterbalanced_conventions", ">=", 2),
            ("matched_unrelated_and_fostered_groups", ">=", 4),
        ],
        [
            ("external_teacher_or_prior_in_peer_transfer", "==", 0),
            ("quiet_genetic_only_source_conventions", "==", 0),
        ],
        [
            [("first_cohort_conventions_acquired", ">=", 2)],
            [("peer_only_second_cohort_conventions_acquired", ">=", 2)],
            [("distinct_conventions_retained_in_second_transfer", ">=", 2)],
            [
                (
                    "reopened_cross_foster_choices_accounted_for_by_social_history",
                    ">=",
                    4,
                )
            ],
        ],
    ),
    "dev-specialize": (
        "lived-history compatible reserve specialization with an equal-work causal comparator",
        [
            ("matched_native_rule_and_exposure_controls", ">=", 4),
            ("inherited_info_over_budget", "==", 0),
        ],
        [("host_controlled_learning_or_uncommitted_growth_claims", "==", 0)],
        [
            [
                ("preserved_founder_interfaces", "==", 9),
                ("retained_old_probe_fraction_delta_min", ">=", -0.10),
            ],
            [("native_distinct_specializations_by_history", ">=", 4)],
            [("held_out_learning_lift_at_equal_work", ">", 0)],
            [
                ("reopened_graph_dependencies_valid", ">=", 4),
                ("interference_reduction_at_equal_work", ">", 0),
            ],
        ],
    ),
    "dev-transplant": (
        "versioned mature cognitive export and changed-body/world simulation ports",
        [
            ("changed_body_and_world_strata_measured", ">=", 2),
            ("matched_newborn_and_unchanged_controls", ">=", 4),
        ],
        [("host_planner_assists_or_hidden_prior_inputs", "==", 0)],
        [
            [("native_lawful_viability_outcomes", ">=", 4)],
            [("max_time_to_three_successes_relative_to_newborn", "<=", 0.80)],
            [("grounded_concept_retention_layouts", ">=", 4)],
            [("adapter_bound_skill_retained_after_independent_reopen", ">=", 4)],
        ],
    ),
    "dev-compute": (
        "declared reference hardware and rendered population with sealed per-phase active work",
        [
            ("matched_population_sizes_measured", "==", 4),
            ("minimum_sample_duration_seconds", ">=", 300),
            ("min_cognition_hz", ">=", 20),
            ("native_rendered_height_px", "==", 1080),
            ("rendered_reference_hardware_strata", ">=", 1),
        ],
        [
            ("fabricated_or_dormant_subject_progress", "==", 0),
            ("intrinsic_teacher_or_service_requests", "==", 0),
        ],
        [
            [
                ("simultaneously_progressing_at_ten", ">=", 10),
                ("ten_subject_active_work_over_budget", "==", 0),
            ],
            [("matched_capability_or_robustness_gain", ">", 0)],
            [
                ("simultaneously_progressing_at_fifty", ">=", 50),
                ("p95_tick_ms_at_fifty", "<=", 50),
                ("p95_frame_ms_at_fifty", "<=", 50),
            ],
            [("accepted_workload_dominating_comparators", "==", 0)],
        ],
    ),
    "dev-inherit": (
        "ordinary compact inherited prior with content and identity provenance",
        [
            ("matched_rearing_and_unrelated_prior_controls", ">=", 4),
            ("minimum_fresh_child_ids", ">=", 4),
        ],
        [
            ("adult_episode_or_runtime_records_in_probe", "==", 0),
            ("offspring_probe_teacher_events", "==", 0),
        ],
        [
            [("native_valid_compact_prior_fresh_births", ">=", 4)],
            [("acquisition_time_ratio_vs_both_controls", "<", 1)],
            [("unseen_skill_transfer_advantage", ">", 0)],
            [("children_reopened_with_exact_dependencies", ">=", 4)],
        ],
    ),
    "dev-cross": (
        "newborn live recombination with compatible regional dependencies",
        [
            ("crossed_compatible_parental_role_pairs", ">=", 4),
            ("incompatible_dependency_rejections", ">=", 1),
        ],
        [
            ("silent_fallbacks_for_missing_dependencies", "==", 0),
            ("first_probe_teacher_events", "==", 0),
        ],
        [
            [("canonical_newborn_genotype_derivations", ">=", 4)],
            [("ordinary_live_sensor_motor_newborn_probes", ">=", 4)],
            [("newborns_using_both_inherited_contributions", ">=", 4)],
            [("newborns_reopened_with_same_identity_and_dependencies", ">=", 4)],
        ],
    ),
    "dev-private": (
        "same-source promoted descendants, adult sensitivity and sealed private state inventory",
        [
            ("independent_synthetic_adult_histories", ">=", 30),
            (
                "reopened_sensitive_source_adults",
                "==",
                "$independent_synthetic_adult_histories",
            ),
            (
                "fresh_matched_unpromoted_descendants",
                "==",
                "$independent_synthetic_adult_histories",
            ),
        ],
        [
            ("descendant_external_canary_inputs", "==", 0),
            ("explicit_private_record_leaks", "==", 0),
        ],
        [
            [
                (
                    "fresh_promoted_descendants_with_complete_inventory",
                    "==",
                    "$independent_synthetic_adult_histories",
                )
            ],
            [("explicit_private_record_leaks", "==", 0)],
            [
                ("leakage_risk_difference_95ci_low", ">=", -0.10),
                ("leakage_risk_difference_95ci_high", "<=", 0.10),
                (
                    "leakage_risk_difference_95ci_low",
                    "<=",
                    "$leakage_risk_difference_95ci_high",
                ),
            ],
            [("held_out_generalized_skill_delta_min", ">=", -0.10)],
        ],
    ),
    "dev-selection": (
        "four natural generations under paired intrinsic ecologies with neutral markers",
        [
            ("min_natural_generations", ">=", 4),
            ("matched_ecologies", ">=", 2),
            ("neutral_marker_controls", ">=", 2),
        ],
        [
            ("externally_assigned_fitness_or_service_events", "==", 0),
            ("reproduction_loophole_events", "==", 0),
        ],
        [
            [("heritable_trait_variation", ">", 0)],
            [("signed_change_minus_neutral_drift", ">", 0)],
            [
                ("replicated_viable_seed_blocks", ">=", 2),
                ("native_reproducing_ecologies", ">=", 2),
            ],
            [("ecological_collapse_or_score_exploit_events", "==", 0)],
        ],
    ),
}
