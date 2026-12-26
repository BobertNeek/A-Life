//! Accounting and structured presentation for runtime performance metrics.
//!
//! End-to-end host wall timings (`*_wall_ns`) and summed per-organism/per-branch
//! task durations (`*_task_ns`) are kept strictly separate so parallel worker
//! overlap never double-counts or saturates wall-time residuals.

use super::GpuLivePerformanceMetrics;

impl GpuLivePerformanceMetrics {
    /// Sum of mutually disjoint top-level end-to-end host wall stages inside `tick_wall_ns`.
    pub const fn measured_top_level_tick_wall_ns(&self) -> u64 {
        self.sleep_journal_worker_poll_wall_ns
            .saturating_add(self.exact_checkpoint_poll_wall_ns)
            .saturating_add(self.rollback_clone_wall_ns)
            .saturating_add(self.tick_preamble_wall_ns)
            .saturating_add(self.perception_sleep_preparation_wall_ns)
            .saturating_add(self.sleep_promotion_wall_ns)
            .saturating_add(self.neural_input_rows_wall_ns)
            .saturating_add(self.neural_input_batch_validation_wall_ns)
            .saturating_add(self.inference_transaction_wall_ns)
            .saturating_add(self.selection_prepare_wall_ns)
            .saturating_add(self.seal_world_body_biochemistry_wall_ns)
            .saturating_add(self.sealed_commit_total_wall_ns)
            .saturating_add(self.world_authority_advance_wall_ns)
            .saturating_add(self.resident_synchronize_wall_ns)
            .saturating_add(self.passive_observation_wall_ns)
            .saturating_add(self.population_reconcile_wall_ns)
            .saturating_add(self.sleep_persistence_wall_ns)
    }

    /// Uninstrumented residual host wall nanoseconds inside `tick_wall_ns`.
    pub const fn tick_residual_wall_ns(&self) -> u64 {
        self.tick_wall_ns.saturating_sub(self.measured_top_level_tick_wall_ns())
    }

    /// Sum of mutually disjoint end-to-end host wall substages inside
    /// `perception_sleep_preparation_wall_ns`. Excludes summed parallel task times.
    pub const fn measured_preparation_wall_ns(&self) -> u64 {
        self.preparation_sleep_eligibility_replay_wall_ns
            .saturating_add(self.preparation_checkpoint_publication_wall_ns)
            .saturating_add(self.preparation_grounded_perception_wall_ns)
            .saturating_add(self.preparation_cpu_wall_ns)
    }

    /// Uninstrumented residual host wall nanoseconds inside `perception_sleep_preparation_wall_ns`.
    pub const fn preparation_residual_wall_ns(&self) -> u64 {
        self.perception_sleep_preparation_wall_ns.saturating_sub(self.measured_preparation_wall_ns())
    }

    /// Serial sleep-scheduler overhead inside `preparation_sleep_eligibility_replay_wall_ns`.
    pub const fn sleep_scheduler_other_wall_ns(&self) -> u64 {
        self.preparation_sleep_eligibility_replay_wall_ns.saturating_sub(
            self.preparation_sleep_phase_data_wall_ns
                .saturating_add(self.preparation_sleep_replay_progress_wall_ns)
                .saturating_add(self.preparation_sleep_consolidation_wall_ns),
        )
    }

    /// Sum of mutually disjoint per-organism grounded-perception task substages.
    pub const fn grounded_perception_substage_task_sum_ns(&self) -> u64 {
        self.perception_visibility_task_ns
            .saturating_add(self.candidate_enumeration_task_ns)
            .saturating_add(self.perception_terrain_vision_task_ns)
    }

    /// Sum of mutually disjoint per-organism CPU-preparation task substages.
    pub const fn cpu_preparation_substage_task_sum_ns(&self) -> u64 {
        self.preparation_episodic_retrieval_task_ns
            .saturating_add(self.preparation_attention_context_task_ns)
            .saturating_add(self.preparation_topology_concept_task_ns)
            .saturating_add(self.preparation_gpu_upload_task_ns)
    }

    /// Sum of per-organism leaf tasks included in `preparation_episodic_retrieval_task_ns`.
    pub const fn episodic_retrieval_leaf_task_sum_ns(&self) -> u64 {
        self.preparation_baseline_recall_task_ns
            .saturating_add(self.preparation_baseline_context_task_ns)
            .saturating_add(self.preparation_baseline_attention_evidence_task_ns)
    }

    /// Sum of per-organism leaf tasks included in `preparation_topology_concept_task_ns`.
    pub const fn topology_concept_leaf_task_sum_ns(&self) -> u64 {
        self.preparation_routed_recall_task_ns
            .saturating_add(self.preparation_routed_context_task_ns)
            .saturating_add(self.preparation_cognitive_projection_task_ns)
            .saturating_add(self.preparation_routed_finalize_task_ns)
            .saturating_add(self.preparation_routed_validate_task_ns)
    }

    /// Portion of sidecar wall time that did not execute overlapped inside `learning_transaction_wall_ns`.
    pub const fn non_overlapped_sidecar_wall_ns(&self) -> u64 {
        self.sidecar_memory_wall_ns
            .saturating_add(self.sidecar_topology_wall_ns)
            .saturating_sub(self.sidecar_overlapped_with_learning_wall_ns)
    }

    /// Returns true when every clock-measured timing field (`*_wall_ns`, `*_task_ns`, `*_wait_ns`) is zero.
    pub const fn all_timing_fields_zero(&self) -> bool {
        self.tick_wall_ns == 0
            && self.tick_preamble_wall_ns == 0
            && self.rollback_clone_wall_ns == 0
            && self.rollback_world_clone_task_ns == 0
            && self.rollback_residents_clone_task_ns == 0
            && self.exact_checkpoint_poll_wall_ns == 0
            && self.exact_checkpoint_transaction_wall_ns == 0
            && self.perception_sleep_preparation_wall_ns == 0
            && self.preparation_sleep_eligibility_replay_wall_ns == 0
            && self.preparation_sleep_phase_data_wall_ns == 0
            && self.preparation_sleep_replay_progress_wall_ns == 0
            && self.preparation_sleep_consolidation_wall_ns == 0
            && self.perception_index_wall_ns == 0
            && self.perception_visibility_task_ns == 0
            && self.candidate_enumeration_task_ns == 0
            && self.perception_terrain_vision_task_ns == 0
            && self.preparation_grounded_perception_wall_ns == 0
            && self.preparation_cpu_wall_ns == 0
            && self.preparation_episodic_retrieval_task_ns == 0
            && self.preparation_baseline_recall_task_ns == 0
            && self.preparation_baseline_context_task_ns == 0
            && self.preparation_baseline_attention_evidence_task_ns == 0
            && self.preparation_routed_recall_task_ns == 0
            && self.preparation_routed_context_task_ns == 0
            && self.preparation_cognitive_projection_task_ns == 0
            && self.preparation_routed_finalize_task_ns == 0
            && self.preparation_routed_validate_task_ns == 0
            && self.preparation_attention_context_task_ns == 0
            && self.preparation_topology_concept_task_ns == 0
            && self.preparation_gpu_upload_task_ns == 0
            && self.preparation_checkpoint_publication_wall_ns == 0
            && self.sleep_promotion_wall_ns == 0
            && self.inference_transaction_wall_ns == 0
            && self.neural_input_rows_wall_ns == 0
            && self.neural_input_batch_validation_wall_ns == 0
            && self.learning_transaction_wall_ns == 0
            && self.selection_prepare_wall_ns == 0
            && self.seal_world_body_biochemistry_wall_ns == 0
            && self.sealed_commit_total_wall_ns == 0
            && self.sidecar_memory_wall_ns == 0
            && self.sidecar_topology_wall_ns == 0
            && self.sidecar_overlapped_with_learning_wall_ns == 0
            && self.sidecar_topology_observe_wall_ns == 0
            && self.sidecar_topology_lifecycle_wall_ns == 0
            && self.cognitive_authority_seal_wall_ns == 0
            && self.ordinary_snapshot_poll_wait_ns == 0
            && self.ordinary_snapshot_map_receive_wait_ns == 0
            && self.ordinary_snapshot_wall_ns == 0
            && self.state_reference_hash_wall_ns == 0
            && self.world_authority_advance_wall_ns == 0
            && self.world_ecology_wall_ns == 0
            && self.resident_synchronize_wall_ns == 0
            && self.passive_observation_wall_ns == 0
            && self.population_reconcile_wall_ns == 0
            && self.sleep_persistence_wall_ns == 0
            && self.sleep_journal_current_load_validation_wall_ns == 0
            && self.sleep_journal_merge_wall_ns == 0
            && self.sleep_journal_sort_wall_ns == 0
            && self.sleep_journal_build_validation_wall_ns == 0
            && self.sleep_journal_input_validation_wall_ns == 0
            && self.sleep_journal_cas_lock_wait_wall_ns == 0
            && self.sleep_journal_cas_base_reload_wall_ns == 0
            && self.sleep_journal_save_encode_wall_ns == 0
            && self.sleep_journal_save_artifact_write_wall_ns == 0
            && self.sleep_journal_encode_wall_ns == 0
            && self.sleep_journal_artifact_write_wall_ns == 0
            && self.sleep_journal_pointer_build_validation_wall_ns == 0
            && self.sleep_journal_prepared_reload_validation_wall_ns == 0
            && self.sleep_journal_manifest_encode_wall_ns == 0
            && self.sleep_journal_manifest_write_wall_ns == 0
            && self.sleep_journal_manifest_reload_validation_wall_ns == 0
            && self.sleep_journal_final_reload_validation_wall_ns == 0
            && self.sleep_journal_outer_manifest_reload_validation_wall_ns == 0
            && self.sleep_journal_outer_reload_validation_wall_ns == 0
            && self.sleep_journal_worker_poll_wall_ns == 0
            && self.sleep_journal_worker_wall_ns == 0
            && self.sleep_journal_update_thread_enqueue_wall_ns == 0
            && self.sleep_checkpoint_capture_wall_ns == 0
            && self.sleep_checkpoint_readback_poll_wait_ns == 0
            && self.sleep_checkpoint_readback_map_receive_wait_ns == 0
            && self.sleep_checkpoint_publish_wall_ns == 0
            && self.sleep_promotion_publish_wall_ns == 0
            && self.checkpoint_capture_wall_ns == 0
            && self.checkpoint_snapshot_poll_wait_ns == 0
            && self.checkpoint_snapshot_map_receive_wait_ns == 0
    }

    /// Structured top-level wall-time decomposition of `tick_wall_ns` with nested stages separated.
    pub fn internal_tick_stages_json(&self) -> serde_json::Value {
        serde_json::json!({
            "accounting": "end_to_end_host_wall_ns; top-level stages are mutually disjoint children of runtime_tick_wall_ns; nested children are reported separately under nested_stages",
            "sleep_journal_worker_poll_ns": self.sleep_journal_worker_poll_wall_ns,
            "exact_checkpoint_poll_ns": self.exact_checkpoint_poll_wall_ns,
            "rollback_clone_ns": self.rollback_clone_wall_ns,
            "tick_preamble_ns": self.tick_preamble_wall_ns,
            "perception_sleep_preparation_ns": self.perception_sleep_preparation_wall_ns,
            "sleep_promotion_ns": self.sleep_promotion_wall_ns,
            "neural_input_rows_ns": self.neural_input_rows_wall_ns,
            "neural_input_batch_validation_ns": self.neural_input_batch_validation_wall_ns,
            "inference_transaction_ns": self.inference_transaction_wall_ns,
            "selection_prepare_ns": self.selection_prepare_wall_ns,
            "seal_world_body_biochemistry_ns": self.seal_world_body_biochemistry_wall_ns,
            "sealed_commit_total_ns": self.sealed_commit_total_wall_ns,
            "world_authority_advance_ns": self.world_authority_advance_wall_ns,
            "resident_synchronize_ns": self.resident_synchronize_wall_ns,
            "passive_observation_ns": self.passive_observation_wall_ns,
            "population_reconcile_ns": self.population_reconcile_wall_ns,
            "sleep_persistence_ns": self.sleep_persistence_wall_ns,
            "other_and_uninstrumented_residual_ns": self.tick_residual_wall_ns(),
            "nested_stages": {
                "accounting": "end_to_end_host_wall_ns already included in their enclosing top-level stage above; do not add to top-level stages",
                "perception_index_in_tick_preamble_ns": self.perception_index_wall_ns,
                "learning_transaction_in_sealed_commit_ns": self.learning_transaction_wall_ns,
                "sidecar_memory_in_sealed_commit_ns": self.sidecar_memory_wall_ns,
                "sidecar_topology_in_sealed_commit_ns": self.sidecar_topology_wall_ns,
                "sidecar_overlapped_with_learning_ns": self.sidecar_overlapped_with_learning_wall_ns,
                "sidecar_non_overlapped_in_sealed_commit_ns": self.non_overlapped_sidecar_wall_ns(),
                "cognitive_authority_seal_in_sealed_commit_ns": self.cognitive_authority_seal_wall_ns,
                "state_reference_hash_in_cognitive_authority_seal_ns": self.state_reference_hash_wall_ns,
                "world_ecology_in_world_authority_advance_ns": self.world_ecology_wall_ns
            }
        })
    }

    /// Disjoint end-to-end host wall substages of `perception_sleep_preparation_wall_ns`.
    pub fn preparation_substages_json(&self) -> serde_json::Value {
        serde_json::json!({
            "accounting": "end_to_end_host_wall_ns; mutually disjoint children of perception_sleep_preparation_ns; summed parallel worker task durations are reported separately under preparation_task_durations",
            "sleep_eligibility_replay_wall_ns": self.preparation_sleep_eligibility_replay_wall_ns,
            "sleep_eligibility_replay_children": {
                "accounting": "serial host wall_ns included in sleep_eligibility_replay_wall_ns",
                "sleep_phase_data_wall_ns": self.preparation_sleep_phase_data_wall_ns,
                "sleep_replay_progress_wall_ns": self.preparation_sleep_replay_progress_wall_ns,
                "sleep_consolidation_wall_ns": self.preparation_sleep_consolidation_wall_ns,
                "sleep_scheduler_other_wall_ns": self.sleep_scheduler_other_wall_ns()
            },
            "checkpoint_publication_preparation_wall_ns": self.preparation_checkpoint_publication_wall_ns,
            "grounded_perception_wall_ns": self.preparation_grounded_perception_wall_ns,
            "cpu_preparation_wall_ns": self.preparation_cpu_wall_ns,
            "other_and_instrumentation_residual_wall_ns": self.preparation_residual_wall_ns()
        })
    }

    /// Summed per-organism task durations across workers for grounded perception and CPU preparation.
    pub fn preparation_task_durations_json(&self) -> serde_json::Value {
        serde_json::json!({
            "accounting": "summed_per_organism_task_elapsed_ns; parallel workers may overlap so task sums can exceed enclosing *_wall_ns; never add to or subtract from end-to-end wall times",
            "grounded_perception": {
                "enclosing_wall_ns": self.preparation_grounded_perception_wall_ns,
                "organisms": self.perception_grounded_organisms,
                "parallel_batches": self.perception_grounded_parallel_batches,
                "visibility_task_ns": self.perception_visibility_task_ns,
                "candidate_enumeration_task_ns": self.candidate_enumeration_task_ns,
                "terrain_vision_task_ns": self.perception_terrain_vision_task_ns,
                "measured_substage_task_sum_ns": self.grounded_perception_substage_task_sum_ns()
            },
            "cpu_preparation": {
                "enclosing_wall_ns": self.preparation_cpu_wall_ns,
                "organisms": self.preparation_cpu_organisms,
                "parallel_batches": self.preparation_cpu_parallel_batches,
                "episodic_retrieval_task_ns": self.preparation_episodic_retrieval_task_ns,
                "attention_context_task_ns": self.preparation_attention_context_task_ns,
                "topology_concept_task_ns": self.preparation_topology_concept_task_ns,
                "gpu_upload_task_ns": self.preparation_gpu_upload_task_ns,
                "measured_substage_task_sum_ns": self.cpu_preparation_substage_task_sum_ns(),
                "leaf_stages": {
                    "accounting": "summed_per_organism_task_elapsed_ns; each leaf group is included in its parent *_task_ns above",
                    "episodic_retrieval": {
                        "recall_task_ns": self.preparation_baseline_recall_task_ns,
                        "context_task_ns": self.preparation_baseline_context_task_ns,
                        "attention_evidence_task_ns": self.preparation_baseline_attention_evidence_task_ns
                    },
                    "topology_concept": {
                        "routed_recall_task_ns": self.preparation_routed_recall_task_ns,
                        "context_with_attention_task_ns": self.preparation_routed_context_task_ns,
                        "projection_with_context_task_ns": self.preparation_cognitive_projection_task_ns,
                        "finalize_task_ns": self.preparation_routed_finalize_task_ns,
                        "validate_task_ns": self.preparation_routed_validate_task_ns
                    }
                }
            }
        })
    }

    /// Wall-time breakdown of topology sidecar observation (nested inside `sidecar_topology_wall_ns`).
    pub fn topology_observation_substages_json(&self) -> serde_json::Value {
        serde_json::json!({
            "accounting": "end_to_end_host_wall_ns included in sidecar_topology_in_sealed_commit_ns; non-audited mode folds lifecycle advance into observe_sealed_patch_ns",
            "observe_sealed_patch_ns": self.sidecar_topology_observe_wall_ns,
            "advance_lifecycle_ns": self.sidecar_topology_lifecycle_wall_ns
        })
    }

    /// Wall time vs concurrent branch task durations for transactional rollback cloning.
    pub fn transactional_rollback_clone_json(&self) -> serde_json::Value {
        serde_json::json!({
            "accounting": "wall_ns is end-to-end host wall time; world_clone_task_ns and residents_clone_task_ns run concurrently via rayon::join when residents >= 4 and must not be summed as wall time",
            "calls": self.rollback_clone_calls,
            "wall_ns": self.rollback_clone_wall_ns,
            "world_clone_task_ns": self.rollback_world_clone_task_ns,
            "residents_clone_task_ns": self.rollback_residents_clone_task_ns,
            "resident_rows": self.rollback_resident_rows,
            "world_object_rows": self.rollback_world_object_rows,
            "successful_progress_calls": self.rollback_clone_progress_calls,
            "zero_progress_calls": self.rollback_clone_zero_progress_calls
        })
    }

    /// Combined wall-vs-task structured summary used by renderer benchmark and diagnostics.
    pub fn timing_summary_json(&self) -> serde_json::Value {
        serde_json::json!({
            "internal_tick_stages": self.internal_tick_stages_json(),
            "preparation_substages": self.preparation_substages_json(),
            "preparation_task_durations": self.preparation_task_durations_json(),
            "topology_observation_substages": self.topology_observation_substages_json(),
            "transactional_rollback_clone": self.transactional_rollback_clone_json()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wall_time_residuals_exclude_parallel_task_sums_and_nested_children() {
        let metrics = GpuLivePerformanceMetrics {
            tick_calls: 10,
            tick_wall_ns: 100_000_000,
            sleep_journal_worker_poll_wall_ns: 100_000,
            exact_checkpoint_poll_wall_ns: 200_000,
            rollback_clone_calls: 10,
            rollback_clone_wall_ns: 4_000_000,
            // Concurrent branches sum to 7 ms while end-to-end wall is 4 ms.
            rollback_world_clone_task_ns: 3_600_000,
            rollback_residents_clone_task_ns: 3_400_000,
            tick_preamble_wall_ns: 5_000_000,
            // Nested inside tick_preamble_wall_ns.
            perception_index_wall_ns: 4_500_000,
            perception_sleep_preparation_wall_ns: 20_000_000,
            preparation_sleep_eligibility_replay_wall_ns: 2_000_000,
            preparation_sleep_phase_data_wall_ns: 300_000,
            preparation_sleep_replay_progress_wall_ns: 500_000,
            preparation_sleep_consolidation_wall_ns: 700_000,
            preparation_checkpoint_publication_wall_ns: 500_000,
            preparation_grounded_perception_wall_ns: 8_000_000,
            perception_grounded_organisms: 80,
            perception_grounded_parallel_batches: 10,
            // Parallel task sums intentionally exceed enclosing 8 ms wall time (4x workers = 26 ms).
            perception_visibility_task_ns: 6_000_000,
            candidate_enumeration_task_ns: 2_000_000,
            perception_terrain_vision_task_ns: 18_000_000,
            preparation_cpu_wall_ns: 7_500_000,
            preparation_cpu_organisms: 80,
            preparation_cpu_parallel_batches: 10,
            // Parallel CPU task sums intentionally exceed enclosing 7.5 ms wall time (24 ms total).
            preparation_episodic_retrieval_task_ns: 7_000_000,
            preparation_baseline_recall_task_ns: 7_000_000,
            preparation_attention_context_task_ns: 4_000_000,
            preparation_topology_concept_task_ns: 10_000_000,
            preparation_routed_recall_task_ns: 0,
            preparation_routed_context_task_ns: 1_500_000,
            preparation_cognitive_projection_task_ns: 4_500_000,
            preparation_routed_finalize_task_ns: 4_000_000,
            preparation_gpu_upload_task_ns: 3_000_000,
            sleep_promotion_wall_ns: 300_000,
            neural_input_rows_wall_ns: 400_000,
            neural_input_batch_validation_wall_ns: 100_000,
            inference_transaction_wall_ns: 25_000_000,
            selection_prepare_wall_ns: 2_000_000,
            seal_world_body_biochemistry_wall_ns: 12_000_000,
            sealed_commit_total_wall_ns: 25_000_000,
            // Nested inside sealed_commit_total_wall_ns; sidecars overlapped inside learning.
            learning_transaction_wall_ns: 20_000_000,
            sidecar_memory_wall_ns: 3_000_000,
            sidecar_topology_wall_ns: 4_000_000,
            sidecar_overlapped_with_learning_wall_ns: 7_000_000,
            sidecar_topology_observe_wall_ns: 3_800_000,
            cognitive_authority_seal_wall_ns: 4_500_000,
            state_reference_hash_wall_ns: 3_500_000,
            world_authority_advance_wall_ns: 3_000_000,
            // Nested inside world_authority_advance_wall_ns.
            world_ecology_wall_ns: 2_200_000,
            resident_synchronize_wall_ns: 500_000,
            passive_observation_wall_ns: 400_000,
            population_reconcile_wall_ns: 300_000,
            sleep_persistence_wall_ns: 200_000,
            ..Default::default()
        };

        // Preparation wall decomposition excludes the 26 ms + 24 ms parallel task sums.
        assert_eq!(metrics.measured_preparation_wall_ns(), 18_000_000);
        assert_eq!(metrics.preparation_residual_wall_ns(), 2_000_000);
        assert_eq!(metrics.sleep_scheduler_other_wall_ns(), 500_000);
        assert_eq!(metrics.grounded_perception_substage_task_sum_ns(), 26_000_000);
        assert_eq!(metrics.cpu_preparation_substage_task_sum_ns(), 24_000_000);
        assert_eq!(metrics.episodic_retrieval_leaf_task_sum_ns(), 7_000_000);
        assert_eq!(metrics.topology_concept_leaf_task_sum_ns(), 10_000_000);
        assert_eq!(metrics.non_overlapped_sidecar_wall_ns(), 0);

        // Top-level tick wall decomposition excludes all nested children (no double count).
        assert_eq!(metrics.measured_top_level_tick_wall_ns(), 98_500_000);
        assert_eq!(metrics.tick_residual_wall_ns(), 1_500_000);

        let summary = metrics.timing_summary_json();
        assert_eq!(summary["preparation_substages"]["cpu_preparation_wall_ns"], 7_500_000);
        assert_eq!(summary["preparation_substages"]["other_and_instrumentation_residual_wall_ns"], 2_000_000);
        assert_eq!(summary["preparation_task_durations"]["grounded_perception"]["enclosing_wall_ns"], 8_000_000);
        assert_eq!(
            summary["preparation_task_durations"]["grounded_perception"]["measured_substage_task_sum_ns"],
            26_000_000
        );
        assert_eq!(summary["preparation_task_durations"]["cpu_preparation"]["enclosing_wall_ns"], 7_500_000);
        assert_eq!(
            summary["preparation_task_durations"]["cpu_preparation"]["measured_substage_task_sum_ns"],
            24_000_000
        );
        assert_eq!(summary["transactional_rollback_clone"]["wall_ns"], 4_000_000);
        assert_eq!(summary["transactional_rollback_clone"]["world_clone_task_ns"], 3_600_000);
        assert_eq!(summary["transactional_rollback_clone"]["residents_clone_task_ns"], 3_400_000);
        assert_eq!(summary["internal_tick_stages"]["other_and_uninstrumented_residual_ns"], 1_500_000);
        assert_eq!(summary["internal_tick_stages"]["nested_stages"]["sidecar_overlapped_with_learning_ns"], 7_000_000);
    }

    #[test]
    fn all_timing_fields_zero_ignores_counters_and_detects_any_nonzero_timer() {
        let counters_only = GpuLivePerformanceMetrics {
            tick_calls: 5,
            rollback_clone_calls: 5,
            perception_grounded_organisms: 20,
            perception_grounded_parallel_batches: 5,
            preparation_cpu_organisms: 20,
            preparation_cpu_parallel_batches: 5,
            inference_batches: 5,
            inference_rows: 20,
            learning_batches: 5,
            learning_rows: 20,
            state_reference_hash_calls: 20,
            ..Default::default()
        };
        assert!(counters_only.all_timing_fields_zero());

        let mut with_wall = counters_only;
        with_wall.preparation_cpu_wall_ns = 1;
        assert!(!with_wall.all_timing_fields_zero());

        let mut with_task = counters_only;
        with_task.perception_terrain_vision_task_ns = 1;
        assert!(!with_task.all_timing_fields_zero());
    }
}
