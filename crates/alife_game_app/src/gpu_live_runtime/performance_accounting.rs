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

    /// Structured top-level wall-time decomposition of `tick_wall_ns` with nested stages separated.
    pub fn internal_tick_stages_json(&self) -> serde_json::Value {
        serde_json::json!({
            "accounting": "Top-level stages cover disjoint intervals within runtime_tick_wall_ns. See nested_stages for their components.",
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
                "accounting": "Each interval is already included in a top-level stage.",
                "perception_index_in_tick_preamble_ns": self.perception_index_wall_ns,
                "inference_submit_through_poll_in_transaction_ns": self.inference_submit_wall_ns,
                "learning_submit_through_poll_including_overlap_ns": self.learning_submit_wall_ns,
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
            "accounting": "These disjoint intervals are included in perception_sleep_preparation_ns. See preparation_task_durations for parallel work.",
            "sleep_eligibility_replay_wall_ns": self.preparation_sleep_eligibility_replay_wall_ns,
            "sleep_eligibility_replay_children": {
                "accounting": "These serial intervals are included in sleep_eligibility_replay_wall_ns.",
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
            "accounting": "Summed task durations may exceed elapsed time because workers run concurrently. Compute residuals from wall times alone.",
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
                    "accounting": "Each group of tasks is included in its parent task duration.",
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
            "accounting": "These intervals are included in sidecar_topology_in_sealed_commit_ns. With auditing off, observe_sealed_patch_ns includes lifecycle updates.",
            "observe_sealed_patch_ns": self.sidecar_topology_observe_wall_ns,
            "advance_lifecycle_ns": self.sidecar_topology_lifecycle_wall_ns
        })
    }

    /// Wall time vs concurrent branch task durations for transactional rollback cloning.
    pub fn transactional_rollback_clone_json(&self) -> serde_json::Value {
        serde_json::json!({
            "accounting": "Use wall_ns for elapsed time. With four or more residents the two clone tasks can run concurrently.",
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

