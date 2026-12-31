//! Accounting and structured presentation for runtime performance metrics.
use super::GpuLivePerformanceMetrics;

impl GpuLivePerformanceMetrics {
    /// Combined wall-vs-task structured summary used by renderer benchmark and diagnostics.
    pub fn timing_summary_json(&self) -> serde_json::Value {
        let sum = |vals: &[u64]| vals.iter().copied().fold(0_u64, u64::saturating_add);
        let top_level_ns = sum(&[
            self.sleep_journal_worker_poll_wall_ns,
            self.exact_checkpoint_poll_wall_ns,
            self.tick_preamble_wall_ns,
            self.perception_sleep_preparation_wall_ns,
            self.sleep_promotion_wall_ns,
            self.neural_input_rows_wall_ns,
            self.neural_input_batch_validation_wall_ns,
            self.inference_transaction_wall_ns,
            self.selection_prepare_wall_ns,
            self.seal_world_body_biochemistry_wall_ns,
            self.sealed_commit_total_wall_ns,
            self.world_authority_advance_wall_ns,
            self.resident_synchronize_wall_ns,
            self.passive_observation_wall_ns,
            self.population_reconcile_wall_ns,
            self.sleep_persistence_wall_ns,
        ]);
        let prep_wall_ns = sum(&[
            self.preparation_sleep_eligibility_replay_wall_ns,
            self.preparation_checkpoint_publication_wall_ns,
            self.preparation_grounded_perception_wall_ns,
            self.preparation_cpu_wall_ns,
        ]);
        let sleep_other_ns = self.preparation_sleep_eligibility_replay_wall_ns.saturating_sub(sum(&[
            self.preparation_sleep_phase_data_wall_ns,
            self.preparation_sleep_replay_progress_wall_ns,
            self.preparation_sleep_consolidation_wall_ns,
        ]));
        let grounded_sum_ns = sum(&[
            self.perception_visibility_task_ns,
            self.candidate_enumeration_task_ns,
            self.perception_terrain_vision_task_ns,
        ]);
        let cpu_sum_ns = sum(&[
            self.preparation_episodic_retrieval_task_ns,
            self.preparation_attention_context_task_ns,
            self.preparation_topology_concept_task_ns,
            self.preparation_gpu_upload_task_ns,
        ]);
        let non_overlapped_sidecar_ns = self
            .sidecar_memory_wall_ns
            .saturating_add(self.sidecar_topology_wall_ns)
            .saturating_sub(self.sidecar_overlapped_with_learning_wall_ns);

        serde_json::json!({
            "internal_tick_stages": {
                "sleep_journal_worker_poll_ns": self.sleep_journal_worker_poll_wall_ns,
                "exact_checkpoint_poll_ns": self.exact_checkpoint_poll_wall_ns,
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
                "other_and_uninstrumented_residual_ns": self.tick_wall_ns.saturating_sub(top_level_ns),
                "nested_stages": {
                    "perception_index_in_tick_preamble_ns": self.perception_index_wall_ns,
                    "inference_submit_through_poll_in_transaction_ns": self.inference_submit_wall_ns,
                    "learning_submit_through_poll_including_overlap_ns": self.learning_submit_wall_ns,
                    "learning_transaction_in_sealed_commit_ns": self.learning_transaction_wall_ns,
                    "sidecar_memory_in_sealed_commit_ns": self.sidecar_memory_wall_ns,
                    "sidecar_topology_in_sealed_commit_ns": self.sidecar_topology_wall_ns,
                    "sidecar_overlapped_with_learning_ns": self.sidecar_overlapped_with_learning_wall_ns,
                    "sidecar_non_overlapped_in_sealed_commit_ns": non_overlapped_sidecar_ns,
                    "cognitive_authority_seal_in_sealed_commit_ns": self.cognitive_authority_seal_wall_ns,
                    "state_reference_hash_in_cognitive_authority_seal_ns": self.state_reference_hash_wall_ns,
                    "world_ecology_in_world_authority_advance_ns": self.world_ecology_wall_ns,
                },
            },
            "preparation_substages": {
                "sleep_eligibility_replay_wall_ns": self.preparation_sleep_eligibility_replay_wall_ns,
                "sleep_eligibility_replay_children": {
                    "sleep_phase_data_wall_ns": self.preparation_sleep_phase_data_wall_ns,
                    "sleep_replay_progress_wall_ns": self.preparation_sleep_replay_progress_wall_ns,
                    "sleep_consolidation_wall_ns": self.preparation_sleep_consolidation_wall_ns,
                    "sleep_scheduler_other_wall_ns": sleep_other_ns,
                },
                "checkpoint_publication_preparation_wall_ns": self.preparation_checkpoint_publication_wall_ns,
                "grounded_perception_wall_ns": self.preparation_grounded_perception_wall_ns,
                "cpu_preparation_wall_ns": self.preparation_cpu_wall_ns,
                "other_and_instrumentation_residual_wall_ns": self.perception_sleep_preparation_wall_ns.saturating_sub(prep_wall_ns),
            },
            "preparation_task_durations": {
                "grounded_perception": {
                    "enclosing_wall_ns": self.preparation_grounded_perception_wall_ns,
                    "organisms": self.perception_grounded_organisms,
                    "parallel_batches": self.perception_grounded_parallel_batches,
                    "visibility_task_ns": self.perception_visibility_task_ns,
                    "candidate_enumeration_task_ns": self.candidate_enumeration_task_ns,
                    "terrain_vision_task_ns": self.perception_terrain_vision_task_ns,
                    "measured_substage_task_sum_ns": grounded_sum_ns,
                },
                "cpu_preparation": {
                    "enclosing_wall_ns": self.preparation_cpu_wall_ns,
                    "organisms": self.preparation_cpu_organisms,
                    "parallel_batches": self.preparation_cpu_parallel_batches,
                    "episodic_retrieval_task_ns": self.preparation_episodic_retrieval_task_ns,
                    "attention_context_task_ns": self.preparation_attention_context_task_ns,
                    "topology_concept_task_ns": self.preparation_topology_concept_task_ns,
                    "gpu_upload_task_ns": self.preparation_gpu_upload_task_ns,
                    "measured_substage_task_sum_ns": cpu_sum_ns,
                    "leaf_stages": {
                        "episodic_retrieval": {
                            "recall_task_ns": self.preparation_baseline_recall_task_ns,
                            "context_task_ns": self.preparation_baseline_context_task_ns,
                            "attention_evidence_task_ns": self.preparation_baseline_attention_evidence_task_ns,
                        },
                        "topology_concept": {
                            "routed_recall_task_ns": self.preparation_routed_recall_task_ns,
                            "context_with_attention_task_ns": self.preparation_routed_context_task_ns,
                            "projection_with_context_task_ns": self.preparation_cognitive_projection_task_ns,
                            "finalize_task_ns": self.preparation_routed_finalize_task_ns,
                            "validate_task_ns": self.preparation_routed_validate_task_ns,
                        },
                    },
                },
            },
            "topology_observation_substages": {
                "observe_sealed_patch_ns": self.sidecar_topology_observe_wall_ns,
                "advance_lifecycle_ns": self.sidecar_topology_lifecycle_wall_ns,
            },
        })
    }
}
