//! Batched GPU tick preparation, submission, compact readback, and authoritative decode.

use super::*;
use alife_core::ContractResult;

#[derive(Clone)]
struct DecodedTickRow {
    record: crate::GpuSelectionRecord,
    speech: Option<SpeechMotorPayload>,
    motor: [u16; crate::GPU_MOTOR_CHANNEL_SLOT_COUNT],
    pending_receipt: PendingEligibilityReceipt,
    pending_record: GpuPendingEligibilityRecord,
    next_tx: u64,
    memory_receipt: Option<GpuMemoryContextDispatchReceipt>,
    #[cfg(feature = "training-rollout")]
    training_receipt: Option<crate::GpuTrainingRolloutReceipt>,
}

impl GpuClosedLoopBackend {
    fn abort_unsubmitted<T>(
        &mut self,
        dispatches: &mut [PreparedClassDispatch],
        error: GpuClosedLoopError,
    ) -> ContractResult<T> {
        self.cleanup_unsubmitted_dispatches(dispatches);
        Err(map_gpu_contract_error(error))
    }

    fn poison_and_err<T>(&mut self, dispatches: &[PreparedClassDispatch], error: ContractError) -> ContractResult<T> {
        self.poison_submitted_dispatches(dispatches);
        Err(error)
    }

    fn unmap_and_poison_dispatches(
        &mut self,
        dispatches: &[PreparedClassDispatch],
        unmap_compact_from: usize,
        #[cfg(feature = "training-rollout")] unmap_selector_from: Option<usize>,
    ) {
        for d in &dispatches[unmap_compact_from..] {
            self.bucket(d.class_id, d.chunk_index).expect("submitted bucket exists").buffers.compact_readback().unmap();
        }
        #[cfg(feature = "training-rollout")]
        if let Some(start) = unmap_selector_from {
            for d in &dispatches[start..] {
                if let Some(rb) = d.selector_readback.as_ref() {
                    rb.unmap();
                }
            }
        }
        self.poison_submitted_dispatches(dispatches);
    }

    pub(super) fn tick_inputs_batch(
        &mut self,
        batch: &[GpuRuntimeTickInput<'_>],
        #[cfg(feature = "training-rollout")] sampling: Option<&[crate::GpuTrainingSamplingConfig]>,
    ) -> ContractResult<Vec<GpuClosedLoopTick>> {
        #[cfg(feature = "training-rollout")]
        if let Some(configs) = sampling {
            bail_if!(
                configs.len() != batch.len()
                    || configs.iter().any(|c| c.validate().is_err())
                    || batch.iter().any(|i| i.frame.candidates().len() > 32),
                ContractError::InvalidDecisionEvidence
            );
        }
        self.ensure_ready()?;
        bail_if!(batch.is_empty(), ERR_PERC);
        let (mut seen_handles, mut seen_organisms) = (BTreeSet::new(), BTreeSet::new());
        let require_unique_organisms = self.require_production().is_ok();
        let mut grouped = BTreeMap::<(u16, usize), Vec<usize>>::new();
        for (index, input) in batch.iter().enumerate() {
            let (handle, frame) = (input.handle, input.frame);
            self.validate_handle_backend(handle)?;
            bail_if!(
                !seen_handles.insert((handle.class_id.raw(), handle.slot, handle.generation))
                    || (require_unique_organisms && !seen_organisms.insert(handle.organism_id.0)),
                ERR_OWN
            );
            #[cfg(feature = "hot-weight-workbench")]
            let skip_frame_revalidate = self.workbench.is_some();
            #[cfg(not(feature = "hot-weight-workbench"))]
            let skip_frame_revalidate = false;
            if !skip_frame_revalidate {
                frame.validate()?;
            }
            let pool = self.class_buckets.get(&handle.class_id.raw()).ok_or(ERR_OWN)?;
            let chunk_index = pool.bucket_index_for_handle(handle).ok_or(ERR_OWN)?;
            let resident = pool.resident(handle)?;
            bail_if!(
                resident.last_activity.as_ref().is_some_and(|prev| prev.throttle.tick > frame.tick().raw()),
                ContractError::NonMonotonicTick
            );
            #[cfg(feature = "training-rollout")]
            if let Some(action) = sampling.and_then(|configs| configs[index].demonstrator) {
                action.validate_for_frame(frame, resident.brain_slot.record().reserved[0] & 255)?;
            }
            bail_if!(
                resident.ownership.organism_id != frame.organism_id() || handle.organism_id != frame.organism_id(),
                ERR_OWN
            );
            bail_if!(
                frame.grounded_orientation_repertoire() != resident.brain_slot.grounded_orientation_repertoire(),
                ERR_PERC
            );
            bail_if!(resident.ownership.sensor_profile != frame.sensor_profile(), ContractError::SensorProfileMismatch);
            bail_if!(resident.pending_eligibility.is_some(), ContractError::LearningReplayRejected);
            bail_if!(resident.activity_sequence_cursor.checked_add(1).is_none(), ERR_ACT);
            grouped.entry((handle.class_id.raw(), chunk_index)).or_default().push(index);
        }
        bail_if!(batch.iter().any(|i| i.memory_upload.is_none_or(|u| u.neural_receptor_effects.is_none())), ERR_PERC);

        let dispatch_generation = NonZeroU64::new(self.next_dispatch_generation).ok_or(ERR_UNAVAIL)?;
        let next_dispatch_generation = self.next_dispatch_generation.checked_add(1).ok_or(ERR_UNAVAIL)?;
        let next_upload_count = self.perception_upload_count.checked_add(batch.len() as u64).ok_or(ERR_UNAVAIL)?;
        let next_completed_dispatch_count = self.completed_dispatch_count.checked_add(1).ok_or(ERR_UNAVAIL)?;
        let next_completed_selection_count =
            self.completed_selection_count.checked_add(batch.len() as u64).ok_or(ERR_UNAVAIL)?;
        let replayed_pressure = if self.recorded_pressure_replay.is_empty() {
            None
        } else {
            bail_if!(self.recorded_pressure_replay.len() < batch.len(), ERR_ACT);
            Some(self.recorded_pressure_replay.drain(..batch.len()).collect::<Vec<_>>())
        };
        let mut replayed_iter = replayed_pressure.as_deref().map(<[_]>::iter);
        let activity_decisions = batch
            .iter()
            .map(|input| {
                let handle = input.handle;
                let resident = self.resident(handle)?;
                let identity = BrainDispatchIdentity {
                    organism_id_raw: handle.organism_id.raw(),
                    tick: input.frame.tick().raw(),
                    class_id_raw: handle.class_id.raw(),
                    handle_slot: handle.slot,
                    handle_generation: handle.generation,
                    sequence_cursor: resident.activity_sequence_cursor,
                    dispatch_generation: dispatch_generation.get(),
                    frame_digest: input.frame.frame_digest().0,
                };
                let pressure = match replayed_iter.as_mut().and_then(Iterator::next).copied() {
                    Some(sample) => {
                        sample.validate_for(&self.activity_policy)?;
                        bail_if!(
                            sample.dispatch_identity() != identity
                                || (sample.source_dispatch_generation, sample.source_frame_digest)
                                    != resident.last_activity_source(),
                            ERR_ACT
                        );
                        sample
                    }
                    None => live_pressure_sample(
                        &self.activity_policy,
                        identity,
                        resident,
                        &self.admission,
                        &self.runtime_budget,
                        #[cfg(feature = "hot-weight-workbench")]
                        self.workbench_pressure,
                    )?,
                };
                let capacity = capacity_for_gpu_class(handle.class_id)?;
                let ponder = resident.v11.vnext_config().requested_ponder_microsteps(input.frame);
                NeuralThrottleDecision::derive_with_ponder(
                    &self.activity_policy,
                    &resident.phenotype,
                    capacity.execution(),
                    identity,
                    pressure,
                    ponder,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let first_class = batch[0].handle.class_id.raw();
        let timing_class_id = batch.iter().all(|i| i.handle.class_id.raw() == first_class).then_some(first_class);

        let mut dispatches = Vec::with_capacity(grouped.len());
        for ((class_id, chunk_index), original_indices) in grouped {
            let bucket = self.bucket(class_id, chunk_index).ok_or(ERR_OWN)?;
            let entries: Vec<_> = original_indices
                .iter()
                .map(|&index| {
                    let input = batch[index];
                    let r = bucket.slots[input.handle.slot as usize].as_ref().expect("preflight retained slot");
                    GpuActiveBatchEntry::with_memory(
                        input.frame,
                        &r.brain_slot,
                        &r.phenotype,
                        &activity_decisions[index],
                        input.memory_upload.expect("validated memory upload"),
                    )
                    .with_eligibility_generation(r.banks.active_eligibility_generation)
                })
                .collect();
            let prepared =
                bucket.pipelines.preflight_fixed_active_batch(&entries, 0, dispatch_generation).map_err(|error| {
                    if error == GpuClosedLoopError::CapacityExceeded {
                        eprintln!(
                            "GPU frame budget exceeded for class {class_id}, arena {chunk_index}, {} rows",
                            entries.len()
                        );
                    }
                    map_gpu_contract_error(error)
                })?;
            dispatches.push(PreparedClassDispatch {
                class_id,
                chunk_index,
                original_indices,
                prepared: Some(prepared),
                batch: None,
                recorded: false,
                map_ticket: None,
                #[cfg(feature = "training-rollout")]
                selector_readback: None,
                #[cfg(feature = "training-rollout")]
                selector_map_ticket: None,
                #[cfg(feature = "training-rollout")]
                selector_captures: None,
                validated: None,
            });
        }

        for i in 0..dispatches.len() {
            let (class_id, chunk_index) = (dispatches[i].class_id, dispatches[i].chunk_index);
            let prepared = dispatches[i].prepared.take().expect("prepared once");
            let result = self
                .bucket_mut(class_id, chunk_index)
                .expect("preflight bucket exists")
                .pipelines
                .begin_prepared_batch(prepared);
            #[allow(unused_mut)]
            match result {
                Ok(mut active) => {
                    #[cfg(feature = "training-rollout")]
                    if let Some(configs) = sampling {
                        let cap = self
                            .bucket(class_id, chunk_index)
                            .expect("preflight bucket exists")
                            .buffers
                            .frame_payload_capacity_words();
                        let ordered: Vec<_> = dispatches[i].original_indices.iter().map(|&idx| configs[idx]).collect();
                        if let Err(error) = active.enable_training_sampling(&ordered, cap) {
                            let _ = self
                                .bucket_mut(class_id, chunk_index)
                                .expect("preflight bucket exists")
                                .pipelines
                                .abandon_unsubmitted_batch(active);
                            return self.abort_unsubmitted(&mut dispatches, error);
                        }
                    }
                    dispatches[i].batch = Some(active);
                }
                Err(error) => return self.abort_unsubmitted(&mut dispatches, error),
            }
        }

        #[cfg(feature = "training-rollout")]
        if sampling.is_some() {
            for i in 0..dispatches.len() {
                let bytes = match dispatches[i].batch.as_ref().expect("begun batch").selector_diagnostic_bytes() {
                    Ok(b) => b,
                    Err(error) => return self.abort_unsubmitted(&mut dispatches, error),
                };
                dispatches[i].selector_readback = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("closed-loop-logit-readback"),
                    size: bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }));
            }
        }

        for i in 0..dispatches.len() {
            let bucket =
                self.bucket(dispatches[i].class_id, dispatches[i].chunk_index).expect("prepared bucket exists");
            if let Err(error) = bucket.pipelines.write_staged_uploads(
                &self.queue,
                &bucket.buffers,
                dispatches[i].batch.as_ref().expect("begun batch"),
            ) {
                return self.abort_unsubmitted(&mut dispatches, error);
            }
        }
        self.perception_upload_count = next_upload_count;

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("closed-loop-runtime-mixed-class-tick"),
        });
        let single_dispatch = dispatches.len() == 1;
        let ts_resources = GpuTimestampQueryResources::new(
            &self.timestamp_resources.query_set,
            &self.timestamp_resources.resolve_buffer,
            &self.timestamp_resources.readback_buffer,
        );
        if !single_dispatch {
            ts_resources.begin(&mut encoder);
        }
        for i in 0..dispatches.len() {
            let (class_id, chunk_index) = (dispatches[i].class_id, dispatches[i].chunk_index);
            let bucket = self
                .class_buckets
                .get_mut(&class_id)
                .and_then(|pool| pool.chunks.get_mut(chunk_index))
                .expect("begun bucket exists");
            let active = dispatches[i].batch.as_ref().expect("begun batch");
            let pass_ts = single_dispatch.then_some(&ts_resources);
            #[cfg(feature = "training-rollout")]
            let result = match dispatches[i].selector_readback.as_ref() {
                Some(rb) => bucket.pipelines.record_staged_closed_loop_with_selector_diagnostics(
                    &mut encoder,
                    &bucket.buffers,
                    active,
                    rb,
                    pass_ts,
                ),
                None => bucket.pipelines.record_staged_closed_loop(&mut encoder, &bucket.buffers, active, pass_ts),
            };
            #[cfg(not(feature = "training-rollout"))]
            let result = bucket.pipelines.record_staged_closed_loop(&mut encoder, &bucket.buffers, active, pass_ts);
            if let Err(error) = result {
                return self.abort_unsubmitted(&mut dispatches, error);
            }
            dispatches[i].recorded = true;
        }
        if !single_dispatch {
            ts_resources.finish(&mut encoder);
        }
        let command_buffer = encoder.finish();

        for dispatch in &mut dispatches {
            let bucket = self.bucket(dispatch.class_id, dispatch.chunk_index).expect("recorded bucket exists");
            let active = dispatch.batch.as_ref().expect("recorded batch");
            match bucket.pipelines.register_compact_mapping(&command_buffer, &bucket.buffers, active) {
                Ok(ticket) => dispatch.map_ticket = Some(ticket),
                Err(error) => return self.abort_unsubmitted(&mut dispatches, error),
            }
            #[cfg(feature = "training-rollout")]
            if let Some(rb) = dispatch.selector_readback.as_ref() {
                match bucket.pipelines.register_selector_diagnostic_mapping(&command_buffer, rb, active) {
                    Ok(ticket) => dispatch.selector_map_ticket = Some(ticket),
                    Err(error) => return self.abort_unsubmitted(&mut dispatches, error),
                }
            }
        }
        let (ts_tx, ts_rx) = std::sync::mpsc::channel();
        command_buffer.map_buffer_on_submit(
            &self.timestamp_resources.readback_buffer,
            wgpu::MapMode::Read,
            0..GPU_TIMESTAMP_READBACK_BYTES,
            move |res| {
                let _ = ts_tx.send(res);
            },
        );

        let submit_started = Instant::now();
        let _compute_gate = self.priority_gate.enter_for_batch(batch.len());
        let submission = self.queue.submit(Some(command_buffer));
        let forced_loss = std::mem::take(&mut self.force_device_lost_after_submit);
        let poll_failed =
            self.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).is_err();
        drop(_compute_gate);
        let submit_elapsed = submit_started.elapsed();
        self.priority_gate.observe_submit_elapsed(batch.len(), submit_elapsed, true);
        self.inference_submit_wall_ns =
            self.inference_submit_wall_ns.saturating_add(u64::try_from(submit_elapsed.as_nanos()).unwrap_or(u64::MAX));

        let mappings_ok =
            dispatches.iter_mut().all(|d| d.map_ticket.take().is_some_and(GpuCompactMapTicket::mapping_succeeded));
        #[cfg(feature = "training-rollout")]
        let selector_mappings_ok = dispatches.iter_mut().all(|d| {
            d.selector_readback.is_none()
                || d.selector_map_ticket.take().is_some_and(GpuCompactMapTicket::mapping_succeeded)
        });
        #[cfg(not(feature = "training-rollout"))]
        let selector_mappings_ok = true;
        let ts_ok = timestamp_mapping_completed(&ts_rx);
        if forced_loss
            || poll_failed
            || !mappings_ok
            || !selector_mappings_ok
            || !ts_ok
            || self.device_lost.load(Ordering::Acquire)
        {
            self.unmap_and_poison_dispatches(
                &dispatches,
                0,
                #[cfg(feature = "training-rollout")]
                Some(0),
            );
            self.timestamp_resources.readback_buffer.unmap();
            return Err(if !ts_ok && !forced_loss && !poll_failed && mappings_ok && selector_mappings_ok {
                ContractError::GpuTimestampQueryUnavailable
            } else {
                ERR_UNAVAIL
            });
        }

        let (inference_timestamp_ticks, completed_gpu_time_ns) =
            match self.timestamp_resources.read_delta_and_elapsed_ns() {
                Ok(timing) => timing,
                Err(error) => {
                    self.unmap_and_poison_dispatches(
                        &dispatches,
                        0,
                        #[cfg(feature = "training-rollout")]
                        Some(0),
                    );
                    return Err(error);
                }
            };

        #[cfg(feature = "training-rollout")]
        if sampling.is_some() {
            for i in 0..dispatches.len() {
                let d = &dispatches[i];
                let bucket = self.bucket(d.class_id, d.chunk_index).expect("mapped bucket exists");
                match bucket.pipelines.decode_mapped_selector_diagnostics(
                    d.selector_readback.as_ref().expect("logit capture requested"),
                    d.batch.as_ref().expect("mapped batch"),
                ) {
                    Ok(captures) => dispatches[i].selector_captures = Some(captures),
                    Err(_) => {
                        self.unmap_and_poison_dispatches(&dispatches, 0, Some(i + 1));
                        return Err(ERR_UNAVAIL);
                    }
                }
            }
        }

        for i in 0..dispatches.len() {
            let (class_id, chunk_index) = (dispatches[i].class_id, dispatches[i].chunk_index);
            let active = dispatches[i].batch.as_ref().expect("mapped batch");
            let bucket = self.bucket_mut(class_id, chunk_index).expect("mapped bucket exists");
            match bucket.pipelines.decode_validate_mapped_records(&bucket.buffers, active) {
                Ok(validated) => dispatches[i].validated = Some(validated),
                Err(_) => {
                    self.unmap_and_poison_dispatches(
                        &dispatches,
                        i + 1,
                        #[cfg(feature = "training-rollout")]
                        None,
                    );
                    return Err(ERR_UNAVAIL);
                }
            }
        }

        if dispatches.iter().any(|d| {
            self.bucket(d.class_id, d.chunk_index)
                .expect("validated bucket exists")
                .pipelines
                .prevalidate_commit_validated_batch(d.validated.as_ref().expect("validated batch"))
                .is_err()
        }) {
            return self.poison_and_err(&dispatches, ERR_UNAVAIL);
        }

        let mut decoded_rows: Vec<Option<DecodedTickRow>> = vec![None; batch.len()];
        let err_ev = ContractError::InvalidDecisionEvidence;
        let receipt_validation = (|| -> ContractResult<()> {
            for d in &dispatches {
                let v = d.validated.as_ref().expect("validated batch");
                let mem_bindings = d.batch.as_ref().expect("validated batch retains upload").memory_context_bindings();
                for (((((&idx, sel), speech), motor), pend_rec), mem_bind) in d
                    .original_indices
                    .iter()
                    .zip(v.records())
                    .zip(v.speech_payloads())
                    .zip(v.factorized_motor_candidates())
                    .zip(v.pending_records())
                    .zip(mem_bindings)
                {
                    bail_if!(sel.status != 1, err_ev);
                    let (handle, frame) = (batch[idx].handle, batch[idx].frame);
                    let candidate_index = u16::try_from(sel.candidate_index).map_err(|_| err_ev)?;
                    let candidate = frame.candidates().get(candidate_index as usize).ok_or(err_ev)?;
                    let mut receipt = PendingEligibilityReceipt::from_gpu_record(
                        *pend_rec,
                        handle.slot,
                        handle.organism_id,
                        handle.phenotype_hash,
                    )?;
                    let id = receipt.identity();
                    let r = self.resident(handle)?;
                    bail_if!(
                        id.handle_generation() != handle.generation
                            || id.dispatch_generation() != dispatch_generation.get()
                            || id.originating_tick() != frame.tick()
                            || id.frame_digest() != frame.frame_digest()
                            || u32::from(id.active_activation_side()) != sel.active_activation_side
                            || id.candidate_index() != candidate_index
                            || id.action_id() != candidate.action_id
                            || id.action_family() != candidate.family
                            || id.candidate_feature_digest() != candidate.feature_digest()?
                            || id.active_eligibility_generation() != r.banks.active_eligibility_generation
                            || id.staging_eligibility_generation()
                                != r.banks.active_eligibility_generation.checked_add(1).ok_or(err_ev)?,
                        err_ev
                    );
                    if r.brain_slot.record().reserved[0] != 0 {
                        let fallback;
                        let channels: &[alife_core::MotorChannel] = match r.cached_factorized_motor_channels.as_deref()
                        {
                            Some(cached) => cached,
                            None => {
                                fallback = r.phenotype.candidate_decoder().factorized_motor_channels(&r.phenotype)?;
                                &fallback
                            }
                        };
                        let command = candidate.to_command(handle.organism_id, candidate.sensor_confidence)?;
                        let speech_flags = alife_core::speech_prompt_flags_for_frame(handle.organism_id, frame);
                        let bundle = alife_core::factorized_motor_bundle_for_candidates_with_speech_flags(
                            handle.organism_id,
                            alife_core::ExperienceSequenceId(1),
                            frame.tick(),
                            frame,
                            *motor,
                            channels,
                            &command,
                            candidate_index,
                            speech.as_ref(),
                            speech_flags,
                        )?;
                        bail_if!(motor.iter().filter(|&&v| v != 0).count() != bundle.channels.len(), err_ev);
                        receipt = receipt
                            .with_joint_selection(Some(alife_core::JointActionSelectionV1::new(*motor, &bundle)?))?;
                    }
                    let Some(m) = (*mem_bind).filter(|m| {
                        (m.slot, m.slot_generation, m.base_frame_digest, m.context_digest, m.final_frame_digest)
                            == (
                                handle.slot,
                                handle.generation,
                                frame.base_digest(),
                                frame.context().canonical_digest(),
                                frame.frame_digest(),
                            )
                            && usize::from(m.candidate_count) == frame.candidates().len()
                    }) else {
                        return Err(err_ev);
                    };
                    decoded_rows[idx] = Some(DecodedTickRow {
                        record: *sel,
                        speech: speech.clone(),
                        motor: *motor,
                        pending_receipt: receipt,
                        pending_record: *pend_rec,
                        next_tx: r.banks.transaction_generation.checked_add(1).ok_or(err_ev)?,
                        memory_receipt: Some(m),
                        #[cfg(feature = "training-rollout")]
                        training_receipt: None,
                    });
                }
            }
            Ok(())
        })();
        if receipt_validation.is_err() {
            return self.poison_and_err(&dispatches, ERR_UNAVAIL);
        }

        #[cfg(feature = "training-rollout")]
        if let Some(configs) = sampling {
            let validation = (|| -> ContractResult<()> {
                for d in &dispatches {
                    let captures = d.selector_captures.as_ref().ok_or(err_ev)?;
                    bail_if!(captures.len() != d.original_indices.len(), err_ev);
                    for (&idx, cap) in d.original_indices.iter().zip(captures) {
                        let input = batch[idx];
                        let row = decoded_rows[idx].as_mut().ok_or(err_ev)?;
                        let r = self.resident(input.handle)?;
                        row.training_receipt = Some(crate::training_rollout::build_receipt(
                            input.frame,
                            dispatch_generation.get(),
                            r.banks.active_weight_generation,
                            r.brain_slot.record().reserved[0] & 255,
                            configs[idx],
                            &cap.final_logit_bits,
                            &cap.training_decoder_input_bits,
                            row.record.candidate_index as u16,
                            row.motor,
                        )?);
                    }
                }
                Ok(())
            })();
            if let Err(error) = validation {
                return self.poison_and_err(&dispatches, error);
            }
        }

        let work_receipts = match batch
            .iter()
            .enumerate()
            .map(|(i, input)| {
                let r = self.resident(input.handle)?;
                let decision = &activity_decisions[i];
                let cand_count = u32::try_from(input.frame.candidates().len())
                    .map_err(|_| ContractError::BrainActivityPolicyMismatch)?;
                let mem_count = input.memory_upload.map_or(0, |u| u.header.candidate_count);
                let work = derive_executed_work(
                    &r.phenotype,
                    decision.microsteps,
                    &decision.enabled_route_ids,
                    cand_count,
                    mem_count,
                )?;
                let rec = decoded_rows[i].as_ref().ok_or(err_ev)?.record;
                bail_if!(
                    work.tile_visits != u64::from(rec.active_tiles)
                        || work.synapse_ops != u64::from(rec.active_synapses),
                    ERR_ACT
                );
                BrainWorkReceipt::try_new(&self.activity_policy, decision, work, r.brain_atp_q16)
            })
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(receipts) => receipts,
            Err(error) => return self.poison_and_err(&dispatches, error),
        };

        let prepared_ticks: ContractResult<Vec<GpuClosedLoopTick>> = batch
            .iter()
            .enumerate()
            .map(|(i, input)| {
                let (handle, frame) = (input.handle, input.frame);
                let row = decoded_rows[i].as_ref().ok_or(err_ev)?;
                let rec = row.record;
                let candidate_index = u16::try_from(rec.candidate_index).map_err(|_| err_ev)?;
                let candidate = frame.candidates().get(candidate_index as usize).ok_or(err_ev)?;
                let v11_work = self.resident(handle)?.v11.gpu_recurrent_work_receipt(
                    rec.dendritic_branches_evaluated,
                    rec.dendritic_inputs_evaluated,
                    rec.dendritic_gated_branches,
                    rec.structural_edges_evaluated,
                )?;
                Ok(GpuClosedLoopTick {
                    handle,
                    dispatch_generation: dispatch_generation.get(),
                    base_digest: frame.base_digest(),
                    frame_digest: frame.frame_digest(),
                    memory_context_binding: row.memory_receipt,
                    active_activation_side: u8::try_from(rec.active_activation_side).map_err(|_| err_ev)?,
                    selection: NeuralActionSelection {
                        candidate_index,
                        logit: f32::from_bits(rec.logit_bits),
                        confidence: Confidence::new(candidate.sensor_confidence.raw())?,
                        active_tiles: rec.active_tiles,
                        active_synapses: rec.active_synapses,
                    },
                    speech_payload: row.speech.clone(),
                    factorized_motor_candidates: row.motor,
                    pending_eligibility: row.pending_receipt,
                    pressure: activity_decisions[i].pressure,
                    throttle: activity_decisions[i].clone(),
                    work: work_receipts[i].clone(),
                    v11_work,
                    compact_readback_bytes: crate::GPU_CLOSED_LOOP_TICK_READBACK_BYTES,
                    hardware_receipt_generation: self.hardware.generation,
                    #[cfg(feature = "training-rollout")]
                    training_rollout: row.training_receipt.clone(),
                })
            })
            .collect();
        let Ok(prepared_ticks) = prepared_ticks else { return self.poison_and_err(&dispatches, ERR_UNAVAIL) };
        let Some(total_readback_bytes) = batch.len().checked_mul(crate::GPU_CLOSED_LOOP_TICK_READBACK_BYTES) else {
            return self.poison_and_err(&dispatches, ERR_UNAVAIL);
        };

        let mut commit_mismatch = false;
        for d in &mut dispatches {
            let bucket = self.bucket_mut(d.class_id, d.chunk_index).expect("validated bucket exists");
            let Ok(committed) = bucket.pipelines.commit_validated_batch(d.validated.take().expect("validated batch"))
            else {
                return self.fail_device_lost();
            };
            let n = d.original_indices.len();
            if committed.readback_bytes as usize != n * crate::GPU_CLOSED_LOOP_TICK_READBACK_BYTES
                || committed.records.len() != n
                || committed.speech_payloads.len() != n
                || committed.factorized_motor_candidates.len() != n
                || committed.pending_records.len() != n
            {
                return self.fail_device_lost();
            }
            for ((((&idx, rec), speech), motor), pend) in d
                .original_indices
                .iter()
                .zip(committed.records)
                .zip(committed.speech_payloads)
                .zip(committed.factorized_motor_candidates)
                .zip(committed.pending_records)
            {
                commit_mismatch |= decoded_rows[idx].as_ref().is_none_or(|row| {
                    row.record != rec || row.speech != speech || row.motor != motor || row.pending_record != pend
                });
            }
        }
        if commit_mismatch {
            return self.fail_device_lost();
        }

        let host_precommit_valid = batch.iter().enumerate().all(|(i, input)| {
            let Some(row) = &decoded_rows[i] else { return false };
            self.resident(input.handle).is_ok_and(|r| {
                r.pending_eligibility.is_none()
                    && r.pending_eligibility_record.is_none()
                    && r.activity_sequence_cursor == activity_decisions[i].sequence_cursor
                    && r.brain_atp_q16 == work_receipts[i].atp_before_q16
                    && work_receipts[i].validate_for(&self.activity_policy, &activity_decisions[i]).is_ok()
                    && r.banks.transaction_generation.checked_add(1) == Some(row.next_tx)
            })
        });
        if !host_precommit_valid {
            return self.fail_device_lost();
        }
        for (i, input) in batch.iter().enumerate() {
            let row = decoded_rows[i].take().expect("host pending commit prevalidated");
            let r = self.resident_mut(input.handle).expect("host pending commit prevalidated");
            r.banks.transaction_generation = row.next_tx;
            r.banks.inactive_eligibility_generation =
                r.banks.active_eligibility_generation.checked_add(1).expect("eligibility generation prevalidated");
            r.logical_dispatch_generation = dispatch_generation.get();
            r.activity_sequence_cursor =
                r.activity_sequence_cursor.checked_add(1).expect("activity cursor prevalidated");
            r.brain_atp_q16 = work_receipts[i].atp_after_q16;
            r.last_completed_gpu_time_ns = completed_gpu_time_ns;
            r.last_activity =
                Some(ResidentActivity { throttle: activity_decisions[i].clone(), work: work_receipts[i].clone() });
            r.v11.record_gpu_recurrent_work(prepared_ticks[i].v11_work);
            r.pending_eligibility = Some(row.pending_receipt);
            r.pending_eligibility_record = Some(row.pending_record);
        }

        self.completed_dispatch_count = next_completed_dispatch_count;
        self.last_compact_readback_bytes = total_readback_bytes;
        self.next_dispatch_generation = next_dispatch_generation;
        self.completed_selection_count = next_completed_selection_count;
        self.completed_neural_timing = None;
        self.pending_inference_timing = Some(PendingInferenceTiming {
            dispatch_generation: dispatch_generation.get(),
            class_id_raw: timing_class_id,
            population: u32::try_from(batch.len()).map_err(|_| ERR_UNAVAIL)?,
            inference_timestamp_ticks,
        });
        Ok(prepared_ticks)
    }
}
