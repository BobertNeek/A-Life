use super::*;
use alife_core::{CompiledSynapseKind, DecoderHeadKind, N4096ResearchLayoutV1, SpeechDecoderLayoutV1};

fn source_brain(source: &ResearchSource) -> BrainPhenotype {
    PhenotypeCompiler::compile_validated(&source.compiler_inputs, &BrainCapacityClass::n2048()).unwrap()
}

#[test]
fn certified_r86_remaps_all_references_and_preserves_actual_behavior() {
    let source = r86_source().unwrap();
    let p = source_brain(&source);
    let bundle = source.migrate().unwrap();
    let g = &bundle.growth;
    assert_eq!(g.source_foundation_digest, source.compiler_inputs.n2048_candidate_asset().unwrap().digest());
    let receipt = &g.migration.receipt;
    let map = &receipt.source_to_target_neurons;
    let q = &g.migration.phenotype;
    assert_ne!(receipt.source_hash, receipt.target_hash);
    assert!(!receipt.promoted);
    assert!(g.sealed_brain.is_none() && g.trainer_checkpoint.is_none());
    let a = &source.v11_checkpoint;
    let b = &g.v11_checkpoint;
    let germline = bundle.carried_wiring.as_ref().unwrap();
    assert_eq!(germline.dendritic_branches, b.dendritic_branches);
    assert_eq!(germline.vnext_config, b.vnext_config);
    assert_eq!(germline.vnext_sparse_edges, b.vnext_sparse_edges);
    assert_eq!(a.dendritic_branches.branches().len(), 512);
    assert_eq!(b.dendritic_branches.branches().len(), 512);
    let mut taps = 0;
    for (old, new) in a.dendritic_branches.branches().iter().zip(b.dendritic_branches.branches()) {
        assert_eq!(map[old.target as usize], new.target);
        assert_eq!(old.threshold.to_bits(), new.threshold.to_bits());
        assert_eq!(old.output_gain.to_bits(), new.output_gain.to_bits());
        assert_eq!(old.inputs.len(), new.inputs.len());
        for (x, y) in old.inputs.iter().zip(&new.inputs) {
            assert_eq!(map[x.source as usize], y.source);
            assert_eq!(x.weight.to_bits(), y.weight.to_bits());
            taps += 1;
        }
    }
    assert_eq!(taps, 2092);
    assert_eq!(a.vnext_sparse_edges.len(), 18);
    assert_eq!(b.vnext_sparse_edges.len(), 18);
    for (x, y) in a.vnext_sparse_edges.iter().zip(&b.vnext_sparse_edges) {
        assert_eq!((map[x.source as usize], map[x.target as usize]), (y.source, y.target));
        assert_eq!((x.route, x.weight.to_bits()), (y.route, y.weight.to_bits()));
    }
    assert_eq!((b.vnext_config.kv_write_gate_neuron, b.vnext_config.kv_reset_gate_neuron), (3248, 3249));
    assert_eq!(a.vnext_kv_scratchpad, b.vnext_kv_scratchpad);
    assert_eq!(g.probe.ticks, 6);
    assert!(g.probe.nonzero_inherited_activations > 0);
    assert!(g.probe.nonzero_memory_readouts > 0);
    assert_eq!(g.probe.candidate_logits, 48);
    assert_eq!(g.probe.unclamped_memory_readouts, 48);
    assert_eq!(g.probe.speech_payloads_compared, 6);
    assert!(g.probe.kv_updates > 0 && g.probe.dendritic_work > 0);
    assert_eq!(g.probe.max_anchor_error, 0.);
    assert_eq!(g.probe.max_reserve_activation, 0.);
    assert!(GpuLiveTopologyCheckpointV1::recompile_for_phenotype(q, b.clone()).is_err());

    // Keep the same shapes and valid gate IDs but deliberately address the old
    // packed write gate. The execution comparison must catch the silent error.
    let mut wrong = b.clone();
    wrong.vnext_config.kv_write_gate_neuron = a.vnext_config.kv_write_gate_neuron;
    let old = Layout::new(&p, GpuLiveTopologyCheckpointV1::recompile_for_phenotype(&p, a.clone()).unwrap()).unwrap();
    let bad = Layout::new(q, GpuLiveTopologyCheckpointV1::recompile_n4096_research(q, wrong).unwrap()).unwrap();
    let before = probe::evaluate(&old, None, None).unwrap();
    let after = probe::evaluate(&bad, None, None).unwrap();
    assert!(probe::compare(&before, &after, receipt).is_err());
    // Matching outputs alone cannot certify a dormant reserve or identical
    // raw readouts. Inject both faults independently into an otherwise valid trace.
    let valid = Layout::new(q, GpuLiveTopologyCheckpointV1::recompile_n4096_research(q, b.clone()).unwrap()).unwrap();
    let mut trace = probe::evaluate(&valid, None, None).unwrap();
    probe::compare(&before, &trace, receipt).unwrap();
    let spare = (0..4096_u32).find(|n| !map.contains(n)).unwrap() as usize;
    trace.activations[0][spare] = f32::EPSILON;
    assert!(probe::compare(&before, &trace, receipt).is_err());
    trace.activations[0][spare] = 0.;
    trace.memory[0][0] += 0.5;
    assert!(probe::compare(&before, &trace, receipt).is_err());

    // Drive the real speech consumer with a known 8-bit token and an open
    // emission gate for all six steps. Silence alone is insufficient evidence.
    let emit = |brain: &BrainPhenotype| {
        let input = brain.candidate_decoder().motor_start() + SpeechDecoderLayoutV1::MOTOR_SOURCE_OFFSET;
        let output = brain.candidate_decoder().motor_start() + SpeechDecoderLayoutV1::MOTOR_TARGET_OFFSET;
        let mut act = vec![0.; brain.neuron_count() as usize];
        act[input as usize] = 1.;
        let mut w = vec![0.; brain.synapses().len()];
        for (i, s) in brain.synapses().iter().enumerate() {
            if matches!(s.kind(), CompiledSynapseKind::Decoder(c) if c.head() == DecoderHeadKind::SpeechPayload)
                && s.source() == input
                && matches!(s.target() - output, 1 | 8 | 10 | 13 | 15 | 16)
            {
                w[i] = 1.;
            }
        }
        crate::cpu::input::decode_speech_weights(brain, &w, &act, &vec![0.; w.len()]).unwrap().unwrap()
    };
    let payload = emit(&p);
    assert_eq!(payload, emit(q));
    assert_eq!(payload.tokens.iter().map(|t| t.raw()).collect::<Vec<_>>(), vec![0xa5; 6]);
}

#[test]
fn detached_v5_keeps_physical_banks_masks_replay_and_optimizer_state() {
    let source = rich_fixture().unwrap();
    let input = serde_json::to_vec(&source).unwrap();
    let reloaded = ResearchSource::decode(&input).unwrap();
    assert_eq!(serde_json::to_vec(&reloaded).unwrap(), input);
    let bundle = reloaded.migrate().unwrap();
    let g = &bundle.growth;
    let a = &source.v11_checkpoint;
    let b = &g.v11_checkpoint;
    assert_eq!(g.optimizer_probe.as_ref().unwrap().max_anchor_error, 0.);
    assert_eq!(g.optimizer_probe.as_ref().unwrap().max_reserve_activation, 0.);
    assert!(bundle.carried_wiring.is_none());
    let template = g.migration.phenotype.cognitive_architecture().inherited_wiring().unwrap();
    assert!(b.vnext_sparse_edges.len() > template.vnext_sparse_edges.len());
    assert!(a.structural.candidate_count() > 0);
    assert_eq!(a.structural.candidate_count(), b.structural.candidate_count());
    assert_eq!(b.structural.connection_count(), 1);
    assert_eq!(a.work, b.work);
    assert_eq!(a.vnext_kv_scratchpad, b.vnext_kv_scratchpad);
    assert!(b.vnext_kv_scratchpad.iter().any(|&x| x != 0.));
    let receipt = &g.migration.receipt;
    let map = &receipt.source_to_target_neurons;
    let mapped = a.structural.connections().map(|(s, t, w)| (map[s as usize], map[t as usize], w));
    assert!(mapped.eq(b.structural.connections()));
    // Inspect the serialized structural state independently of its transport.
    // Region keys describe a local search budget. Connection keys are neurons.
    let old_structural = serde_json::to_value(&a.structural).unwrap();
    let new_structural = serde_json::to_value(&b.structural).unwrap();
    for group in ["candidates", "connections"] {
        for (key, rows) in old_structural[group].as_object().unwrap() {
            let id = if group == "connections" { map[key.parse::<usize>().unwrap()].to_string() } else { key.clone() };
            let mut expected = rows.clone();
            for edge in expected.as_array_mut().unwrap() {
                for field in ["source", "target"] {
                    let index = edge[field].as_u64().unwrap() as usize;
                    edge[field] = serde_json::json!(map[index]);
                }
            }
            assert_eq!(new_structural[group][&id], expected);
        }
    }
    let p = source_brain(&source);
    let q = &g.migration.phenotype;
    assert_eq!(q.cognitive_architecture().schema_version(), 5);
    assert_eq!(q.candidate_decoder().memory_channel().unwrap().max_candidate_gain(), 0.3125);
    let mask = source.framework_mask.as_ref().unwrap();
    let carried = bundle.carried_mask.as_ref().unwrap();
    for (name, group) in &mask.protected_neurons {
        assert_eq!(carried.protected_neurons[name], group.iter().map(|&n| map[n as usize]).collect::<Vec<_>>());
    }
    let inherited = &receipt.source_to_target_synapses;
    let locked = mask.permissions(&p, false).unwrap();
    let steering = mask.permissions(&p, true).unwrap();
    assert!(steering.trainable_count() > locked.trainable_count());
    assert!(p
        .synapses()
        .iter()
        .enumerate()
        .any(|(i, s)| s.target() == 1777 && !locked.is_trainable(i) && steering.is_trainable(i)));
    assert!(p
        .synapses()
        .iter()
        .enumerate()
        .filter(|(_, s)| s.target() == 1776)
        .all(|(i, _)| !steering.is_trainable(i)));
    for (x, y) in mask.protected_decoder_edits.iter().zip(&carried.protected_decoder_edits) {
        assert_eq!(inherited[x.index as usize], y.index);
        assert_eq!(x.source.map(|n| map[n as usize]), y.source);
        assert_eq!(x.target.map(|n| map[n as usize]), y.target);
        assert_eq!(x.lock, y.lock);
    }
    for steer in [false, true] {
        let old = mask.permissions(&p, steer).unwrap();
        let next = carried.permissions(q, steer).unwrap();
        let frozen = bundle.cumulative_mask.permissions(q, steer).unwrap();
        assert!(frozen.trainable_count() > 0);
        for (i, &j) in inherited.iter().enumerate() {
            assert_eq!(old.is_trainable(i), next.is_trainable(j as usize));
            assert!(!frozen.is_trainable(j as usize));
        }
    }
    let u = source.trainer_checkpoint.as_ref().unwrap();
    let v = g.trainer_checkpoint.as_ref().unwrap();
    assert_eq!(u.source_foundation_digest, v.source_foundation_digest);
    assert_eq!(u.optimizer_step, v.optimizer_step);
    assert!(v.update_ages.contains(&16_777_217));
    let mut reserve = vec![true; v.weights.len()];
    for (i, &j) in inherited.iter().enumerate() {
        let j = j as usize;
        reserve[j] = false;
        assert_eq!(u.weights[i].to_bits(), v.weights[j].to_bits());
        assert_eq!(u.first_moment[i].to_bits(), v.first_moment[j].to_bits());
        assert_eq!(u.second_moment[i].to_bits(), v.second_moment[j].to_bits());
        assert_eq!(u.update_ages[i], v.update_ages[j]);
        assert_eq!(u.stage_mask.is_trainable(i), v.stage_mask.is_trainable(j));
    }
    for (j, fresh) in reserve.into_iter().enumerate() {
        if fresh {
            assert_eq!(
                (v.weights[j].to_bits(), v.first_moment[j].to_bits(), v.second_moment[j].to_bits(), v.update_ages[j]),
                (0, 0, 0, 0)
            );
            assert!(!v.stage_mask.is_trainable(j));
        }
    }
    let sealed = g.sealed_brain.as_ref().unwrap();
    assert_eq!(sealed.parts.activation_b_bits.len(), 4096);
    assert_eq!(sealed.parts.fast_bank_1_bits.len(), 65537);
    assert!(sealed.parts.fast_bank_1_bits.contains(&(-1.0_f32 / 512.).to_bits()));
    assert_eq!(sealed.parts.replay_journal_event_count, 2);
    assert_eq!(sealed.parts.last_learning_replay_key.as_ref().unwrap().phenotype_hash, q.phenotype_hash());
    assert_eq!(sealed.parts.replay_events, source.sealed_brain.as_ref().unwrap().parts.replay_events);
    assert!(sealed.parts.replay_spans.iter().all(|s| s.sample_count == 2));
    let bytes = serde_json::to_vec(g).unwrap();
    assert_eq!(serde_json::to_vec(&serde_json::from_slice::<ResearchGrowth>(&bytes).unwrap()).unwrap(), bytes);
}

#[test]
fn malformed_framework_and_silent_field_loss_are_rejected() {
    let s = r86_source().unwrap();
    let p = source_brain(&s);
    let g = PhenotypeGrowthMigration::compile_n2048_to_n4096(&p, &s.compiler_inputs).unwrap();
    let mut mask = FrameworkMask::empty();
    mask.protected_neurons.insert("everything".into(), (0..2048).collect());
    assert_eq!(mask.permissions(&p, false).unwrap().trainable_count(), 0);
    assert!(StageTrainableMask::from_framework_mask_json(&p, &serde_json::to_string(&mask).unwrap()).is_err());
    mask.remap(&p, &g).unwrap();
    mask.protected_neurons.insert("bad".into(), vec![2048]);
    assert!(mask.remap(&p, &g).is_err());
    for (id, source, lock) in [(32768, None, "freeze"), (0, Some(2048), "freeze"), (0, None, "unfreeze")] {
        let mut mask = FrameworkMask::empty();
        mask.protected_decoder_edits.push(ProtectedEdit { index: id, source, target: None, lock: Some(lock.into()) });
        assert!(mask.remap(&p, &g).is_err());
    }
    for json in [
        r#"{"schema":"qualia.framework_mask.v1","protected_neurons":{"a":[7],"a":[8]}}"#,
        r#"{"schema":"qualia.framework_mask.v1","protected_neurons":{"a":[-1]}}"#,
        r#"{"schema":"qualia.framework_mask.v1","protected_decoder_edits":[{"index":0,"unknown_id":1}]}"#,
    ] {
        assert!(serde_json::from_str::<FrameworkMask>(json).is_err());
    }
    let mut raw = serde_json::to_value(&s).unwrap();
    let mut unsupported = raw.clone();
    unsupported["compiler_inputs"]["genome"]["cognitive_architecture"]["schema_version"] = serde_json::json!(6);
    assert!(ResearchSource::decode(&serde_json::to_vec(&unsupported).unwrap()).is_err());
    raw["v11_checkpoint"]["vnext_config"]["future_gate_neuron"] = serde_json::json!(1024);
    assert!(ResearchSource::decode(&serde_json::to_vec(&raw).unwrap()).is_err());
}

#[test]
fn invalid_v11_or_unsealed_snapshots_cannot_be_silently_repaired() {
    let s = rich_fixture().unwrap();
    let anchors = N4096ResearchLayoutV1::neuron_anchors();
    let cp = &s.v11_checkpoint;
    let reject = |edit: fn(&mut GpuV11Checkpoint)| {
        let mut bad = cp.clone();
        edit(&mut bad);
        assert!(bad.transport_growth_topology(&anchors, 4096).is_err());
    };
    reject(|c| c.schema_version += 1);
    reject(|c| {
        let e = c.sparse_spans[0].edges[0];
        c.pending_lifetime_synapse = Some(alife_gpu_backend::AddLifetimeSynapse {
            source: e.source,
            target: e.target,
            route: e.route,
            initial_weight: e.weight,
            evidence: alife_core::CoactivationEvidence {
                source: e.source,
                target: e.target,
                region: e.route as u16,
                coactivation: 1,
                eligibility: 0,
                concept_gap_support: 0,
            },
        });
    });
    reject(|c| c.vnext_sparse_edges.swap(0, 1));
    reject(|c| c.vnext_kv_scratchpad.clear());
    reject(|c| c.sparse_spans[0].edges[0].weight += 0.5);
    reject(|c| c.sparse_spans.clear());
    reject(|c| c.vnext_sparse_edges[0].source = 2048);
    assert!(cp.transport_growth_topology(&anchors[..2047], 4096).is_err());
    assert!(cp.transport_growth_topology(&anchors, 2048).is_err());
    let mut bad_bits = s.sealed_brain.as_ref().unwrap().parts.clone();
    bad_bits.fast_bank_1_bits[51] = (-0.0_f32).to_bits();
    assert!(matches!(
        alife_gpu_backend::GpuBrainCheckpointSnapshot::try_from_parts(bad_bits),
        Err(alife_core::ScaffoldContractError::NonFiniteFloat)
    ));
    let mut corrupt = s.clone();
    corrupt.sealed_brain.as_mut().unwrap().parts.fast_bank_0_bits[0] ^= 1;
    assert!(corrupt.migrate().is_err());
    let mut corrupt = s.clone();
    corrupt.v11_checkpoint.vnext_kv_scratchpad[0] += 0.25;
    assert!(corrupt.migrate().is_err());
    let mut corrupt = s.clone();
    corrupt.trainer_checkpoint.as_mut().unwrap().update_ages[0] = u32::MAX;
    assert!(corrupt.migrate().is_err());
    let mut corrupt = s;
    corrupt.schema = "qualia.n2048_research_source.v2".into();
    assert!(corrupt.migrate().is_err());
}

#[test]
fn device_free_slot_plan_packs_the_full_extension_capacity_of_each_tier() {
    use alife_core::{DendriticBranch, DendriticBranchSet, DendriticInputRef};
    use alife_gpu_backend::GpuV11SparseEdge;

    let mut source = r86_source().unwrap();
    let mut rows = source.v11_checkpoint.dendritic_branches.branches().to_vec();
    let id = (0..2048).find(|&n| !rows.iter().any(|b| b.target == n)).unwrap();
    rows.push(DendriticBranch::new(id, 0.0, 1., vec![DendriticInputRef::new(0, 0.25).unwrap()]).unwrap());
    source.v11_checkpoint.dendritic_branches = DendriticBranchSet::new(rows).unwrap();
    // 513 fits the slot but exceeds the R86 genome's actual allowance.
    let err = source.migrate().err().unwrap();
    assert!(err.to_string().contains("exceed the inherited allowance"));

    // Use a distinct procedural genome authorized for both full reservoirs.
    let inputs = &source.compiler_inputs;
    let mut params = serde_json::to_value(inputs.genome().cognitive_architecture()).unwrap();
    params["dendritic_branch_capacity"] = serde_json::json!(4096);
    let genome = inputs.genome().clone().with_cognitive_architecture(serde_json::from_value(params).unwrap()).unwrap();
    let cap = BrainCapacityClass::n2048();
    let inputs =
        PhenotypeCompilerInputs::try_new(genome, &cap, inputs.development().clone(), inputs.sensor_profile()).unwrap();
    let p = PhenotypeCompiler::compile_validated(&inputs, &cap).unwrap();
    let grown = PhenotypeGrowthMigration::compile_n2048_to_n4096(&p, &inputs).unwrap();
    for (brain, branches, edges) in [(&p, 4096, 1024), (&grown.phenotype, 8192, 2048)] {
        let n = brain.neuron_count();
        assert_eq!(u32::from(brain.cognitive_architecture().dendritic_branch_capacity()), branches);
        let mut cp = if n == 2048 {
            source.v11_checkpoint.clone()
        } else {
            source.v11_checkpoint.transport_growth_topology(&grown.receipt.source_to_target_neurons, n).unwrap()
        };
        // Fill both the branch descriptor and the input-tap reservoirs.
        let rows = (0..branches)
            .map(|i| {
                let taps = (0..32).map(|k| DendriticInputRef::new((i + k) % n, 0.25).unwrap()).collect();
                DendriticBranch::new(i / 2, 0.0, 1., taps).unwrap()
            })
            .collect();
        cp.dendritic_branches = DendriticBranchSet::new_for_neuron_count(n, rows).unwrap();
        cp.vnext_sparse_edges =
            (0..edges).map(|i| GpuV11SparseEdge { source: n - 1 - i, target: i, route: 0, weight: 0.125 }).collect();
        let compile = |state| {
            if n == 2048 {
                GpuLiveTopologyCheckpointV1::recompile_for_phenotype(brain, state)
            } else {
                GpuLiveTopologyCheckpointV1::recompile_n4096_research(brain, state)
            }
        };
        let plan = compile(cp.clone()).unwrap();
        assert_eq!(plan.v11_checkpoint, cp);
        cp.vnext_sparse_edges.push(GpuV11SparseEdge { source: 7, target: n - 1, route: 1, weight: 0.125 });
        assert!(compile(cp).is_err());
    }
}
