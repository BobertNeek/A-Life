//! One sensitized R86 cross. Observe the born child's ordinary GPU transactions
//! from birth. This short paired trace cannot establish a survival advantage.
use super::GpuLiveBrainRuntime as Runtime;
use alife_core::{BrainScaleTier, DecoderHeadKind, SensorProfile};
use alife_gpu_backend::{GpuBrainCheckpointParts as State, GpuClosedLoopBackend, GpuPhenotypeUpload};
use alife_world as world;
use serde::Serialize;
use serde_json::{json, Value};

// Share the exact genetics regression without exporting a gameplay fixture.
#[path = "../../../alife_world/src/headless/gestation/tests/garden.rs"]
mod garden;
use garden::CHILD;

const TICKS: usize = 8;

fn fast(s: &State) -> &[u32] {
    if s.active_weight_bank == 0 {
        &s.fast_bank_0_bits
    } else {
        &s.fast_bank_1_bits
    }
}

#[derive(Default, Serialize)]
struct Updates {
    sites: usize,
    changed: usize,
    at_positive_floor: usize,
    fast_delta_l1: f64,
    alpha_fast_delta_l1: f64,
}

impl Updates {
    fn observe(&mut self, old: f32, new: f32, alpha: f32, floor: f32) {
        let delta = (f64::from(new) - f64::from(old)).abs();
        self.sites += 1;
        self.changed += usize::from(old != new);
        self.at_positive_floor += usize::from(floor > 0. && new == floor);
        self.fast_delta_l1 += delta;
        self.alpha_fast_delta_l1 += f64::from(alpha).abs() * delta;
    }
}

// The shader credits the staged trace and commits it as the active bank.
// Zero trace rules out both credit terms. Nonzero trace alone cannot prove
// credit. Current action families are a separate view, including joint acts.
fn updates(upload: &GpuPhenotypeUpload, before: &State, after: &State, families: &[u32]) -> Value {
    let (recurrent, decoder) = if after.active_eligibility_bank == 0 {
        (&after.recurrent_eligibility_bank_0_bits, &after.decoder_eligibility_bank_0_bits)
    } else {
        (&after.recurrent_eligibility_bank_1_bits, &after.decoder_eligibility_bank_1_bits)
    };
    let mut all = Updates::default();
    let mut nonzero_rate = Updates::default();
    let mut zero_trace = Updates::default();
    let mut nonzero_trace = Updates::default();
    let mut selected = Updates::default();
    let mut other = Updates::default();
    for (i, site) in upload.synapse_learning_metadata.iter().enumerate() {
        let receptor = &upload.plasticity_receptors[site.receptor_index as usize];
        let old = f32::from_bits(fast(before)[i]);
        let new = f32::from_bits(fast(after)[i]);
        let observe = |group: &mut Updates| group.observe(old, new, upload.alpha[i], receptor.fast_min);
        observe(&mut all);
        if receptor.learning_rate != 0. || receptor.normalization_rate != 0. {
            observe(&mut nonzero_rate);
        }
        let traces = if site.decoder_metadata_local_or_max == u32::MAX {
            recurrent
        } else {
            let d = &upload.decoder_eligibility_metadata[site.decoder_metadata_local_or_max as usize];
            if !families.is_empty() && d.decoder_head == DecoderHeadKind::ActionCandidate.raw() {
                observe(if families.contains(&d.family) { &mut selected } else { &mut other });
            }
            decoder
        };
        let trace = f32::from_bits(traces[site.eligibility_local_index as usize]);
        assert!(trace.is_finite() && old.is_finite() && new.is_finite());
        observe(if trace == 0. { &mut zero_trace } else { &mut nonzero_trace });
    }
    assert!(nonzero_rate.sites > 0);
    json!({
        "all": all, "positive_floor_share": all.at_positive_floor as f64 / all.sites as f64,
        "nonzero_base_rate": nonzero_rate,
        "nonzero_base_rate_floor_share": nonzero_rate.at_positive_floor as f64 / nonzero_rate.sites as f64,
        "zero_trace": zero_trace, "nonzero_trace": nonzero_trace,
        "selected_action_family": selected, "other_action_families": other,
    })
}

fn play(world: world::HeadlessWorld, arm: &str) -> (GpuPhenotypeUpload, Vec<Value>) {
    let backend = GpuClosedLoopBackend::new_test_session().expect("physical GPU required");
    let seed = world.seed();
    let mut rt = Runtime::new_profiled(
        backend,
        world,
        seed,
        BrainScaleTier::Standard2048,
        SensorProfile::GroundedTerrainVisionV1,
    )
    .unwrap();
    assert_eq!(rt.session_authority().consumer(), super::GpuSessionConsumerKind::Gameplay);
    let handle = rt.handle_for(CHILD).unwrap();
    let upload = GpuPhenotypeUpload::try_from(rt.residents[&CHILD.raw()].phenotype.as_ref()).unwrap();
    let record = rt.world.organism_registry().get(CHILD).unwrap();
    assert_eq!(record.birth_tick(), rt.world.tick());
    let bounds = record.phenotype().brain_genome.plasticity_parameters().fast_bounds();
    assert!(upload.plasticity_receptors.iter().all(|r| (r.fast_min, r.fast_max) == bounds));
    let mut before = rt.backend.snapshot_brain(handle, rt.world.tick()).unwrap().into_parts();
    assert_eq!(before.organism_id, CHILD);
    assert_eq!(before.phenotype_hash, handle.phenotype_hash());
    assert!(before.pending_eligibility.is_none());
    assert_eq!(fast(&before).len(), upload.synapse_learning_metadata.len());
    assert!(!fast(&before).is_empty() && fast(&before).iter().all(|&b| f32::from_bits(b) == 0.));
    let supports_zero = upload
        .synapse_learning_metadata
        .iter()
        .filter(|s| {
            let r = &upload.plasticity_receptors[s.receptor_index as usize];
            r.fast_min <= 0. && r.fast_max >= 0.
        })
        .count();
    let gpu = rt.backend.hardware_receipt();
    println!(
        "prenatal_birth {}",
        json!({
            "arm":arm, "tick":rt.world.tick().raw(), "gpu":gpu.adapter_name, "api":gpu.backend_api,
            "zero_fast":fast(&before).len(), "sites_supporting_zero":supports_zero,
            "bounds":bounds, "policy":rt.activity_policy_digest(),
        })
    );
    let mut trace = Vec::with_capacity(TICKS);
    for _ in 0..TICKS {
        let rows = rt.tick().unwrap();
        assert_eq!(rt.world.tick().raw(), before.checkpoint_tick.raw() + 1);
        assert!(rt.last_eligibility_discard_receipts().is_empty());
        assert!(rt.last_pre_seal_discard_failures().is_empty());
        assert!(rt.last_post_seal_learning_failures().is_empty());
        assert_eq!(rt.last_gpu_authority_receipts().len(), rt.last_learning_receipts().len());
        for receipt in rt.last_gpu_authority_receipts() {
            receipt.validate().unwrap();
        }
        for &h in rt.handles.values() {
            assert!(rt.backend.pending_eligibility(h).unwrap().is_none());
            assert!(rt.retained_learning_recovery(h.organism_id()).is_none());
        }
        let row = rows.iter().find(|r| r.organism_id == CHILD).unwrap();
        let after = rt.backend.snapshot_brain(handle, rt.world.tick()).unwrap().into_parts();
        assert!(after.pending_eligibility.is_none());
        let receipt = rt.last_learning_receipts().iter().find(|r| r.handle == handle);
        if !row.patch_sealed {
            assert!(receipt.is_none() && fast(&before) == fast(&after));
            trace.push(json!({"tick":row.world_tick_before.raw(), "sealed":false}));
            before = after;
            continue;
        }
        let patch = rt.latest_sealed_patch_for(CHILD).unwrap();
        let receipt = receipt.unwrap();
        assert_eq!(row.learning_updates, 1);
        assert_eq!(Some(receipt.sequence_id.raw()), row.patch_sequence_id);
        assert_eq!(receipt.sequence_id, patch.header().sequence_id);
        assert_eq!(receipt.hardware_receipt_generation, rt.backend.hardware_receipt().generation);
        assert_eq!(receipt.input_fast_generation, before.active_weight_generation);
        assert_eq!(receipt.output_fast_generation, before.active_weight_generation + 1);
        assert_eq!(receipt.output_fast_generation, after.active_weight_generation);
        assert_eq!(receipt.output_eligibility_generation, after.active_eligibility_generation);
        assert_eq!(receipt.transaction_generation, after.learning_transaction_generation);
        assert_eq!(receipt.replay_journal_generation, after.replay_journal_generation);
        let perception = patch.pre_action().perception();
        let mut families = Vec::new();
        for c in perception.candidates() {
            if Some(c.action_id) == row.selected_action_id
                || row
                    .motor_execution
                    .iter()
                    .flat_map(|m| &m.channel_receipts)
                    .any(|r| r.command.primitive == c.action_id)
            {
                let family = u32::from(c.family.raw());
                if !families.contains(&family) {
                    families.push(family);
                }
            }
        }
        let channels: Vec<_> = row
            .motor_execution
            .iter()
            .flat_map(|m| &m.channel_receipts)
            .map(|r| json!([r.command.primitive.raw(), r.physical.target_entity.map(|t| t.raw()), r.physical.contact]))
            .collect();
        trace.push(json!({
            "tick":row.world_tick_before.raw(), "sealed":true, "seq":row.patch_sequence_id,
            "patch":patch.causal_digest().unwrap(),
            "perception":perception.base_digest().0, "families":families,
            "action":[row.selected_action_id.map(|a| a.raw()), row.target_entity.map(|t| t.raw()), channels],
            "outcome":[patch.outcome().outcome_tick.raw(), row.patch_success, patch.outcome().experienced_valence().raw()],
            "generation":after.active_weight_generation, "receipt_changed":receipt.fast_weights_changed,
            "updates":updates(&upload, &before, &after, &families),
        }));
        before = after;
    }
    (upload, trace)
}

#[test]
#[ignore = "requires a physical GPU and the R86 founder assets"]
fn prenatal_repair_paired_garden_gpu_learning() {
    let (control, repaired, _) = garden::birth_pair();
    let (a, left) = play(control, "control");
    let (b, right) = play(repaired, "repaired");
    assert!(a.genetic_weights == b.genetic_weights && a.alpha == b.alpha);
    assert!(a.synapse_learning_metadata == b.synapse_learning_metadata);
    assert!(a.decoder_eligibility_metadata == b.decoder_eligibility_metadata);
    assert_eq!(a.plasticity_receptors.len(), b.plasticity_receptors.len());
    assert!(a.plasticity_receptors.iter().any(|r| r.fast_min > 0.));
    for (old, new) in a.plasticity_receptors.iter().zip(&b.plasticity_receptors) {
        assert_eq!(*new, alife_gpu_backend::GpuPlasticityReceptorRecord { fast_min: new.fast_min, ..*old });
        assert!(new.fast_min <= 0. && new.fast_max >= 0.);
    }
    assert_eq!(left[0]["sealed"], true);
    assert_eq!(right[0]["sealed"], true);
    assert_eq!(left[0]["perception"], right[0]["perception"]);
    // Keep later divergence visible. Neither advantage nor a specific action
    // is a pass condition for this experiment.
    for (control, repaired) in left.iter().zip(&right) {
        assert_eq!(control["tick"], repaired["tick"]);
        println!(
            "prenatal_pair {}",
            json!({
                "control":control, "repaired":repaired,
                "matched_perception":control["perception"] == repaired["perception"] && !control["perception"].is_null(),
                "matched_action":control["action"] == repaired["action"] && !control["action"].is_null(),
                "matched_sealed_patch":control["patch"] == repaired["patch"] && !control["patch"].is_null(),
            })
        );
    }
}
