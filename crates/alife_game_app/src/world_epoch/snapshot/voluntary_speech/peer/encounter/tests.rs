//! Synthetic CPU fixtures only. No restore, learner, GPU dispatch or reported observations.
use super::super::{compare, placement::Plan};
use super::*;
use alife_core::{
    BrainCapacityClass, Confidence, CreatureGenome, FoundationGeneticIdentity, LanguageTokenId, SpeechActKind,
    SpeechMotorPayload, Tick, UtteranceId,
};
use alife_world::{HeadlessScenarioBuilder, TerrainData, WorldOrganismRecord, WorldTerrain};

fn fixture() -> Result<HeadlessWorld> {
    let mut w = HeadlessScenarioBuilder::new(921)
        .agent("source", SPEAKER, Vec3f::ZERO)
        .agent("other", OrganismId(24), Vec3f::new(-12., 0., 0.))
        .agent("peer", OrganismId(23), Vec3f::new(12., 0., 0.))
        .obstacle("between landings", Vec3f::new(6., 0., 0.), 0.5)
        .build()?;
    let data = TerrainData {
        width: 33,
        depth: 33,
        origin_x: -16.,
        origin_z: -16.,
        spacing: 1.,
        heights: vec![0.; 33 * 33],
        obstacles: Vec::new(),
        water_level: None,
    };
    w.attach_terrain_in_place(WorldTerrain::new(data, Default::default())?)?;
    for (id, entity) in w.organism_entity_ids() {
        let foundation = FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N2048_ID)?;
        let genome = CreatureGenome::early_mammal_founder(921 + id.raw(), foundation)?;
        let phenotype = genome.express()?;
        w.register_organism_record(WorldOrganismRecord::newborn(id, entity, genome, phenotype, Tick::ZERO).unwrap())?;
    }
    Ok(w)
}

fn moved(w: &HeadlessWorld, plan: &Plan, at: Vec3f) -> Result<HeadlessWorld> {
    let mut trial = w.clone();
    trial.begin_player_hold(plan.entity)?;
    trial.move_player_hold(at)?;
    assert_eq!(trial.release_player_hold()?, Some(plan.entity));
    plan.verify(w, &trial, at)?;
    Ok(trial)
}

#[test]
fn tie_breaks_by_id_and_both_sites_avoid_a_blocked_route() -> Result<()> {
    let mut w = fixture()?;
    let plan = Plan::select(&w)?;
    assert_eq!(plan, Plan::select(&fixture()?)?);
    assert_eq!(plan.listener, OrganismId(23));
    assert_ne!(plan.far.z, 0.);
    assert_eq!(w.grounded_unladen_endpoint(plan.near, plan.far), Some(plan.far));
    let trial = moved(&w, &plan, plan.near)?;
    assert!(plan.verify(&w, &trial, plan.far).is_err());
    assert!(w.lead_by_hand(plan.entity, Vec3f::ZERO));
    assert!(Plan::select(&w).is_err());
    Ok(())
}

#[test]
fn a_peer_already_carrying_something_is_skipped_with_grip_intact() -> Result<()> {
    use alife_core::{ActionCommand, ActionTarget, DurationTicks, Intensity};
    let mut w = fixture()?;
    let first = Plan::select(&w)?;
    let toy = w.spawn_toy("held", Vec3f::new(12.7, 0., 0.), true)?;
    let grab = ActionCommand::structured(
        first.listener,
        alife_world::HeadlessActionIds::GRAB,
        ActionKind::Interact,
        ActionTarget::new(Some(toy), None),
        Intensity::new(1.)?,
        DurationTicks::new(1),
        Confidence::new(1.)?,
        0,
        None,
        None,
        None,
    )?;
    assert!(w.apply_command(&grab)?.execution.succeeded);
    w.try_advance_tick()?;
    let plan = Plan::select(&w)?;
    assert_eq!(plan.listener, OrganismId(24));
    let near = moved(&w, &plan, plan.near)?;
    assert_eq!(near.entity(toy).unwrap().carried_by, Some(first.listener));
    Ok(())
}

// Explicit test input to the CPU world only. This helper is never used by a trial.
fn sound(w: &mut HeadlessWorld, id: OrganismId, uid: u64) -> Result<AudibleUtterance> {
    let words = vec![LanguageTokenId::new(8)?, LanguageTokenId::new(1)?];
    let payload = SpeechMotorPayload::try_new(SpeechActKind::Declare, words, Confidence::new(0.75)?)?;
    let voice = w.emit_creature_utterance(UtteranceId::new(uid)?, id, None, payload)?;
    w.try_advance_tick()?;
    Ok(voice)
}

#[test]
fn only_near_has_a_fresh_ordered_cue_and_preview_never_counts_as_a_seal() -> Result<()> {
    let w = fixture()?;
    let plan = Plan::select(&w)?;
    let edge = Vec3f::new(0., 0., DEFAULT_SPEECH_HEARING_RADIUS);
    for (at, count) in [(None, 0), (Some(plan.near), 2), (Some(edge), 0), (Some(plan.far), 0)] {
        let mut trial = if let Some(p) = at { moved(&w, &plan, p)? } else { w.clone() };
        let mut call = Frame::before(&trial, plan.listener, true)?;
        let voice = sound(&mut trial, SPEAKER, 1)?;
        call.speaker.as_mut().unwrap().emitted = Some(voice.clone());
        let signature = trial.canonical_signature_digest()?;
        let mut next = Frame::before(&trial, plan.listener, false)?;
        let receiver = next.listener.as_mut().unwrap();
        receiver.phase_after = Some(SleepPhase::Awake);
        let words = receiver.draft.as_ref().unwrap();
        assert_eq!(slots(words, &voice), count);
        if count > 0 {
            assert_eq!(words.iter().map(|w| w.token_id).collect::<Vec<_>>(), [8, 1]);
        }
        assert_eq!(trial.canonical_signature_digest()?, signature);
        assert_eq!(next.cue_mismatch_tick(), None);
        let row = &exchanges(&[call, next])[0];
        assert_eq!(row["in_range"], count > 0);
        assert_eq!(row["draft_tokens"], count);
        assert_eq!(row["listener_status"], "no_seal");
        assert!(row["sealed_tokens"].is_null());
        assert!(row["call_on_hearing_tick"].is_null());
    }
    Ok(())
}

#[test]
fn temporal_join_needs_the_exact_voice_and_censors_instead_of_counting_misses() -> Result<()> {
    let base = fixture()?;
    let plan = Plan::select(&base)?;
    let mut w = moved(&base, &plan, plan.near)?;
    let mut a = Frame::before(&w, plan.listener, true)?;
    a.speaker.as_mut().unwrap().emitted = Some(sound(&mut w, SPEAKER, 1)?);
    let mut b = Frame::before(&w, plan.listener, false)?;
    b.listener.as_mut().unwrap().emitted = Some(sound(&mut w, plan.listener, 2)?);
    let mut c = Frame::before(&w, plan.listener, false)?;
    // Synthetic reporting rows exercise the join without claiming a real decision.
    for actor in [b.listener.as_mut().unwrap(), c.speaker.as_mut().unwrap()] {
        actor.sealed_hearing = actor.draft.clone();
    }
    let mut frames = [a, b, c];
    assert_eq!(frames[1].cue_mismatch_tick(), None);
    let row = &exchanges(&frames)[0];
    assert_eq!(row["sealed_tokens"], 2);
    assert_eq!(row["call_on_hearing_tick"], 2);
    assert_eq!(row["sealed_tokens_back"], 2);
    assert_eq!(exchanges(&frames[..1])[0]["listener_status"], "window_end");
    assert!(exchanges(&frames[..2])[0]["sealed_tokens_back"].is_null());
    let receiver = frames[1].listener.as_mut().unwrap();
    for word in receiver.sealed_hearing.as_mut().unwrap() {
        word.utterance_id = UtteranceId::new(3)?;
    }
    assert_eq!(frames[1].cue_mismatch_tick(), Some(1));
    assert!(exchanges(&frames)[0]["call_on_hearing_tick"].is_null());
    let receiver = frames[1].listener.as_mut().unwrap();
    receiver.sealed_hearing = None;
    receiver.phase_after = Some(SleepPhase::Awake);
    receiver.body_sleeping = true;
    assert_eq!(exchanges(&frames)[0]["listener_status"], "sleep_without_seal");
    frames[1].listener = None;
    assert_eq!(exchanges(&frames)[0]["listener_status"], "retired");
    Ok(())
}

#[test]
fn changed_or_absent_calls_are_results_and_ids_are_local_to_each_arm() -> Result<()> {
    let reference = json!({"frames":[{
        "tick":9, "speaker":{"emitted":{"utterance_id":4,"tokens":[8,1]}},
        "listener":{"decision":{"action_id":101, "success":true}}
    }]});
    let mut trial = reference.clone();
    trial["frames"][0]["speaker"]["emitted"]["utterance_id"] = json!(10);
    trial["frames"][0]["listener"]["decision"]["hearing_prompt_flags"] = json!(4);
    assert!(compare(&reference, &trial)?["first_speaker_call_change"].is_null());
    assert!(compare(&reference, &trial)?["first_listener_action_or_outcome_change"].is_null());
    trial["frames"][0]["listener"]["decision"]["success"] = json!(false);
    assert_eq!(compare(&reference, &trial)?["first_listener_action_or_outcome_change"], 9);
    trial["frames"][0]["speaker"]["emitted"]["tokens"] = json!([1, 8]);
    assert_eq!(compare(&reference, &trial)?["first_speaker_call_change"], 9);
    trial["frames"][0]["speaker"]["emitted"] = Value::Null;
    assert_eq!(compare(&reference, &trial)?["first_speaker_call_change"], 9);
    Ok(())
}
