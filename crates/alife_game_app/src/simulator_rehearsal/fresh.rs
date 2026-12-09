//! Canonical scene setup shared by the runner and device-free admission tests.
use super::*;

pub(super) struct SetupContext {
    pub(super) founder: u64,
    pub(super) seed: u64,
    pub(super) rollout: u64,
}

#[derive(Debug, thiserror::Error)]
#[error("rehearsal fresh setup at {stage} (founder={founder}, scene={seed}, rollout={rollout}): {source}")]
struct SetupError {
    stage: &'static str,
    founder: u64,
    seed: u64,
    rollout: u64,
    #[source]
    source: Box<dyn std::error::Error>,
}

impl SetupContext {
    pub(super) fn stage<T, E>(
        &self,
        stage: &'static str,
        result: std::result::Result<T, E>,
    ) -> Result<T>
    where
        E: Into<Box<dyn std::error::Error>>,
    {
        result.map_err(|source| {
            Box::new(SetupError {
                stage,
                founder: self.founder,
                seed: self.seed,
                rollout: self.rollout,
                source: source.into(),
            }) as Box<dyn std::error::Error>
        })
    }
}

pub(super) fn prepare_scene(
    asset: &FoundationWeightAsset,
    context: &SetupContext,
) -> Result<(alife_world::CanonicalNewGame, WorldEntityId)> {
    let mut config = context.stage(
        "new-game configuration",
        alife_world::CanonicalNewGameConfig::phase3(context.seed, 1),
    )?;
    config.brain_class = BrainScaleTier::Standard2048;
    config.founder_seed_base = context.founder;
    config.sensor_profile = asset.manifest().sensor_profile();
    let mut game = context.stage(
        "canonical founder construction",
        alife_world::create_canonical_new_game_with_n2048_candidate(&config, asset),
    )?;
    context.stage(
        "grounded terrain admission",
        crate::foundation_training::ground_foundation_training_world(&mut game.world),
    )?;
    let scenario = context.stage(
        "feeding scene preparation",
        crate::configure_foundation_scenario(
            &mut game.world,
            context.seed,
            Some(crate::FoundationTeacherLesson::GrabFood),
            None,
            true,
        ),
    )?;
    Ok((game, scenario.food))
}
