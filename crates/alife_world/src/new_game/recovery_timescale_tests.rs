//! Fixed biology-only fixtures. Commands are scripted, never neural choices.
use super::*;
use crate::*;
use alife_core::*;

const SEED: u64 = 0x0343_4D31_4658_0001;
const SUBJECT: OrganismId = OrganismId(1);
// Historical window for comparing recovery chemistry.

#[test]
fn inherited_lifespan_spans_ten_to_sixty_active_minutes() {
    let game = fresh(false);
    let founder = subject(&game.world);
    let body = &founder.biochemistry().body;
    for (scale, ticks) in [(0.0, 12_000), (0.475, 40_500), (1.0, 72_000)] {
        let mut phenotype = founder.phenotype().clone();
        phenotype.body.lifespan_scale = scale;
        assert_eq!(
            PassiveBodyUpkeepPolicy::reference_lifespan_ticks(&phenotype),
            ticks
        );
        assert!(!PassiveBodyUpkeepPolicy::is_terminal(
            body,
            ticks - 1,
            &phenotype
        ));
        assert!(!PassiveBodyUpkeepPolicy::is_terminal(
            body, ticks, &phenotype
        ));
    }
}

#[test]
fn mature_organs_wear_repair_and_fail_under_different_living_conditions() {
    let game = fresh(false);
    let phenotype = subject(&game.world).phenotype();
    let reference = PassiveBodyUpkeepPolicy::reference_lifespan_ticks(phenotype);
    let onset = Tick(reference / 4);
    let initial = BiochemistryState::new_with_age(phenotype, onset, onset).unwrap();
    let mut times = Vec::new();
    for heat in [0.0, 0.20] {
        let mut biology = initial;
        let mut reopened = false;
        let mut death = None;
        for age in (onset.raw() + 12..=reference * 2).step_by(12) {
            // Supply both bodies identically. The second life repeatedly encounters heat.
            let event = BodyEventDelta {
                nutrition: 0.25,
                temperature_stress: heat,
                ..BodyEventDelta::zero()
            };
            biology = biology
                .advance_with_age(Tick(age), Tick(age), event, phenotype)
                .unwrap();
            if !reopened && age >= reference * 3 / 4 {
                let restored: BiochemistryState =
                    serde_json::from_slice(&serde_json::to_vec(&biology).unwrap()).unwrap();
                assert_eq!(restored, biology);
                let organ = biology.body.organ(OrganKind::Digestive);
                assert!(organ.integrity > 0.0 && organ.integrity < 1.0);
                assert!(
                    organ.repair_capacity
                        < initial.body.organ(OrganKind::Digestive).repair_capacity
                );
                biology = restored;
                reopened = true;
            }
            if PassiveBodyUpkeepPolicy::body_has_failed(&biology.body) {
                death = Some(age);
                break;
            }
        }
        assert!(reopened);
        let age = death.expect("organ or energy failure within the simulated life");
        println!(
            "SENESCENCE heat={heat} final_age={age} energy={} health={}",
            biology.body.energy, biology.body.health
        );
        times.push(age);
    }
    assert!(
        times[1] < times[0],
        "sustained heat must shorten the fed life"
    );
}

fn fresh(calibrated: bool) -> CanonicalNewGame {
    let config = CanonicalNewGameConfig::phase3(SEED, 1).unwrap();
    if calibrated {
        create_canonical_new_game_with_recovery_timescale_research_v1(&config).unwrap()
    } else {
        create_canonical_new_game_with_awake_rest_research_v1(&config).unwrap()
    }
}
fn subject(world: &HeadlessWorld) -> &WorldOrganismRecord {
    world.organism_registry().get(SUBJECT).unwrap()
}
