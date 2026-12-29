//! After the offer, watch real choices, inspect the result, then try both
//! ways out of the Continue warning on this disposable save.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Watch,
    Pause,
    Inspect,
    Menu { retry: bool },
    Warning { retry: bool },
    Loaded,
    Back,
}

fn visible(w: &mut World, matches: impl Fn(&str) -> bool) -> bool {
    w.query::<(&Text, &InheritedVisibility)>().iter(w).any(|(t, v)| v.get() && matches(&t.0))
}

fn saved(w: &World) -> String {
    std::fs::read_to_string(w.resource::<Run>().folder.join("state.json")).unwrap()
}

impl Walk {
    pub(super) fn revisit(&mut self, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
        use Step::*;
        let wait = self.stage;
        let pear = self.fruit.unwrap();
        let next = match step {
            Watch => {
                c.button = None;
                // Two seconds of ordinary simulation. Do not force a choice,
                // move an animal or require that anyone eat the pear.
                if tick < self.entered + 40 {
                    return wait;
                }
                assert!(!paused(w));
                authority(w);
                assert_eq!(w.resource::<State>().last_gift, Some(pear));
                shot(w, "26-watch");
                c.click(button(w, "Pause"));
                Pause
            }
            Pause => {
                c.button = None;
                if !paused(w) || self.frames < 2 {
                    return wait;
                }
                c.tap(KeyCode::KeyZ);
                Inspect
            }
            Inspect => {
                assert!(paused(w) && tick == self.entered);
                if self.frames < 4 {
                    return wait;
                }
                let object = scene(w).entity(pear).expect("the exact harvested pear");
                let food = scene(w).island_food(pear).expect("recoverable pear receipt");
                let (left, carrier, gone) = (food.bites_left, object.carried_by, object.consumed);
                eprintln!("watched harvest {pear:?} tick={tick} stage={:?} bites_left={left} carrier={carrier:?} consumed={gone}", food.stage);
                if left == 0 {
                    assert!(gone && visible(w, |s| s.starts_with("Food eaten.")));
                } else if gone {
                    assert!(visible(w, |s| s.starts_with("Food gone.")));
                } else {
                    assert_eq!(left, 1);
                    assert!(visible(w, |s| s.ends_with("1 bite left")));
                    assert!(!visible(w, |s| s.starts_with("Food eaten.") || s.contains("took a bite of your food")));
                }
                shot(w, "26a-harvest");
                c.tap(KeyCode::Escape);
                Menu { retry: false }
            }
            Menu { retry } => {
                c.button = None;
                if self.frames < 4 || !visible(w, |s| s == "Reload last save") {
                    return wait;
                }
                assert!(menu::is_open(w.resource::<menu::MenuState>()) && paused(w));
                assert_eq!(tick, self.entered);
                assert!(scene(w).island_dressing_state().unwrap().satchel.is_empty());
                assert_eq!(w.resource::<State>().last_gift, Some(pear));
                c.click(button(w, "Continue"));
                Warning { retry }
            }
            Warning { retry } => {
                c.button = None;
                assert!(paused(w) && tick == self.entered);
                if self.frames < 3 || !visible(w, |s| s.contains("Unsaved changes will be lost.")) {
                    return wait;
                }
                let expected: serde_json::Value = serde_json::from_str(&saved(w)).unwrap();
                let line = format!("Seed {SEED}\nTick {}\n", expected["tick"]);
                assert!(visible(w, |s| s.contains(&line)));
                assert_ne!(expected["tick"], tick);
                let at = button(w, if retry { "Load" } else { "Cancel" });
                // A destructive button deliberately needs a hover with the
                // button released before a fresh press is allowed.
                if c.at != at {
                    c.at = at;
                    return wait;
                }
                if !retry {
                    shot(w, "27-continue");
                }
                c.click(at);
                if retry {
                    Loaded
                } else {
                    Menu { retry: true }
                }
            }
            Loaded => {
                c.button = None;
                let ux = w.resource::<Fvr05ProductionUxStateResource>();
                assert!(ux.last_error.is_none(), "Continue failed: {:?}", ux.last_error);
                if !ux.last_action.starts_with("Loaded authoritative production runtime") || self.frames < 3 {
                    return wait;
                }
                assert!(paused(w));
                assert_eq!(saved(w), serde_json::to_string_pretty(&checkpoint(w)).unwrap());
                assert_eq!(w.resource::<State>().last_gift, None, "old offer survived an explicit reload");
                c.tap(KeyCode::Escape);
                Back
            }
            Back => {
                if menu::captures_input_state(w.resource::<menu::MenuState>()) || self.frames < 4 {
                    return wait;
                }
                assert!(paused(w));
                let state = checkpoint(w);
                assert_eq!(serde_json::to_string_pretty(&state).unwrap(), saved(w));
                assert!(scene(w).island_dressing_state().unwrap().satchel.contains_key(&pear.raw()));
                if w.contains_resource::<WorkshopCard>() {
                    let path = w.resource::<Run>().folder.join("fired-resident.json");
                    let pair = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                    let child = fired_resident(&scene(w).organism_entity_ids(), pair).unwrap();
                    assert_eq!(scene(w).entity(pair.1).unwrap().label, workshop::NEWBORN_NAME);
                    workshop::verify_rendered_card(w, child);
                }
                assert!(w.query_filtered::<Entity, With<live_care_feedback::CareCue>>().iter(w).next().is_none());
                authority(w);
                eprintln!("mouse Continue cancel preserved offer, confirmed reload matched {state}");
                shot(w, "28-reopened");
                return Stage::Navigate(navigate::Step::Ground);
            }
        };
        Stage::Revisit(next)
    }
}
