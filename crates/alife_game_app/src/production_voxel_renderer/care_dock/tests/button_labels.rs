use super::*;
use crate::player_settings::{BindableKey, BindingSlotIndex, GameAction, KeyBindingSlot};

fn tip(world: &mut World, action: Action) -> String {
    let (_, text) = world.query::<(&CareTooltip, &Text)>().iter(world).find(|(t, _)| t.0 == action).unwrap();
    text.0.clone()
}

fn button(world: &mut World, action: Action) -> &AccessibilityNode {
    world.query::<(&Action, &AccessibilityNode)>().iter(world).find(|(a, _)| **a == action).unwrap().1
}

#[test]
fn slap_warns_before_input_and_only_reports_the_recorded_outcome() {
    let mut app = tests::layout_app(Vec2::new(1280., 720.));
    let w = app.world_mut();
    assert_eq!(tip(w, Action::Slap), "Slap (can hurt) · No target");
    assert_eq!(button(w, Action::Slap).description(), Some("Select a creature for this button."));
    assert_eq!(button(w, Action::Slap).value(), None);
    assert_eq!(tip(w, Action::Pet), "Pet");
    assert_eq!(tip(w, Action::Praise), "Praise");
    assert_eq!(tip(w, Action::Scold), "Scold · No target");

    let mut cache = w.resource_mut::<DockLabelCache>();
    cache.button_target = Some("Pip".into());
    cache.evidence = None;
    let mut evidence = [Evidence::None; 7];
    apply_feedback(w, [true; 7], evidence, false, None);
    assert_eq!(tip(w, Action::Slap), "Slap Pip (can hurt)");
    assert_eq!(tip(w, Action::Scold), "Scold Pip");
    assert_eq!(button(w, Action::Slap).description(), Some("Button targets Pip."));
    for (event, status) in [
        (Evidence::Queued, "Queued"),
        (Evidence::Received, "Received"),
        (Evidence::Rejected, "Rejected"),
        (Evidence::Unavailable, "Unavailable"),
    ] {
        evidence[Action::Slap.index()] = event;
        apply_feedback(w, [true; 7], evidence, false, None);
        assert_eq!(tip(w, Action::Slap), format!("Slap (can hurt) · {status}"));
        assert_eq!(button(w, Action::Slap).value(), Some(status));
    }
    evidence[Action::Scold.index()] = Evidence::Unnoticed;
    apply_feedback(w, [true; 7], evidence, false, None);
    assert_eq!(tip(w, Action::Scold), "Scold · Not sensed");
    sync(w);
    assert_eq!(tip(w, Action::Slap), "Slap (can hurt) · No target");
    assert_eq!(button(w, Action::Slap).value(), None);
    assert_eq!(button(w, Action::Slap).description(), Some("Select a creature for this button."));
}

