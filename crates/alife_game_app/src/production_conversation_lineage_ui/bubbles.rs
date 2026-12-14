//! Bounded warm-parchment spatial speech bubbles projected over speaking Hearthlings.
use super::*;
use crate::production_voxel_renderer::{
    menu, parchment as paper, Fvr03ProductionVoxelCamera, ProductionCreatureAssemblyRoot,
};
use bevy::{
    camera::Camera,
    picking::Pickable,
    prelude::{
        AlignItems, BorderColor, BorderRadius, ChildOf, Component, Display, FlexDirection,
        GlobalTransform, GlobalZIndex, Name, Node, NonSend, PositionType, PostUpdate, Query, Res,
        Text, TextColor, TextFont, TextLayout, TransformSystems, UiRect, Val, Vec2, Vec3,
        Visibility, With, Without, World,
    },
    ui::FocusPolicy,
};
use std::collections::BTreeSet;

const MAX_BUBBLES: usize = 4;
const HEAD_OFFSET_Y: f32 = 1.85;

#[derive(Component)]
struct BubbleSlot(usize);

#[derive(Component)]
struct BubblePrimary(usize);

#[derive(Component)]
struct BubbleGloss(usize);

pub(super) fn install(app: &mut App) {
    spawn_pool(app.world_mut());
    app.add_systems(PostUpdate, sync_bubbles.after(TransformSystems::Propagate));
}

fn spawn_pool(world: &mut World) {
    for index in 0..MAX_BUBBLES {
        let pill = world
            .spawn((
                Name::new(format!("Hearthling speech bubble {}", index + 1)),
                BubbleSlot(index),
                Node {
                    position_type: PositionType::Absolute,
                    display: Display::None,
                    left: Val::Px(0.0),
                    top: Val::Px(0.0),
                    max_width: Val::Px(210.0),
                    padding: UiRect::axes(Val::Px(9.0), Val::Px(5.0)),
                    border: UiRect::all(Val::Px(1.5)),
                    border_radius: BorderRadius::all(Val::Px(11.0)),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(2.0),
                    ..Default::default()
                },
                BackgroundColor(paper::PAPER),
                BorderColor::all(paper::WALNUT),
                GlobalZIndex(45),
                Visibility::Hidden,
                FocusPolicy::Pass,
                Pickable::IGNORE,
            ))
            .id();
        world.spawn((
            BubblePrimary(index),
            Text::new(""),
            TextFont::from_font_size(14.0),
            TextColor(paper::INK),
            TextLayout::new_with_no_wrap(),
            FocusPolicy::Pass,
            Pickable::IGNORE,
            ChildOf(pill),
        ));
        world.spawn((
            BubbleGloss(index),
            Text::new(""),
            TextFont::from_font_size(11.0),
            TextColor(paper::WALNUT),
            Visibility::Hidden,
            Node {
                display: Display::None,
                ..Default::default()
            },
            FocusPolicy::Pass,
            Pickable::IGNORE,
            ChildOf(pill),
        ));
    }
}

/// Format raw creature tokens honestly using grounded bindings where present,
/// falling back to the canonical pronounceable token symbol. Never invents words.
pub(super) fn format_raw_creature_tokens(
    tokens: &[alife_core::LanguageTokenId],
    bindings: &[SurfaceTokenBinding],
) -> String {
    let codebook = LanguageCodebookV1::canonical();
    tokens
        .iter()
        .map(|&token| {
            bindings
                .iter()
                .find(|binding| binding.token == token)
                .map(|binding| binding.surface.clone())
                .unwrap_or_else(|| codebook.pronounceable_symbol(token))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn utterance_allowed(narration: NarrationDisplayFrequency, utterance_id: UtteranceId) -> bool {
    match narration {
        NarrationDisplayFrequency::Off => false,
        NarrationDisplayFrequency::Sparse => utterance_id.raw() % 4 == 0,
        NarrationDisplayFrequency::Normal => utterance_id.raw() % 2 == 0,
        NarrationDisplayFrequency::Frequent => true,
    }
}

fn bubble_gloss<'a>(
    rendered_translation_visible: bool,
    receipt: Option<&'a SpeechTranslationReceipt>,
    utterance_id: UtteranceId,
    primary: &str,
) -> Option<&'a str> {
    if !rendered_translation_visible {
        return None;
    }
    let receipt = receipt?;
    if receipt.utterance_id != utterance_id {
        return None;
    }
    let gloss = receipt.rendered_text.trim();
    (!gloss.is_empty() && gloss != primary).then_some(gloss)
}

// Bevy projects into logical window coordinates, including the viewport
// origin. The UI root starts at the viewport and uses scaled layout units.
fn bubble_position(screen: Vec2, viewport: bevy::math::Rect, scale: f32) -> Option<Vec2> {
    if !screen.is_finite() || !viewport.contains(screen) || !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let point = (screen - viewport.min) / scale;
    let size = viewport.size() / scale;
    let left = (point.x - 56.0).clamp(12.0, (size.x - 160.0).max(12.0));
    let top = (point.y - 44.0).clamp(56.0, (size.y - 108.0).max(56.0));
    Some(Vec2::new(left, top))
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy ECS projection reads camera, roots, runtime utterances, and pre-pooled UI slots."
)]
fn sync_bubbles(
    ui_scale: Option<Res<bevy::ui::UiScale>>,
    state: Res<ProductionConversationLineageUiState>,
    menu_state: Option<Res<menu::MenuState>>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    map: Option<Res<crate::BevyEntityMap>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
    roots: Query<(&ProductionCreatureAssemblyRoot, &GlobalTransform)>,
    mut slots: Query<(&BubbleSlot, &mut Node, &mut Visibility)>,
    mut primaries: Query<(&BubblePrimary, &mut Text), (Without<BubbleSlot>, Without<BubbleGloss>)>,
    mut glosses: Query<
        (&BubbleGloss, &mut Text, &mut Node, &mut Visibility),
        (Without<BubbleSlot>, Without<BubblePrimary>),
    >,
) {
    let blocked = state.muted
        || state.narration == NarrationDisplayFrequency::Off
        || state.family_open
        || state.lineage_open
        || menu_state
            .as_deref()
            .is_some_and(menu::captures_input_state);

    let mut entries: Vec<(Vec2, String, Option<String>)> = Vec::new();
    if !blocked {
        if let (Some(runtime), Some(map), Some((camera, cam_transform))) =
            (runtime.as_ref(), map.as_ref(), cameras.iter().next())
        {
            let viewport = camera.logical_viewport_rect();
            let scale = ui_scale.as_deref().map_or(1.0, |s| s.0);
            let world = runtime.runtime.world();
            let tick = world.tick().raw();
            let mut active: Vec<_> = runtime
                .runtime
                .active_utterances()
                .into_iter()
                .filter(|u| {
                    u.source_kind == UtteranceSourceKind::Creature
                        && !u.tokens.is_empty()
                        && u.emitted_tick.raw() <= tick
                        && u.expires_after_tick.raw() >= tick
                        && utterance_allowed(state.narration, u.utterance_id)
                })
                .collect();
            active.sort_by(|a, b| {
                b.emitted_tick
                    .raw()
                    .cmp(&a.emitted_tick.raw())
                    .then_with(|| b.utterance_id.raw().cmp(&a.utterance_id.raw()))
            });
            let mut seen_speakers = BTreeSet::new();
            for utterance in active {
                if entries.len() >= MAX_BUBBLES {
                    break;
                }
                let Some(speaker) = utterance.speaker_id else {
                    continue;
                };
                if !seen_speakers.insert(speaker.raw()) {
                    continue;
                }
                let Some(record) = world.organism_registry().get(speaker) else {
                    continue;
                };
                if !record.lifecycle().is_alive() {
                    continue;
                }
                let stable_id = record.world_entity_id();
                let Some(entity) = map.bevy_entity(stable_id) else {
                    continue;
                };
                let Ok((root, global)) = roots.get(entity) else {
                    continue;
                };
                if root.stable_id != stable_id {
                    continue;
                }
                let anchor = global.translation() + Vec3::Y * HEAD_OFFSET_Y;
                let Ok(screen) = camera.world_to_viewport(cam_transform, anchor) else {
                    continue;
                };
                let Some(position) = viewport.and_then(|rect| bubble_position(screen, rect, scale))
                else {
                    continue;
                };
                let primary = format_raw_creature_tokens(&utterance.tokens, &state.bindings);
                if primary.is_empty() {
                    continue;
                }
                let gloss = bubble_gloss(
                    state.rendered_translation_visible,
                    state.last_creature_receipt.as_ref(),
                    utterance.utterance_id,
                    &primary,
                )
                .map(str::to_owned);
                entries.push((position, primary, gloss));
            }
        }
    }

    for (slot, mut node, mut visibility) in &mut slots {
        if let Some((pos, _, _)) = entries.get(slot.0) {
            let left = Val::Px(pos.x.round());
            let top = Val::Px(pos.y.round());
            if node.display != Display::Flex {
                node.display = Display::Flex;
            }
            if node.left != left {
                node.left = left;
            }
            if node.top != top {
                node.top = top;
            }
            if *visibility != Visibility::Visible {
                *visibility = Visibility::Visible;
            }
        } else {
            if node.display != Display::None {
                node.display = Display::None;
            }
            if *visibility != Visibility::Hidden {
                *visibility = Visibility::Hidden;
            }
        }
    }
    for (primary, mut text) in &mut primaries {
        if let Some((_, next, _)) = entries.get(primary.0) {
            if text.0 != *next {
                text.0.clone_from(next);
            }
        }
    }
    for (gloss, mut text, mut node, mut visibility) in &mut glosses {
        let next = entries.get(gloss.0).and_then(|(_, _, g)| g.as_deref());
        if let Some(next) = next {
            if text.0 != next {
                text.0 = next.to_owned();
            }
            if node.display != Display::Flex {
                node.display = Display::Flex;
            }
            if *visibility != Visibility::Inherited {
                *visibility = Visibility::Inherited;
            }
        } else {
            if node.display != Display::None {
                node.display = Display::None;
            }
            if *visibility != Visibility::Hidden {
                *visibility = Visibility::Hidden;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_uses_the_same_origin_and_scale_as_the_menu() {
        let viewport = bevy::math::Rect::new(240., 90., 1680., 990.);
        assert_eq!(
            bubble_position(Vec2::new(960., 540.), viewport, 1.5),
            Some(Vec2::new(424., 256.))
        );
        assert_eq!(bubble_position(Vec2::new(100., 540.), viewport, 1.5), None);
        assert!(bubble_position(Vec2::new(1650., 970.), viewport, 1.5).is_some());
    }

    #[test]
    fn raw_token_formatting_uses_bindings_and_falls_back_to_canonical_symbols() {
        let bound = alife_core::LanguageTokenId::new(1).unwrap();
        let unbound = alife_core::LanguageTokenId::new(19).unwrap();
        let bindings = vec![SurfaceTokenBinding::try_new("pear", bound).unwrap()];
        let formatted = format_raw_creature_tokens(&[bound, unbound], &bindings);
        let expected_unbound = LanguageCodebookV1::canonical().pronounceable_symbol(unbound);
        assert_eq!(formatted, format!("pear {expected_unbound}"));
    }

    #[test]
    fn gloss_is_hidden_when_disabled_mismatched_or_identical_to_raw_tokens() {
        let id = UtteranceId::new(7).unwrap();
        let receipt = SpeechTranslationReceipt {
            utterance_id: id,
            addressee: None,
            literal_tokens: vec![alife_core::LanguageTokenId::new(1).unwrap()],
            novel_tokens: Vec::new(),
            literal_text: "food".into(),
            rendered_text: "I want food".into(),
            confidence: alife_core::Confidence::new(0.8).unwrap(),
            model_identity: "test-slm".into(),
            assisted: true,
            uncertain: false,
        };
        assert_eq!(bubble_gloss(false, Some(&receipt), id, "food"), None);
        assert_eq!(
            bubble_gloss(true, Some(&receipt), id, "food"),
            Some("I want food")
        );
        assert_eq!(
            bubble_gloss(true, Some(&receipt), UtteranceId::new(8).unwrap(), "food"),
            None
        );
        assert_eq!(bubble_gloss(true, Some(&receipt), id, "I want food"), None);
    }

    #[test]
    fn pool_spawns_bounded_hidden_parchment_bubbles() {
        let mut world = World::new();
        spawn_pool(&mut world);
        let slots: Vec<_> = world
            .query::<(&BubbleSlot, &Visibility)>()
            .iter(&world)
            .collect();
        assert_eq!(slots.len(), MAX_BUBBLES);
        assert!(slots.iter().all(|(_, v)| **v == Visibility::Hidden));
    }
}
