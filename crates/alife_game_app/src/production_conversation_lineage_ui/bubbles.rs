//! Bounded warm-parchment spatial speech bubbles projected over speaking Hearthlings.
use super::*;
use crate::production_voxel_renderer::{
    menu, parchment as paper,
    ui_kit::{self, set_display_if_changed, set_text_if_changed},
    Fvr03ProductionVoxelCamera, ProductionCreatureAssemblyRoot,
};
use bevy::{camera::Camera, picking::Pickable, prelude::*, ui::FocusPolicy};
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
    for i in 0..MAX_BUBBLES {
        let (mut node, bg, border, _) =
            ui_kit::panel(paper::PAPER, BorderColor::all(paper::WALNUT), 1.5, 11.0, 9.0, 5.0, 2.0);
        node.position_type = PositionType::Absolute;
        node.display = Display::None;
        node.left = Val::Px(0.0);
        node.top = Val::Px(0.0);
        node.max_width = Val::Px(210.0);
        node.align_items = AlignItems::Center;
        let pill = world
            .spawn((
                Name::new(format!("Hearthling speech bubble {}", i + 1)),
                BubbleSlot(i),
                node,
                bg,
                border,
                GlobalZIndex(45),
                Visibility::Hidden,
                FocusPolicy::Pass,
                Pickable::IGNORE,
            ))
            .id();
        world.spawn((
            BubblePrimary(i),
            ui_kit::label("", 14.0, paper::INK),
            TextLayout::new_with_no_wrap(),
            ChildOf(pill),
        ));
        world.spawn((
            BubbleGloss(i),
            ui_kit::label("", 11.0, paper::WALNUT),
            Visibility::Hidden,
            Node { display: Display::None, ..default() },
            ChildOf(pill),
        ));
    }
}

pub(super) fn format_raw_creature_tokens(
    tokens: &[alife_core::LanguageTokenId],
    bindings: &[SurfaceTokenBinding],
) -> String {
    let cb = LanguageCodebookV1::canonical();
    tokens
        .iter()
        .map(|&t| {
            bindings.iter().find(|b| b.token == t).map_or_else(|| cb.pronounceable_symbol(t), |b| b.surface.clone())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn bubble_gloss<'a>(
    visible: bool,
    receipt: Option<&'a SpeechTranslationReceipt>,
    id: UtteranceId,
    primary: &str,
) -> Option<&'a str> {
    let r = visible.then_some(receipt).flatten().filter(|r| r.utterance_id == id)?;
    let g = r.rendered_text.trim();
    (!g.is_empty() && g != primary).then_some(g)
}

fn bubble_position(screen: Vec2, viewport: bevy::math::Rect, scale: f32) -> Option<Vec2> {
    if !screen.is_finite() || !viewport.contains(screen) || !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let (pt, sz) = ((screen - viewport.min) / scale, viewport.size() / scale);
    Some(Vec2::new(
        (pt.x - 56.0).clamp(12.0, (sz.x - 160.0).max(12.0)),
        (pt.y - 44.0).clamp(56.0, (sz.y - 108.0).max(56.0)),
    ))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_bubbles(
    mut any_visible: Local<bool>,
    ui_scale: Option<Res<bevy::ui::UiScale>>,
    state: Res<ProductionConversationLineageUiState>,
    menu_state: Option<Res<menu::MenuState>>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    map: Option<Res<BevyEntityMap>>,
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
        || menu_state.as_deref().is_some_and(menu::captures_input_state);
    let mut entries: Vec<(Vec2, String, Option<&str>)> = Vec::new();
    if !blocked {
        if let (Some(rt), Some(map), Some((cam, cam_xf))) = (runtime.as_ref(), map.as_ref(), cameras.iter().next()) {
            let (viewport, scale, world) =
                (cam.logical_viewport_rect(), ui_scale.as_deref().map_or(1.0, |s| s.0), rt.runtime.world());
            let tick = world.tick().raw();
            let mut active: Vec<_> = rt
                .runtime
                .active_utterances()
                .into_iter()
                .filter(|u| {
                    u.source_kind == UtteranceSourceKind::Creature
                        && !u.tokens.is_empty()
                        && u.emitted_tick.raw() <= tick
                        && u.expires_after_tick.raw() >= tick
                        && state.narration.allows(u.utterance_id)
                })
                .collect();
            active.sort_by(|a, b| {
                b.emitted_tick
                    .raw()
                    .cmp(&a.emitted_tick.raw())
                    .then_with(|| b.utterance_id.raw().cmp(&a.utterance_id.raw()))
            });
            let mut seen = BTreeSet::new();
            for u in active {
                if entries.len() >= MAX_BUBBLES {
                    break;
                }
                let Some(sp) = u.speaker_id.filter(|s| seen.insert(s.raw())) else { continue };
                let Some(rec) = world.organism_registry().get(sp).filter(|r| r.lifecycle().is_alive()) else {
                    continue;
                };
                let sid = rec.world_entity_id();
                let Some((root, global)) =
                    map.bevy_entity(sid).and_then(|e| roots.get(e).ok()).filter(|(r, _)| r.stable_id == sid)
                else {
                    continue;
                };
                let _ = root;
                let Ok(screen) = cam.world_to_viewport(cam_xf, global.translation() + Vec3::Y * HEAD_OFFSET_Y) else {
                    continue;
                };
                let Some(pos) = viewport.and_then(|r| bubble_position(screen, r, scale)) else { continue };
                let primary = format_raw_creature_tokens(&u.tokens, &state.bindings);
                if !primary.is_empty() {
                    let gloss = bubble_gloss(
                        state.rendered_translation_visible,
                        state.last_creature_receipt.as_ref(),
                        u.utterance_id,
                        &primary,
                    );
                    entries.push((pos, primary, gloss));
                }
            }
        }
    }
    if entries.is_empty() && !*any_visible {
        return;
    }
    *any_visible = !entries.is_empty();
    for (slot, mut node, mut vis) in &mut slots {
        if let Some((pos, _, _)) = entries.get(slot.0) {
            let (l, t) = (Val::Px(pos.x.round()), Val::Px(pos.y.round()));
            set_display_if_changed(&mut node, Display::Flex);
            if node.left != l {
                node.left = l;
            }
            if node.top != t {
                node.top = t;
            }
            vis.set_if_neq(Visibility::Visible);
        } else {
            set_display_if_changed(&mut node, Display::None);
            vis.set_if_neq(Visibility::Hidden);
        }
    }
    for (primary, mut text) in &mut primaries {
        if let Some((_, next, _)) = entries.get(primary.0) {
            set_text_if_changed(&mut text, next);
        }
    }
    for (gloss, mut text, mut node, mut vis) in &mut glosses {
        if let Some(next) = entries.get(gloss.0).and_then(|(_, _, g)| *g) {
            set_text_if_changed(&mut text, next);
            set_display_if_changed(&mut node, Display::Flex);
            vis.set_if_neq(Visibility::Inherited);
        } else {
            set_display_if_changed(&mut node, Display::None);
            vis.set_if_neq(Visibility::Hidden);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bubbles_projection_formatting_gloss_and_pool() {
        let vp = bevy::math::Rect::new(240., 90., 1680., 990.);
        assert_eq!(bubble_position(Vec2::new(960., 540.), vp, 1.5), Some(Vec2::new(424., 256.)));
        assert_eq!(bubble_position(Vec2::new(100., 540.), vp, 1.5), None);
        assert!(bubble_position(Vec2::new(1650., 970.), vp, 1.5).is_some());

        let (bound, unbound) =
            (alife_core::LanguageTokenId::new(1).unwrap(), alife_core::LanguageTokenId::new(19).unwrap());
        let bindings = vec![SurfaceTokenBinding::try_new("pear", bound).unwrap()];
        assert_eq!(
            format_raw_creature_tokens(&[bound, unbound], &bindings),
            format!("pear {}", LanguageCodebookV1::canonical().pronounceable_symbol(unbound))
        );

        let id = UtteranceId::new(7).unwrap();
        let r = SpeechTranslationReceipt {
            utterance_id: id,
            addressee: None,
            literal_tokens: vec![bound],
            novel_tokens: vec![],
            literal_text: "food".into(),
            rendered_text: "I want food".into(),
            confidence: alife_core::Confidence::new(0.8).unwrap(),
            model_identity: "test-slm".into(),
            assisted: true,
            uncertain: false,
        };
        assert_eq!(bubble_gloss(false, Some(&r), id, "food"), None);
        assert_eq!(bubble_gloss(true, Some(&r), id, "food"), Some("I want food"));
        assert_eq!(bubble_gloss(true, Some(&r), UtteranceId::new(8).unwrap(), "food"), None);
        assert_eq!(bubble_gloss(true, Some(&r), id, "I want food"), None);

        let mut world = World::new();
        spawn_pool(&mut world);
        let slots: Vec<_> = world.query::<(&BubbleSlot, &Visibility)>().iter(&world).collect();
        assert!(slots.len() == MAX_BUBBLES && slots.iter().all(|(_, v)| **v == Visibility::Hidden));
    }
}
