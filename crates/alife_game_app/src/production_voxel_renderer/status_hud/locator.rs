//! Connect the portrait to the right resident in a wide view. Keep the tag
//! out of the way of the hand and leave a close-up unobstructed.
use super::*;

#[derive(Component)]
struct Marker;
#[derive(Component)]
struct Caption;

pub(super) fn spawn(world: &mut World) {
    let root = world
        .spawn((
            Marker,
            Name::new("Selected resident name"),
            Node {
                position_type: PositionType::Absolute,
                left: px(0.),
                top: px(0.),
                width: px(200.),
                height: px(33.),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                ..default()
            },
            GlobalZIndex(25),
            Visibility::Hidden,
            skin::decoration(),
        ))
        .id();
    world.spawn((
        Caption,
        skin::text("", 13.),
        TextLayout::no_wrap(),
        Node { padding: UiRect::axes(px(9.), px(3.)), ..skin::border(1., 9.) },
        BackgroundColor(skin::PANEL),
        BorderColor::all(skin::AMBER),
        ChildOf(root),
    ));
    world.spawn((
        Node { width: px(7.), height: px(7.), margin: UiRect::top(px(-3.)), ..default() },
        UiTransform { rotation: Rot2::degrees(45.), ..default() },
        BackgroundColor(skin::AMBER),
        skin::decoration(),
        ChildOf(root),
    ));
}

fn anchor(feet: Vec2, head: Vec2, size: Vec2) -> Option<Vec2> {
    // Both the label and the creature must be visible. Don't pin a label to
    // an edge where it could point to an entirely different animal.
    let height = feet.y - head.y;
    if !(3.0..=100.).contains(&height)
        || !head.is_finite()
        || !feet.is_finite()
        || head.x < 100.
        || head.x > size.x - 100.
        || head.y < 87.
        || feet.y > size.y - 24.
    {
        return None;
    }
    Some((head - Vec2::new(100., 36.)).round())
}

fn projected(world: &mut World, id: WorldEntityId, size: Vec2) -> Option<Vec2> {
    let settings = world.get_resource::<settings_runtime::PlayerSettingsState>().map(|s| s.live_preview());
    if settings.is_some_and(|s| !s.interface.show_creature_panel || !s.gameplay.contextual_hints)
        || world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        || world
            .get_resource::<god_hand::HandInteraction>()
            .is_some_and(|h| h.held == Some(id) || h.leading == Some(id))
        || station_or_shaper_open(world)
    {
        return None;
    }
    #[cfg(feature = "gpu-runtime")]
    if world.get_resource::<ProductionConversationLineageUiState>().is_some_and(|s| s.blocks_world_shortcuts()) {
        return None;
    }
    let entity = world.get_resource::<BevyEntityMap>()?.bevy_entity(id)?;
    if world.get::<ProductionCreatureAssemblyRoot>(entity)?.stable_id != id {
        return None;
    }
    let at = world.get::<Transform>(entity)?.translation;
    let h = world.get::<hearthling::HearthlingVisual>(entity).map_or(1., hearthling::HearthlingVisual::portrait_scale);
    let scale = world.get_resource::<bevy::ui::UiScale>().map_or(1., |s| s.0);
    let (cam, pose) =
        world.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>().single(world).ok()?;
    let feet = cam.world_to_viewport(pose, at).ok()? / scale;
    let head = cam.world_to_viewport(pose, at + Vec3::Y * (h * 1.75)).ok()? / scale;
    anchor(feet, head, size)
}

pub(super) fn sync(world: &mut World, target: Option<(WorldEntityId, &str)>, size: Vec2, panels: [Option<Rect>; 3]) {
    let place = target.and_then(|(id, name)| {
        let p = projected(world, id, size)?;
        let tag = Rect::from_corners(p, p + Vec2::new(200., 33.));
        // Hiding preserves the connection to this creature. Sliding a tag
        // around a panel could point to its neighbour.
        panels.into_iter().flatten().all(|r| r.intersect(tag).is_empty()).then_some((p, name))
    });
    for (mut t, mut vis) in world.query_filtered::<(&mut UiTransform, &mut Visibility), With<Marker>>().iter_mut(world)
    {
        if let Some((p, _)) = place {
            t.set_if_neq(UiTransform::from_translation(bevy::ui::Val2::px(p.x, p.y)));
            vis.set_if_neq(Visibility::Inherited);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
    if let Some((_, name)) = place {
        let end = name.char_indices().nth(18).map_or(name.len(), |(i, _)| i);
        set_text::<Caption>(world, &name[..end]);
    }
}

#[test]
fn marker_stays_with_the_selected_resident_and_yields_to_closeups() {
    let size = Vec2::new(1280., 720.);
    let feet = Vec2::new(440., 350.);
    let head = Vec2::new(440., 303.);
    assert_eq!(anchor(feet, head, size), Some(Vec2::new(340., 267.)));
    assert!(anchor(feet, head - Vec2::Y * 85., size).is_none());
    assert!(anchor(feet, head - Vec2::X * 400., size).is_none());
    assert!(anchor(feet + Vec2::Y * 400., head + Vec2::Y * 400., size).is_none());
    assert!(anchor(feet, Vec2::NAN, size).is_none());
}
