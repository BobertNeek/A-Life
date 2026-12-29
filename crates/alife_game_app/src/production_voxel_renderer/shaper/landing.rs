//! A temporary, pointer-transparent label for the actual landing under foliage.
use super::*;
use hud_skin as skin;
use live_food_projection::LiveCareObject;

#[derive(Component, Clone, Copy, PartialEq)]
pub(super) struct Landing {
    pub plant: u64,
    pub id: WorldEntityId,
    pub variety: FoodVariety,
    pub at: Vec3f,
}

impl Landing {
    pub(super) fn witness(world: &HeadlessWorld, plant: u64, id: WorldEntityId) -> Option<Self> {
        let drop = Self { plant, id, variety: world.island_food(id)?.variety, at: world.entity(id)?.position };
        drop.present(world).then_some(drop)
    }

    // Pickup can relabel produce without changing its ID or coordinates.
    fn matches(self, o: &alife_world::WorldObject) -> bool {
        o.id == self.id
            && o.kind == WorldObjectKind::Food
            && !o.consumed
            && o.carried_by.is_none()
            && o.position == self.at
            && o.label.strip_prefix("village-fruit-").and_then(|s| s.parse().ok()) == Some(self.plant)
    }

    pub(super) fn present(self, world: &HeadlessWorld) -> bool {
        world.entity(self.id).is_some_and(|o| self.matches(o))
            && world.can_begin_player_hold(self.id)
            && world
                .island_dressing_state()
                .and_then(|s| s.village.as_ref())
                .is_some_and(|v| v.pieces.contains_key(&self.plant))
            && world
                .island_food(self.id)
                .is_some_and(|f| f.stage == FoodStage::Fresh && f.variety == self.variety && f.bites_left > 0)
    }
}

// Run after the hand and HUD have processed input. A stale frame must
// retire the witness even if the worker owns the world until the next tick.
pub(super) fn available(world: &World, drop: Landing) -> bool {
    world
        .get_resource::<LiveBrainPresentationFrameResource>()
        .and_then(|f| f.current.object(drop.id))
        .is_some_and(|o| drop.matches(o))
        && !world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some() || h.leading.is_some())
        && !world.get_resource::<care_dock::State>().is_some_and(|d| d.owns_ground_press() || d.hand_focus.is_some())
        && !world
            .get_resource::<Fvr05ProductionUxStateResource>()
            .is_some_and(|u| u.show_help || u.debug_mode || u.pending_food_move.is_some())
        && !world.get_resource::<ProductionConversationLineageUiState>().is_some_and(|s| s.blocks_world_shortcuts())
        && !world.contains_resource::<graphics_capture::ReviewPointer>()
}

const SIZE: Vec2 = Vec2::new(120., 30.);

pub(super) fn spawn(world: &mut World, root: Entity, drop: Landing) {
    let marker = world
        .spawn((
            drop,
            Name::new("Grow landing"),
            ChildOf(root),
            Node {
                position_type: PositionType::Absolute,
                left: px(0.),
                top: px(0.),
                width: px(SIZE.x),
                height: px(SIZE.y),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Start,
                ..default()
            },
            Visibility::Hidden,
            skin::decoration(),
        ))
        .id();
    // The lower vertex of this diamond is the projected food center.
    world.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: px(SIZE.x * 0.5 - 4.),
            bottom: px(4. * (std::f32::consts::SQRT_2 - 1.)),
            width: px(8.),
            height: px(8.),
            ..default()
        },
        UiTransform { rotation: Rot2::degrees(45.), ..default() },
        BackgroundColor(skin::AMBER),
        skin::decoration(),
        ChildOf(marker),
    ));
    world.spawn((
        skin::text(care_dock::food_name(drop.variety), 13.),
        TextLayout::no_wrap(),
        Node { height: px(24.), padding: UiRect::axes(px(8.), px(2.)), ..skin::border(1., 9.) },
        BackgroundColor(skin::PANEL),
        BorderColor::all(skin::AMBER),
        ChildOf(marker),
    ));
}

fn anchor(camera: &Camera, pose: &GlobalTransform, at: Vec3, scale: f32, display: &tray::Display) -> Option<Vec2> {
    if !camera.is_active || !at.is_finite() || !scale.is_finite() || scale <= 0. {
        return None;
    }
    let viewport = camera.logical_viewport_rect()?;
    let tip = camera.world_to_viewport(pose, at).ok()? / scale;
    let origin = tip - Vec2::new(SIZE.x * 0.5, SIZE.y);
    let rect = Rect::from_corners(origin, origin + SIZE);
    // Never slide a clipped tag onto another object, or cover the HUD.
    (tip.is_finite()
        && origin.y >= 56.
        && rect.min.cmpge(viewport.min / scale).all()
        && rect.max.cmplt(viewport.max / scale).all()
        && display.dock_top.is_none_or(|top| rect.max.y < top)
        && !display.tiles.iter().any(|tile| !rect.intersect(tile.rect).is_empty()))
    .then_some(origin)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sync(
    mut markers: Query<(&Landing, &mut UiTransform, &mut Visibility)>,
    objects: Query<(&LiveCareObject, &GlobalTransform, &Visibility), Without<Landing>>,
    cameras: Query<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    ui: Option<Res<bevy::ui::UiScale>>,
    display: Option<Res<tray::Display>>,
    menu: Option<Res<menu::MenuState>>,
) {
    for (&drop, mut transform, mut visibility) in &mut markers {
        let project = || {
            if menu.as_deref().is_some_and(menu::captures_input_state) {
                return None;
            }
            // The worker may own the runtime between ticks. Always check
            // the published object and the matching, propagated scene root.
            let o = frame.as_ref()?.current.object(drop.id).filter(|o| drop.matches(o))?;
            let (_, root, visible) = objects.iter().find(|(obj, ..)| obj.0 == drop.id)?;
            let at = root.translation();
            if *visible == Visibility::Hidden || at != live_food_projection::care_object_center(o, true, &surface) {
                return None;
            }
            let (camera, pose) = cameras.single().ok()?;
            anchor(camera, pose, at, ui.as_ref().map_or(1., |s| s.0), display.as_deref()?)
        };
        if let Some(p) = project() {
            transform.set_if_neq(UiTransform::from_translation(bevy::ui::Val2::px(p.x, p.y)));
            visibility.set_if_neq(Visibility::Inherited);
        } else {
            visibility.set_if_neq(Visibility::Hidden);
        }
    }
}
