//! A body or workshop can project against the sky. Pick its silhouette
//! without inventing a ground point for walking or dropping.
use super::*;

pub(in crate::production_voxel_renderer) fn body_before_far_plane(
    frame: &LiveBrainPresentationFrame,
    surface: &creature_grounding::RenderedTerrainSurface,
    ray: &bevy::shape::Ray3d,
    far: f32,
    chime: Option<WorldEntityId>,
) -> Option<StableVoxelObjectRef> {
    let (entry, id, kind, pos) =
        pick_live_object_body_with_chime(frame, true, surface, ray, ray.get_point(far), chime)?;
    if entry > f64::from(far) {
        return None;
    }
    let tile = VoxelTileCoord::new(pos.x.floor() as i32, pos.z.floor() as i32);
    Some(StableVoxelObjectRef {
        kind: if kind == WorldObjectKind::Agent { StableVoxelRefKind::Creature } else { StableVoxelRefKind::Resource },
        stable_id: Some(id),
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    })
}

#[cfg(feature = "production-voxel-frontend")]
#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct StationPointer<'w, 's> {
    pub(super) kiln: Option<ResMut<'w, hearthling::ferracotta::kiln::Kiln>>,
    view: Query<'w, 's, (&'static Camera, &'static GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
    review: Option<Res<'w, graphics_capture::ReviewPointer>>,
    conversation: Option<Res<'w, ProductionConversationLineageUiState>>,
    controls: Query<'w, 's, &'static UiPointer>,
}

#[cfg(feature = "production-voxel-frontend")]
impl StationPointer<'_, '_> {
    pub(super) fn destination(
        &self,
        window: &Window,
        world: &alife_world::HeadlessWorld,
        ground: Option<Vec3>,
    ) -> Option<(u64, bool)> {
        if !window.focused
            || self.review.is_some()
            || self.kiln.as_ref()?.active()
            || self.conversation.as_ref().is_some_and(|s| s.blocks_world_shortcuts())
            || self.controls.iter().any(|i| *i != UiPointer::None)
        {
            return None;
        }
        let (camera, pose) = self.view.single().ok()?;
        let cursor = window.cursor_position()?;
        if !camera.is_active || !camera_navigation::game_viewport(window, Some(camera)).contains(cursor) {
            return None;
        }
        let ray = camera.viewport_to_world(pose, cursor).ok()?;
        hearthling::ferracotta::kiln::clay_destination(world, ray, ground)
    }

    pub(super) fn hover(
        &self,
        window: &Window,
        world: &alife_world::HeadlessWorld,
        hand: &HandInteraction,
        target: Option<StableVoxelObjectRef>,
        frame: &LiveBrainPresentationFrame,
        surface: &creature_grounding::RenderedTerrainSurface,
    ) -> Option<Vec3> {
        if !window.focused || self.review.is_some() || self.kiln.as_ref()?.active() {
            return None;
        }
        let (camera, pose) = self.view.single().ok()?;
        let cursor = window.cursor_position()?;
        if !camera.is_active || !camera_navigation::game_viewport(window, Some(camera)).contains(cursor) {
            return None;
        }
        let ray = camera.viewport_to_world(pose, cursor).ok()?;
        let front = station_front(world, ray, hand.ground, target.and_then(|s| s.stable_id), frame, surface)?;
        // A sky silhouette and a UI-blocked sample both have no terrain or body.
        if target.is_none()
            && (self.conversation.as_ref().is_some_and(|s| s.blocks_world_shortcuts())
                || self.controls.iter().any(|i| *i != UiPointer::None))
        {
            return None;
        }
        Some(front)
    }
}

#[cfg(feature = "production-voxel-frontend")]
fn station_front(
    world: &alife_world::HeadlessWorld,
    ray: bevy::shape::Ray3d,
    ground: Option<Vec3>,
    picked: Option<WorldEntityId>,
    frame: &LiveBrainPresentationFrame,
    surface: &creature_grounding::RenderedTerrainSurface,
) -> Option<Vec3> {
    use hearthling::ferracotta::kiln;
    // A live Island has a shared village. Never construct a fallback village on hover.
    world.island_dressing_state()?.village.as_ref()?;
    let (_, t) = kiln::station_entry(world, ray)?;
    if t <= 0. || ground.is_some_and(|p| p.distance(ray.origin) <= t.max(0.01)) {
        return None;
    }
    // Selection already found the nearest body. Only its entry distance was
    // discarded. Run the same narrow test on that one object, never the whole frame.
    if let Some(id) = picked {
        let body = frame.object(id)?;
        if kiln::body_blocks_station(world, ray, t, std::iter::once(body), surface) {
            return None;
        }
    }
    Some(ray.get_point(t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "production-voxel-frontend")]
    #[test]
    fn station_hover_matches_click_on_both_sides_of_each_wall() {
        use hearthling::ferracotta::kiln;
        let mut world = alife_world::HeadlessScenarioBuilder::new(17)
            .agent("walker", OrganismId(1), Vec3f::ZERO)
            .food("fruit", Vec3f::new(1., 0., 0.), 0.25)
            .toy("ball", Vec3f::new(2., 0., 0.), true)
            .build()
            .unwrap();
        world.enable_island_v2_for_new_game().unwrap();
        let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
        let village = world.village_snapshot();
        let empty = LiveBrainPresentationFrame::try_new(vec![], world.tick(), vec![]).unwrap();
        for kind in ["studio", "egg_incubator_cradle"] {
            let p = village.pieces.values().find(|p| p.kind == kind).unwrap();
            let y = world.terrain().unwrap().surface().bed_height(p.x, p.z).unwrap();
            let ray = Ray3d::new(Vec3::new(p.x, y + 8., p.z), Dir3::NEG_Y);
            let (_, wall) = kiln::station_entry(&world, ray).unwrap();
            let front = ray.get_point(wall);
            let ground = Some(ray.get_point(8.));
            assert_eq!(station_front(&world, ray, None, None, &empty, &surface), Some(front));
            assert_eq!(station_front(&world, ray, Some(front + Vec3::Y), None, &empty, &surface), None);
            for label in ["walker", "fruit", "ball"] {
                let id = world.entity_id(label).unwrap();
                let mut body = world.entity(id).unwrap().clone();
                let lift =
                    if body.kind == WorldObjectKind::Agent { 1.35 } else { live_food_projection::keepsake_lift(&body) };
                for (depth, wins) in [(0.1, false), (0.46, true)] {
                    body.position = Vec3f::new(p.x, front.y - depth - lift, p.z);
                    let frame = LiveBrainPresentationFrameResource::from_current_frame(
                        LiveBrainPresentationFrame::try_new(vec![], world.tick(), vec![body.clone()]).unwrap(),
                    );
                    let hover = station_front(&world, ray, ground, Some(id), &frame.current, &surface);
                    assert_eq!(hover, wins.then_some(front), "{kind} {label} depth {depth}");
                    assert_eq!(kiln::Kiln::default().pick(&world, ray, Some(&frame), &surface), wins);
                }
            }
        }
    }

    #[cfg(feature = "production-voxel-frontend")]
    #[test]
    fn station_pointer_yields_to_hand_actions() {
        let id = WorldEntityId(1);
        let mut hand = HandInteraction::default();
        assert!(hand.can_point_at_station(1.));
        hand.leading = Some(id);
        assert!(!hand.can_point_at_station(1.));
        hand.leading = None;
        hand.pin(id);
        assert!(!hand.can_point_at_station(1.));
        hand.stored();
        hand.release_until = 1.18;
        assert!(!hand.can_point_at_station(1.));
        assert!(hand.can_point_at_station(1.2));
        hand.stroke = Some((id, 1.2));
        assert!(!hand.can_point_at_station(1.2));
    }

    #[test]
    fn eye_level_portrait_can_pick_the_nearest_head_without_a_floor_hit() {
        let world = alife_world::HeadlessScenarioBuilder::new(17)
            .agent("near", OrganismId(1), Vec3f::ZERO)
            .agent("far", OrganismId(2), Vec3f::new(0., 0., -3.))
            .build()
            .unwrap();
        let frame = LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap();
        let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
        let pick = |x, far| {
            let ray = bevy::shape::Ray3d::new(Vec3::new(x, 1.35, 3.), Dir3::new(Vec3::NEG_Z).unwrap());
            assert!(ray.intersect_plane(Vec3::ZERO, InfinitePlane3d::default()).is_none());
            body_before_far_plane(&frame.current, &surface, &ray, far, None)
        };
        let head = pick(0., 30.).unwrap();
        assert_eq!(head.kind, StableVoxelRefKind::Creature);
        assert_eq!(head.stable_id, world.entity_id("near"));
        assert!(pick(2., 30.).is_none());
        assert!(pick(0., 2.).is_none());
    }
}
