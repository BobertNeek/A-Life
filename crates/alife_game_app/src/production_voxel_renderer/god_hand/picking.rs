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

