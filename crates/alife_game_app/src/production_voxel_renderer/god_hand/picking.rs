//! A head or a raised hand can project against the sky in a low portrait.
//! Pick the body without inventing a ground point for walking or dropping.
use super::*;

#[derive(bevy::ecs::system::SystemParam)]
pub(in crate::production_voxel_renderer) struct HandPicking<'w, 's> {
    pub(super) surface: Res<'w, creature_grounding::RenderedTerrainSurface>,
    views: Query<
        'w,
        's,
        (&'static Camera, &'static GlobalTransform, &'static Projection),
        With<Fvr03ProductionVoxelCamera>,
    >,
    ui: Query<'w, 's, &'static UiPointer>,
    conversation: Option<Res<'w, ProductionConversationLineageUiState>>,
    review: Option<Res<'w, graphics_capture::ReviewPointer>>,
}

impl HandPicking<'_, '_> {
    pub(super) fn silhouette(
        &self,
        window: &Window,
        frame: &LiveBrainPresentationFrame,
        chime: impl FnOnce() -> Option<WorldEntityId>,
    ) -> Option<StableVoxelObjectRef> {
        if self.review.is_some()
            || self.ui.iter().any(|i| *i != UiPointer::None)
            || self.conversation.as_ref().is_some_and(|s| s.blocks_world_shortcuts())
        {
            return None;
        }
        let (camera, pose, Projection::Perspective(lens)) = self.views.single().ok()? else {
            return None;
        };
        let cursor =
            camera_navigation::viewport_cursor(window, camera_navigation::game_viewport(window, Some(camera)))?;
        let ray = camera.viewport_to_world(pose, cursor).ok()?;
        body_before_far_plane(frame, &self.surface, &ray, lens.far, chime())
    }
}

fn body_before_far_plane(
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

#[cfg(test)]
mod tests {
    use super::*;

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
