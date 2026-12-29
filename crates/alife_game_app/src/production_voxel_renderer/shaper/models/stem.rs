//! Sample the displayed meshes before Shaper consumes the button-down.
//! Input still owns UI capture, terrain depth, modifiers and stroke lifetime.
use super::*;
use bevy::{
    gltf::GltfMeshName,
    picking::mesh_picking::ray_cast::{MeshRayCast, MeshRayCastSettings, RayCastVisibility},
    shape::{Aabb3d, Ray3d, RayCast3d},
};

#[cfg(test)]
mod tests;

pub(super) fn install(app: &mut App) {
    app.add_systems(
        Update,
        sample.in_set(ProductionVoxelPresentationSet::Input).before(input).run_if(menu::world_input_allowed),
    );
}

#[derive(Clone, Copy)]
pub(super) struct Hit {
    ray: Ray3d,
    depth: f32,
    revision: u64,
    base: Vec3,
    id: u64,
}

fn eligible(t: &Tray, press: bool, shift: bool) -> bool {
    t.open && matches!(t.tool, Tool::Grow(_)) && !shift && !t.erase && (press || !t.down || t.tend_only)
}

impl Stage {
    pub(in super::super) fn stem_hit(
        &self,
        tray: &Tray,
        ray: Ray3d,
        ground: Option<Vec3>,
        press: bool,
        shift: bool,
    ) -> Option<(Vec3, u64, u64)> {
        let hit = self.stem?;
        if !eligible(tray, press, shift)
            || hit.revision != self.village.as_ref()?.revision
            || hit.ray.origin != ray.origin
            || hit.ray.direction != ray.direction
            || ground.is_some_and(|p| ray.origin.distance(p) <= hit.depth)
        {
            return None;
        }
        Some((hit.base, hit.revision, hit.id))
    }
}

type MeshLabels = (Option<&'static Name>, Option<&'static GltfMeshName>, Has<PortraitObstacle>);

#[derive(bevy::ecs::system::SystemParam)]
struct Stems<'w, 's> {
    rays: Option<MeshRayCast<'w, 's>>,
    names: Query<'w, 's, MeshLabels, With<Mesh3d>>,
    parents: Query<'w, 's, &'static ChildOf>,
    poses: Query<'w, 's, &'static GlobalTransform>,
}

impl Stems<'_, '_> {
    fn front(&mut self, stage: &Stage, ray: Ray3d, receipt: Option<u64>) -> Option<Hit> {
        let village = stage.village.as_ref()?;
        // Maturity removes the tree from growth on the same tick as the
        // acorn drop. Keep that one live receipt under the pointer.
        let ids = || village.growth.keys().copied().chain(receipt);
        let candidate = |id: u64| {
            let p = village.pieces.get(&id)?;
            let (root, kind) = stage.roots.get(&id)?;
            if !p.tree() || *kind != p.kind {
                return None;
            }
            let base = self.poses.get(*root).ok()?.translation();
            (base.xz() == Vec2::new(p.x, p.z)).then_some((*root, base, p.scale))
        };
        // Reject open space before a scene cast. The box only gates the
        // query. At later ages only the lower trunk is a new target.
        let cast = RayCast3d::new(ray.origin, ray.direction, 4000.);
        const TRUNK_HEIGHT: f32 = 3.5;
        if !ids().any(|id| {
            let Some((_, base, scale)) = candidate(id) else { return false };
            let age = village.progress(id);
            let (radius, height) = if age < 0.56 { (1.5, 1.6 + 16. * age) } else { (ROOT_REACH, TRUNK_HEIGHT) };
            let bounds = Aabb3d::from_min_max(
                base - Vec3::new(radius, 0.2, radius) * scale,
                base + Vec3::new(radius, height, radius) * scale,
            );
            cast.aabb_intersection_at(&bounds).is_some()
        }) {
            return None;
        }
        let filter = |e| {
            let Ok((name, mesh, obstacle)) = self.names.get(e) else { return false };
            // Alpha-cutout canopy cards have transparent gaps and no solid
            // picking surface. Buildings and foreground trunks stop the ray.
            if mesh.is_some_and(|m| m.0.starts_with("Canopy_")) {
                return false;
            }
            (obstacle || mesh.is_some() || name.is_some_and(|n| n.as_str() == "Seedling"))
                && !stage.ghost.as_ref().is_some_and(|(ghost, _)| self.parents.iter_ancestors(e).any(|a| a == *ghost))
        };
        let settings = MeshRayCastSettings::default()
            .with_visibility(RayCastVisibility::Visible)
            .with_filter(&filter)
            .always_early_exit();
        let &(entity, ref hit) = self.rays.as_mut()?.cast_ray(ray, &settings).first()?;
        let (name, mesh, _) = self.names.get(entity).ok()?;
        let shoot = name.is_some_and(|n| n.as_str() == "Seedling");
        if !shoot && !mesh.is_some_and(|m| m.0.starts_with("Wood_") || m.0.starts_with("Body_")) {
            return None;
        }
        let depth = hit.distance;
        let point = ray.get_point(depth);
        ids().find_map(|id| {
            let (root, base, scale) = candidate(id)?;
            if !self.parents.iter_ancestors(entity).any(|e| e == root) {
                return None;
            }
            // Follow the shoot even when its own parent is the hidden adult.
            // For wood accept only the stem near the root, never distant limbs.
            let trunk =
                point.y - base.y <= TRUNK_HEIGHT * scale && point.xz().distance(base.xz()) <= ROOT_REACH * scale;
            (depth > 0. && (shoot || trunk)).then_some(Hit { ray, depth, revision: village.revision, base, id })
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn sample(
    stage: Option<ResMut<Stage>>,
    tray: Res<Tray>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut events: MessageReader<bevy::window::WindowEvent>,
    windows: Query<(Entity, &Window), With<PrimaryWindow>>,
    view: Query<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>,
    mut stems: Stems,
) {
    let pressed = mouse.just_pressed(MouseButton::Left);
    let mut shift = keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let mut press_at = None;
    if pressed && eligible(&tray, true, false) {
        if let Ok((window, _)) = windows.single() {
            // Match input's first press before deciding whether to cast. A
            // later Shift transition must neither hide nor select a stem.
            let batch = events.read().collect::<Vec<_>>();
            shift = shift_at_button(&batch, window, MouseButton::Left, true, &keys).unwrap_or(shift);
            press_at = left_press_position(batch.into_iter(), window);
        }
    }
    events.clear();
    let Some(mut stage) = stage else { return };
    if stage.stem.is_some() {
        stage.stem = None;
    }
    let receipt = tray.tending.as_ref().and_then(|g| {
        let root = g.root.as_ref()?;
        (!pressed && g.dropped?.plant == root.id).then_some(root.id)
    });
    if !eligible(&tray, pressed, shift)
        || (receipt.is_none() && stage.village.as_ref().is_none_or(|v| v.growth.is_empty()))
    {
        return;
    }
    let Ok((_, win)) = windows.single() else { return };
    let Some(cursor) = press_at.or_else(|| win.cursor_position()) else { return };
    let Ok((camera, pose)) = view.single() else { return };
    if win.focused && camera.is_active && camera_navigation::game_viewport(win, Some(camera)).contains(cursor) {
        if let Ok(ray) = camera.viewport_to_world(pose, cursor) {
            stage.stem = stems.front(&stage, ray, receipt);
        }
    }
}
