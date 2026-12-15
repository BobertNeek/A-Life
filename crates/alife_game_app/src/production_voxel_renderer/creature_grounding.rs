//! Ground the displayed pose, including its articulated parts, on displayed terrain.
use super::*;
use bevy::camera::primitives::Aabb;

#[derive(Resource)]
pub(super) struct SelectedTerrain(pub alife_world::WorldTerrain);

#[cfg(test)]
mod selected_terrain_tests {
    use super::*;
    #[test]
    fn visual_grounding_uses_the_selected_world_surface() {
        let terrain = alife_world::WorldTerrain::new(
            alife_world::TerrainData {
                width: 2,
                depth: 2,
                origin_x: 1000.0,
                origin_z: 2000.0,
                spacing: 10.0,
                heights: vec![4.0, 6.0, 4.0, 6.0],
                obstacles: vec![],
                water_level: None,
            },
            Default::default(),
        )
        .unwrap();
        let mut rendered = RenderedTerrainSurface::from_meshes(std::iter::empty(), 1.0);
        rendered.set_surface(Some(terrain.surface().clone()));
        assert_eq!(rendered.height(Vec3::new(1005.0, 0.0, 2005.0)), Some(5.0));
        assert_eq!(rendered.height(Vec3::ZERO), None);
    }
}

#[derive(Resource)]
pub(super) struct RenderedTerrainSurface {
    surface: Option<std::sync::Arc<alife_world::TerrainSurface>>,
    stride: f32,
    quads: BTreeMap<VoxelTileCoord, [[f32; 3]; 4]>,
}

impl RenderedTerrainSurface {
    pub(super) fn from_meshes<'a>(meshes: impl IntoIterator<Item = &'a Mesh>, stride: f32) -> Self {
        let mut quads = BTreeMap::new();
        for mesh in meshes {
            let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                continue;
            };
            for quad in positions.as_chunks::<4>().0 {
                let tile = VoxelTileCoord::new(
                    (quad[0][0] + stride * 0.5 - 0.5).round() as i32,
                    (quad[0][2] + stride * 0.5 - 0.5).round() as i32,
                );
                quads.insert(tile, [quad[0], quad[1], quad[2], quad[3]]);
            }
        }
        Self {
            stride,
            quads,
            surface: None,
        }
    }

    pub(super) fn set_surface(
        &mut self,
        surface: Option<std::sync::Arc<alife_world::TerrainSurface>>,
    ) {
        self.surface = surface;
    }

    pub(super) fn height(&self, position: Vec3) -> Option<f32> {
        if let Some(surface) = self.surface.as_ref() {
            return surface.height(position.x, position.z);
        }
        let cell = |coordinate: f32| {
            ((coordinate + self.stride * 0.5 - 0.5) / self.stride).floor() as i32
                * self.stride as i32
        };
        let [a, b, c, d] = *self
            .quads
            .get(&VoxelTileCoord::new(cell(position.x), cell(position.z)))?;
        let u = ((position.x - a[0]) / self.stride).clamp(0.0, 1.0);
        let v = ((position.z - a[2]) / self.stride).clamp(0.0, 1.0);
        // Match the terrain mesh's two triangles, including corner relief.
        Some(if v >= u {
            a[1] * (1.0 - v) + b[1] * (v - u) + c[1] * u
        } else {
            a[1] * (1.0 - u) + c[1] * v + d[1] * (u - v)
        })
    }
}

pub(super) fn ground_creatures(
    hand: Option<Res<god_hand::HandInteraction>>,
    surface_mesh: Res<RenderedTerrainSurface>,
    mut roots: bevy::prelude::Query<
        (
            &mut Transform,
            &Fvr04ProductionCreatureVisualMarker,
            &Children,
            Option<&hearthling::HearthlingVisual>,
        ),
        With<ProductionCreatureAssemblyRoot>,
    >,
    parts: bevy::prelude::Query<(&Transform, &Aabb), Without<ProductionCreatureAssemblyRoot>>,
) {
    for (mut root, visual, children, hearthling) in &mut roots {
        if hand
            .as_ref()
            .is_some_and(|h| h.held == Some(visual.stable_id))
        {
            continue;
        }
        let mut lowest = f32::INFINITY;
        let mut surface = surface_mesh
            .height(root.translation)
            .unwrap_or(visual.surface_height);
        if let Some(hearthling) = hearthling {
            // The Blender clips keep their lowest deformed vertex at local Y=0.
            // Sample both contacts on the same triangles used by the terrain renderer.
            let radius = hearthling.contact_radius(&root);
            for x in [-radius, radius] {
                let contact = root.translation + root.rotation * Vec3::new(x, 0.0, 0.0);
                surface = surface.max(surface_mesh.height(contact).unwrap_or(surface));
            }
            let next_y = surface + 0.025;
            if root.translation.y.to_bits() != next_y.to_bits() {
                root.translation.y = next_y;
            }
            continue;
        }
        for child in children.iter() {
            let Ok((part, aabb)) = parts.get(*child) else {
                continue;
            };
            let bounds = CreatureVisualBounds::new(aabb.min().to_array(), aabb.max().to_array());
            for corner in bounds.corners() {
                let point =
                    root.rotation * (root.scale * part.transform_point(Vec3::from_array(corner)));
                lowest = lowest.min(point.y);
                if let Some(height) = surface_mesh.height(root.translation + point) {
                    surface = surface.max(height);
                }
            }
        }
        let next_y = if lowest.is_finite() {
            surface + 0.04 - lowest
        } else {
            grounded_root_height(
                surface,
                0.04,
                visual.local_bounds,
                root.scale.to_array(),
                bevy::math::Mat3::from_quat(root.rotation).to_cols_array(),
            )
        };
        if root.translation.y.to_bits() != next_y.to_bits() {
            root.translation.y = next_y;
        }
    }
}
