#![doc = include_str!("../README.md")]

pub mod blueprint;
pub mod catalog;
mod classification;
pub use classification::{PartCategory, PartTag};
pub mod design;
pub mod edit;
pub use design::{
    AttachmentFrame, BodyDesign, BrushKind, FinishMask, FinishSettings, PaintStyle, PartDesign, SourceMesh, Stamp,
    MAX_SOURCE_VERTICES, MAX_STAMPS,
};
pub mod genetics;
pub mod glb;
pub mod rig;
pub use glb::export_glb;
pub mod ik;
mod import;
pub use import::{ImportMode, ImportPlan};
mod starters;
pub use starters::{Starter, STARTERS};
pub mod math;
pub mod mesher;
mod part;
pub mod regions;
pub use regions::{bake_regions, SurfacePiece, SurfaceRegion};
pub mod topology;
pub use part::{PartBlueprint, SocketAlignment};
#[cfg(any(feature = "metrics", test))]
pub mod metrics;
pub mod sdf;

pub use blueprint::{
    AttachmentAnchor, BlueprintError, BodyCore, CoatAppearance, CoatPattern, CreatureBlueprint, CreatureFormId,
    CreatureVariantSet, EndEffectorKind, LimbChain, LimbSegment, ModularAttachment, PartRole, SpineNode,
    SurfaceTexture, SymmetryMode, CREATURE_BLUEPRINT_SCHEMA, CREATURE_BLUEPRINT_SCHEMA_VERSION,
};
pub use catalog::{PartCatalog, PartDescriptor, STARTER_PART_CATEGORIES};
pub use genetics::{crossover_and_mutate, resample_spine, BreedingConfig};
pub use ik::{
    resolve_attachment_points, resolve_attachment_root_position, resolve_limb_joint_points, resolve_mounted_points,
    solve_creature_pose, solve_fabrik, solve_leg_chain, solve_two_bone_ik, AnimationActivity, SolvedCreaturePose,
    SolvedLimbAttachmentPoint, SolvedLimbPose,
};
pub use mesher::{
    bake_body_mesh, bake_limb_chain_mesh, bake_procedural_part_mesh, bake_sdf_surface_nets, evaluate_coat_color,
    mirror_baked_mesh_x, BakedMesh, MeshConfig,
};
#[cfg(any(feature = "metrics", test))]
pub use metrics::{analyze_morphology, DietKind, MorphologyMetrics};
pub use sdf::{canonical_socket_position, ResolvedAttachmentPoint, SdfHit, SdfSample, SpineSdf};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{cross, dot, len, normalize_or, sub};

    #[test]
    fn all_presets_validate_and_round_trip_json_and_digest() {
        let presets = [
            CreatureBlueprint::default(),
            CreatureBlueprint::preset_blank(),
            CreatureBlueprint::preset_glider(),
            CreatureBlueprint::preset_biped(),
            CreatureBlueprint::preset_quadruped(),
            CreatureBlueprint::preset_serpent(),
            CreatureBlueprint::preset_rigged_hybrid(),
        ];
        for bp in presets {
            bp.validate().expect("preset must validate");
            let json = bp.to_json_pretty().expect("serialize blueprint");
            let decoded = CreatureBlueprint::from_json(&json).expect("deserialize blueprint");
            assert_eq!(bp, decoded);
            assert_eq!(bp.digest(), decoded.digest());
            assert_eq!(bp.digest_hex().len(), 64);
        }
    }

    #[test]
    fn sdf_surface_nets_produces_outward_wound_smooth_meshes() {
        let presets = [
            CreatureBlueprint::default(),
            CreatureBlueprint::preset_biped(),
            CreatureBlueprint::preset_quadruped(),
            CreatureBlueprint::preset_serpent(),
        ];
        for bp in presets {
            let sdf = SpineSdf::from_blueprint(&bp);
            let mesh = bake_body_mesh(&bp, MeshConfig::INTERACTIVE);
            assert!(!mesh.is_empty(), "{} baked empty mesh", bp.name);
            assert!(mesh.triangle_count() > 200);
            assert_eq!(mesh.positions.len(), mesh.normals.len());
            assert_eq!(mesh.positions.len(), mesh.uvs.len());
            assert_eq!(mesh.positions.len(), mesh.colors.len());
            assert_eq!(mesh.positions.len(), mesh.joint_indices.len());
            assert_eq!(mesh.positions.len(), mesh.joint_weights.len());

            // Verify every vertex has normalized skin weights and finite coordinates.
            for (i, pos) in mesh.positions.iter().enumerate() {
                assert!(math::all_finite(*pos));
                let wsum: f32 = mesh.joint_weights[i].iter().sum();
                assert!((wsum - 1.0).abs() < 1.0e-3, "skin weights must sum to 1, got {wsum}");
                let d = sdf.eval(*pos);
                assert!(d.abs() < 0.05, "surface vertex drifted too far from zero isosurface: {d}");
            }

            // Verify majority (>95%) of triangles are wound strictly outward relative to analytic SDF normal.
            let mut outward = 0usize;
            let mut total = 0usize;
            for tri in mesh.indices.as_chunks::<3>().0 {
                let a = mesh.positions[tri[0] as usize];
                let b = mesh.positions[tri[1] as usize];
                let c = mesh.positions[tri[2] as usize];
                let face_n = cross(sub(b, a), sub(c, a));
                if len(face_n) < 1.0e-8 {
                    continue;
                }
                let unit_face_n = normalize_or(face_n, [0.0, 1.0, 0.0]);
                let centroid = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
                let sdf_n = sdf.normal(centroid);
                if dot(unit_face_n, sdf_n) > 0.0 {
                    outward += 1;
                }
                total += 1;
            }
            let ratio = outward as f32 / total.max(1) as f32;
            assert!(
                ratio > 0.98,
                "{}: expected >98% outward-wound triangles, got {:.2}% ({outward}/{total})",
                bp.name,
                ratio * 100.0
            );
        }
    }

    #[test]
    fn procedural_ik_poses_are_finite_and_grounded_across_activities() {
        let presets = [
            CreatureBlueprint::preset_biped(),
            CreatureBlueprint::preset_quadruped(),
            CreatureBlueprint::preset_serpent(),
        ];
        let activities = [
            AnimationActivity::Idle,
            AnimationActivity::Moving,
            AnimationActivity::Inspecting,
            AnimationActivity::Interacting,
            AnimationActivity::Resting,
            AnimationActivity::Sleeping,
            AnimationActivity::Signaling,
            AnimationActivity::Hurt,
            AnimationActivity::Afraid,
            AnimationActivity::Curious,
        ];

        for bp in presets {
            for act in activities {
                for step in 0..4 {
                    let pose = solve_creature_pose(&bp, act, step as f32 * 0.35, 0.85, 0.0);
                    assert!(pose.root_y_offset.is_finite());
                    assert!(math::all_finite(pose.root_rotation_xyz));
                    for sp in &pose.spine_positions {
                        assert!(math::all_finite(*sp));
                    }
                    for limb in &pose.limbs {
                        assert!(limb.joints.len() >= 2);
                        for j in &limb.joints {
                            assert!(math::all_finite(*j));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn breeding_produces_valid_offspring_across_100_random_crosses() {
        let pool = [
            CreatureBlueprint::preset_biped(),
            CreatureBlueprint::preset_quadruped(),
            CreatureBlueprint::preset_serpent(),
            CreatureBlueprint::preset_rigged_hybrid(),
        ];
        let cfg = BreedingConfig::default();
        for i in 0..100u64 {
            let pa = &pool[(i as usize) % pool.len()];
            let pb = &pool[((i as usize) / pool.len() + 1) % pool.len()];
            let child = crossover_and_mutate(pa, pb, 0xBEEF_0000 + i, cfg);
            child.validate().unwrap_or_else(|e| panic!("child {i} invalid: {e}"));
        }
    }

    #[test]
    fn all_starter_catalog_parts_bake_non_empty_procedural_meshes() {
        let catalog = PartCatalog::starter_library();
        assert_eq!(catalog.len(), 111);
        for cat in STARTER_PART_CATEGORIES {
            let count = catalog.iter_category(cat).count();
            assert!(count >= 6, "category '{cat}' has only {count} starter parts");
        }
        let coat = CoatAppearance::default();
        for desc in catalog.iter() {
            let mesh = if let Some(chain) = &desc.default_limb_chain {
                let mut joints = vec![[0.0, 0.0, 0.0]];
                let mut y = 0.0;
                for seg in &chain.segments {
                    y -= seg.length;
                    joints.push([0.0, y, 0.0]);
                }
                mesher::bake_profiled_limb(&desc.id, &joints, chain, 1.0, &coat)
            } else {
                bake_procedural_part_mesh(&desc.id, desc.default_role, &coat)
            };
            assert!(!mesh.is_empty(), "part {} baked empty", desc.id);
            for baked in [&mesh, &mirror_baked_mesh_x(&mesh)] {
                for tri in baked.indices.as_chunks::<3>().0 {
                    let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| i as usize);
                    let p = &baked.positions;
                    let n = &baked.normals;
                    let face = math::cross(math::sub(p[b], p[a]), math::sub(p[c], p[a]));
                    let normal = math::add(n[a], math::add(n[b], n[c]));
                    assert!(math::dot(face, normal) > 0.0, "degenerate or inverted triangle in {}: {tri:?}", desc.id);
                }
            }
        }
    }

}
