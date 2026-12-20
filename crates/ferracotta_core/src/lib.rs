//! Engine-agnostic procedural creature creator core.
//!
//! Provides versioned creature blueprints supporting both smooth-min SDF
//! spines and rigged character bases, pure-Rust Surface Nets meshing, raycast surface
//! snapping, bilateral symmetry, procedural IK/gait animation and visual inheritance.
#![doc = include_str!("../README.md")]

pub mod blueprint;
pub mod catalog;
mod classification;
pub use classification::{PartCategory, PartTag};
pub mod design;
pub mod edit;
pub use design::{BodyDesign, BrushKind, FinishMask, PartDesign, SourceMesh, Stamp, MAX_SOURCE_VERTICES, MAX_STAMPS};
pub mod genetics;
pub mod glb;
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
pub use part::PartBlueprint;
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
    resolve_limb_joint_points, solve_creature_pose, solve_fabrik, solve_two_bone_ik, AnimationActivity,
    SolvedCreaturePose, SolvedLimbAttachmentPoint, SolvedLimbPose,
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
            CreatureBlueprint::preset_hearthling_hybrid(),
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
    fn sdf_raycast_hits_surface_and_snaps_anchor() {
        let bp = CreatureBlueprint::preset_biped();
        let sdf = SpineSdf::from_blueprint(&bp);
        let hit = sdf.raycast([2.0, 0.66, 0.0], [-1.0, 0.0, 0.0], 5.0).expect("lateral ray must hit torso");
        assert!(sdf.eval(hit.position).abs() < 2.0e-3);
        assert!(hit.normal[0] > 0.5, "hit normal should face +X, got {:?}", hit.normal);

        let anchor = sdf.hit_to_surface_anchor(hit, 0.02);
        let resolved = sdf.resolve_anchor(&anchor, SymmetryMode::BilateralX);
        assert_eq!(resolved.len(), 2);
        assert!((resolved[0].position[0] + resolved[1].position[0]).abs() < 1.0e-4);
        assert!((resolved[0].position[1] - resolved[1].position[1]).abs() < 1.0e-4);
    }

    #[test]
    fn morphology_metrics_reflect_real_physical_tradeoffs() {
        let catalog = PartCatalog::starter_library();
        let small = CreatureBlueprint::preset_serpent();
        let mut large = CreatureBlueprint::preset_quadruped();
        if let BodyCore::SdfSpine { nodes, .. } = &mut large.core {
            for n in nodes.iter_mut() {
                n.radius = (n.radius * 1.45).min(0.8);
            }
        }
        // Add armor shell plate to large creature.
        large.attachments.push(ModularAttachment {
            design: Default::default(),
            id: large.next_attachment_id(),
            part_id: "shell-plate".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 1,
                t: 0.5,
                radial_dir: [0.0, 1.0, 0.0],
                embed_depth: 0.02,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [1.2, 1.2, 1.2],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });

        let m_small = analyze_morphology(&small, &catalog);
        let m_large = analyze_morphology(&large, &catalog);

        assert_eq!(m_small.leg_count, 0);
        assert_eq!(m_large.leg_count, 4);
        assert!(m_large.total_volume_m3 > m_small.total_volume_m3 * 2.0);
        assert!(m_large.metabolic_cost_index > m_small.metabolic_cost_index);
        assert!(m_large.armor_score > m_small.armor_score);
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
            CreatureBlueprint::preset_hearthling_hybrid(),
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
        assert_eq!(catalog.len(), 74);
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

    #[test]
    fn limb_root_collars_and_limb_joint_attachments_and_complexity_work() {
        let mut bp = CreatureBlueprint::preset_biped();
        let sdf_with_collars = SpineSdf::from_blueprint(&bp);
        assert!(sdf_with_collars.limb_collar_count() >= 4, "expected bilateral arms + legs + tail collars");

        let catalog = PartCatalog::starter_library();
        let m_before = analyze_morphology(&bp, &catalog);

        // Attach a horn directly onto the grabber arm (attachment id 4, segment 1).
        bp.attachments.push(ModularAttachment {
            design: Default::default(),
            id: bp.next_attachment_id(),
            part_id: "horn-curved".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::LimbJoint {
                parent_attachment_id: 4,
                segment_index: 1,
                t: 0.65,
                radial_dir: [0.0, 0.2, 1.0],
                parent_mirrored: false,
            },
            symmetry: SymmetryMode::BilateralX,
            scale: [0.7, 0.7, 0.7],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        bp.validate().expect("LimbJoint attachment must validate");
        let json = bp.to_json_pretty().expect("serialize LimbJoint");
        let round = CreatureBlueprint::from_json(&json).expect("deserialize LimbJoint");
        assert_eq!(bp, round);

        let pose = solve_creature_pose(&bp, AnimationActivity::Moving, 0.4, 0.9, 0.0);
        let pts =
            resolve_limb_joint_points(&bp, &pose, &bp.attachments.last().unwrap().anchor, SymmetryMode::BilateralX);
        assert_eq!(pts.len(), 2, "bilateral limb-mounted part should resolve on both arms");
        for pt in pts {
            assert!(math::all_finite(pt.position));
            assert!(math::all_finite(pt.normal));
        }

        let m_after = analyze_morphology(&bp, &catalog);
        assert!(m_after.complexity_points > m_before.complexity_points);
        assert_eq!(m_after.complexity_budget, 100);

        // Verify 1-click auto-generation of editable Baby, Male, Pregnant & Elder variants!
        bp.auto_generate_variants();
        bp.validate().expect("blueprint with auto-generated variants must validate");
        let vars = bp.variants.as_ref().expect("variants generated");
        let m_baby = analyze_morphology(&vars.baby, &catalog);
        let m_adult = analyze_morphology(&bp, &catalog);
        let m_male = analyze_morphology(&vars.male, &catalog);
        let m_preg = analyze_morphology(&vars.pregnant, &catalog);
        assert!(m_baby.height_m < m_adult.height_m, "baby should be shorter than adult");
        assert!(m_male.total_volume_m3 > m_adult.total_volume_m3, "male should be slightly broader");
        assert!(m_preg.torso_volume_m3 > m_adult.torso_volume_m3, "pregnant belly should have larger torso volume");
        let json_vars = bp.to_json_pretty().expect("serialize with variants");
        let round_vars = CreatureBlueprint::from_json(&json_vars).expect("round-trip variants");
        assert_eq!(bp, round_vars);
    }

    #[test]
    fn stabilized_frames_mirror_symmetry_and_ecology_invariants_hold() {
        // 1. Attachment frame must never flip local +Y near frontal -Z normals.
        for normal in [
            [0.0, 0.0, -1.0],
            [0.0, 0.05, -0.9987],
            [0.0, -0.05, -0.9987],
            [0.46, 0.24, -0.85],
            [-0.46, 0.24, -0.85],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            let q = math::attachment_frame_quat(normal);
            let up = math::quat_rotate(q, [0.0, 1.0, 0.0]);
            assert!(up[1] > 0.4, "attachment_frame_quat({normal:?}) flipped local +Y -> {up:?}");
        }

        // 2. Bilateral frame + X-mirrored local mesh must mirror exact 3D points across creature X=0.
        let n_right = math::normalize_or([0.62, 0.31, -0.72], [1.0, 0.0, 0.0]);
        let n_left = math::mirror_x(n_right);
        let q_r = math::attachment_frame_quat(n_right);
        let q_l = math::attachment_frame_quat(n_left);
        let sample_local = [-0.14, 0.07, 0.26];
        let world_r = math::quat_rotate(q_r, sample_local);
        let world_l = math::quat_rotate(q_l, math::mirror_x(sample_local));
        let expected_l = math::mirror_x(world_r);
        assert!(
            len(sub(world_l, expected_l)) < 1.0e-4,
            "bilateral mirror mismatch: got {world_l:?}, expected {expected_l:?}"
        );

        // 3. Aquatic parts boost swim_score without granting airborne lift/glide.
        let catalog = PartCatalog::starter_library();
        let mut swimmer = CreatureBlueprint::preset_serpent();
        swimmer.coat.surface = SurfaceTexture::Slime;
        swimmer.coat.fur_fluff = 0.95; // Must NOT grant invisible fur insulation on Slime!
        swimmer.attachments.push(ModularAttachment {
            design: Default::default(),
            id: swimmer.next_attachment_id(),
            part_id: "fin-dorsal".into(),
            role: PartRole::WingOrFin,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 2,
                t: 0.5,
                radial_dir: [0.0, 1.0, 0.0],
                embed_depth: 0.02,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        let m_swim = analyze_morphology(&swimmer, &catalog);
        assert_eq!(m_swim.lift_score, 0.0, "dorsal fin must not grant airborne lift");
        assert!(m_swim.swim_score > 0.5, "aquatic slime serpent should swim well");
        assert!(
            m_swim.heat_tolerance > 0.9,
            "slime surface must ignore leftover fur_fluff, got heat_tolerance={}",
            m_swim.heat_tolerance
        );

        // 4. Single limb-mounted attachment preserves parent_mirrored side and exact instance count.
        let mut bp = CreatureBlueprint::preset_biped();
        let single_limb_child = ModularAttachment {
            design: Default::default(),
            id: bp.next_attachment_id(),
            part_id: "horn-tusk".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::LimbJoint {
                parent_attachment_id: 4,
                segment_index: 1,
                t: 0.5,
                radial_dir: [1.0, 0.0, 0.0],
                parent_mirrored: true,
            },
            symmetry: SymmetryMode::Single,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        };
        bp.attachments.push(single_limb_child.clone());
        assert_eq!(bp.resolved_instance_count(&single_limb_child), 1);
        let pose = solve_creature_pose(&bp, AnimationActivity::Idle, 0.0, 0.0, 0.0);
        let pts = resolve_limb_joint_points(&bp, &pose, &single_limb_child.anchor, single_limb_child.symmetry);
        assert_eq!(pts.len(), 1);
        assert!(pts[0].mirrored, "Single LimbJoint must preserve parent_mirrored=true side");
    }
}
