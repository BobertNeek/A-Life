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
    fn fitted_faces_keep_their_shape_and_socket_alignment_as_they_grow() {
        let mut bp = CreatureBlueprint::preset_biped();
        let BodyCore::SdfSpine { nodes, .. } = &bp.core else { unreachable!() };
        let source = SourceMesh {
            vertices: vec![[0.13, 0.91, -0.21], [-0.03, 1.05, -0.25], [0.17, 1.1, -0.22]],
            triangles: vec![[0, 1, 2]],
            colors: vec![],
            rest: nodes.clone(),
            contacts: vec![],
        };
        let sdf = SpineSdf::from_blueprint(&bp);
        bp.attachments.truncate(1);
        let anchor = sdf.cage_anchor(source.vertices[0], [0., 0., -1.]);
        let eye = &mut bp.attachments[0];
        eye.symmetry = SymmetryMode::Single;
        eye.anchor = anchor;
        bp.design.source = Some(source.into());
        let adult = bake_body_mesh(&bp, MeshConfig::INTERACTIVE);
        for form in [CreatureFormId::Baby, CreatureFormId::AdultMale, CreatureFormId::Elder] {
            let next = bp.generate_form(form);
            next.validate().unwrap();
            let mesh = bake_body_mesh(&next, MeshConfig::INTERACTIVE);
            let eye = &next.attachments[0];
            let scale = eye.scale[0] / bp.attachments[0].scale[0];
            if form == CreatureFormId::Baby {
                assert!(scale < 0.8);
            }
            assert_eq!(next.coat, bp.coat);
            assert_eq!(mesh.positions.len(), 3);
            for (point, original) in mesh.positions.iter().zip(&adult.positions) {
                assert!(math::distance(*point, math::scale(*original, scale)) < 1e-5);
            }
            let position = SpineSdf::from_blueprint(&next).resolve_anchor(&eye.anchor, eye.symmetry)[0].position;
            assert!(math::distance(position, mesh.positions[0]) < 1e-5);
        }
    }

    #[test]
    fn companion_starters_use_editable_registered_parts_in_all_forms() {
        let catalog = PartCatalog::starter_library();
        for id in ["biped", "ripple"] {
            let mut bp = CreatureBlueprint::starter(id).unwrap();
            let original = bp.clone();
            bp.auto_generate_variants();
            bp.validate().unwrap();
            for form in CreatureFormId::ALL {
                let shape = original.generate_form(form);
                shape.validate().unwrap();
                for a in &shape.attachments {
                    assert!(catalog.get(&a.part_id).is_some());
                    let part = PartBlueprint::from_attachment(&a.part_id, a).unwrap();
                    part.validate().unwrap();
                    assert_eq!(part.part.part_id, a.part_id);
                }
            }
            if id == "ripple" {
                let baby = original.generate_form(CreatureFormId::Baby);
                let adult_mark = &original.design.paint[0];
                let baby_mark = &baby.design.paint[0];
                assert!(baby_mark.center[1] < adult_mark.center[1]);
                assert!(baby_mark.radius < adult_mark.radius);
                assert_eq!(baby_mark.rgb, adult_mark.rgb);
            }
            assert_eq!(serde_json::from_slice::<CreatureBlueprint>(&serde_json::to_vec(&bp).unwrap()).unwrap(), bp);
        }
    }

    #[test]
    fn external_gill_fans_vertically_on_either_cheek() {
        let catalog = PartCatalog::starter_library();
        let gill = PartBlueprint::from_descriptor(catalog.get("gill-external").unwrap()).unwrap().part;
        for side in [-1., 1.] {
            let q = gill.frame_quat([side, 0., 0.]);
            let span = math::quat_rotate(q, [1., 0., 0.]);
            assert!(span[1].abs() > 0.99);
        }
    }

    #[test]
    fn generic_parts_keep_their_tray_and_role_when_saved() {
        use PartCategory::*;
        let catalog = PartCatalog::starter_library();
        for (id, group) in [
            ("head-round", Head),
            ("head-long", Head),
            ("brow-arch", Eyes),
            ("lash-fan", Eyes),
            ("mouth-lips", Mouths),
            ("tongue-round", Mouths),
            ("tongue-forked", Mouths),
            ("tooth-incisor", Mouths),
            ("tooth-fang", Mouths),
            ("arm-fivefinger", Hands),
            ("ear-bear", Ears),
            ("gill-external", Ears),
            ("wing-dragonfly", Wings),
            ("wing-butterfly", Wings),
        ] {
            let desc = catalog.get(id).unwrap();
            let recipe = PartBlueprint::from_descriptor(desc).unwrap();
            let saved: PartBlueprint = serde_json::from_slice(&serde_json::to_vec(&recipe).unwrap()).unwrap();
            assert_eq!(saved.category(), group, "{id}");
            assert_eq!(saved.part.role, desc.default_role, "{id}");
            assert_eq!(saved.part.symmetry, desc.default_symmetry, "{id}");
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

    #[test]
    fn dorsal_frame_and_orientation_invariants_hold() {
        // 1. dorsal_frame_quat never flips across the |normal.y| = 0.96 seam on upper or lower hemisphere.
        for normal in [
            [0.0, 1.0, 0.0],
            [0.0, 0.85, -0.52],
            [0.0, 0.85, 0.52],
            [0.0, 0.65, -0.76],
            [0.0, -1.0, 0.0],
            [0.5, -0.8, -0.3],
            [-0.5, -0.8, -0.3],
        ] {
            let q = math::dorsal_frame_quat(normal);
            let fwd = math::quat_rotate(q, [0.0, 1.0, 0.0]);
            assert!(fwd[2] < -0.5, "dorsal_frame_quat({normal:?}) flipped local +Y -> {fwd:?}");
        }
        // Continuity across the standard |normal.y| == 0.96 pole seam.
        let q_lo = math::dorsal_frame_quat([0.0, 0.955, -0.296]);
        let q_hi = math::dorsal_frame_quat([0.0, 0.965, -0.262]);
        let y_lo = math::quat_rotate(q_lo, [0.0, 1.0, 0.0]);
        let y_hi = math::quat_rotate(q_hi, [0.0, 1.0, 0.0]);
        assert!(math::dot(y_lo, y_hi) > 0.99, "dorsal_frame_quat discontinuity at 0.96 seam: {y_lo:?} vs {y_hi:?}");
        // Chest normal (|normal.z| >= 0.96) keeps local +Y pointing UP so mantles drape downward.
        let chest_up = math::quat_rotate(math::dorsal_frame_quat([0.0, -0.2, -0.98]), [0.0, 1.0, 0.0]);
        assert!(chest_up[1] > 0.9, "chest dorsal_frame_quat should keep +Y up, got {chest_up:?}");

        // Bilateral mirror invariance of dorsal_frame_quat.
        let n_r = math::normalize_or([0.5, -0.8, -0.3], [0.0, -1.0, 0.0]);
        let p_loc = [0.04, 0.11, 0.03];
        let w_r = math::quat_rotate(math::dorsal_frame_quat(n_r), p_loc);
        let w_l = math::quat_rotate(math::dorsal_frame_quat(math::mirror_x(n_r)), math::mirror_x(p_loc));
        assert!(len(sub(w_l, math::mirror_x(w_r))) < 1.0e-4, "dorsal bilateral mirror mismatch");

        // 2. AttachmentFrame::Standard omits `frame` in JSON; Dorsal changes digest and enables dorsal frame.
        let mut att = CreatureBlueprint::preset_blank();
        let default_json = serde_json::to_string(&PartDesign::default()).unwrap();
        assert!(!default_json.contains("frame"), "Standard frame must be skipped in JSON");
        let base_digest = att.digest();
        att.attachments.push(ModularAttachment {
            design: PartDesign { frame: AttachmentFrame::Dorsal, ..Default::default() },
            id: 1,
            part_id: "mesh".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 0,
                t: 0.5,
                radial_dir: [0.0, 0.85, -0.52],
                embed_depth: 0.02,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        assert!(att.attachments[0].uses_dorsal_frame());
        assert_ne!(att.digest(), base_digest);

        let coat = CoatAppearance::default();

        // 3. Standalone feet extend forward (+Y) and downward (+Z) in dorsal_frame_quat space.
        for id in ["foot-paw", "foot-hoof", "foot-talon", "foot-webbed", "foot-pad", "foot-boot", "foot-flipper"] {
            let m = bake_procedural_part_mesh(id, PartRole::ArmorOrOrnament, &coat);
            assert!(m.bounds_max[1] > 0.05, "{id} toes must extend forward along +Y, got {:?}", m.bounds_max);
            assert!(m.bounds_max[2] > 0.03, "{id} must have downward depth along +Z, got {:?}", m.bounds_max);
        }

        // 4. Tip-snapped feet on thick leg-stout connect to tip with zero vertical gap and flat sole at tip.y - r.
        let joints = [[0.2, 0.5, 0.0], [0.2, 0.25, -0.04], [0.2, 0.10, 0.0]];
        let r = 0.095;
        for (ee, tip_id) in [
            (EndEffectorKind::Paw, "foot-paw"),
            (EndEffectorKind::Webbed, "foot-webbed"),
            (EndEffectorKind::Pad, "foot-pad"),
            (EndEffectorKind::Pad, "foot-boot"),
            (EndEffectorKind::Talon, "foot-talon"),
            (EndEffectorKind::Flipper, "foot-flipper"),
            (EndEffectorKind::Hoof, "foot-hoof"),
        ] {
            let chain = LimbChain {
                segments: vec![LimbSegment::new(0.22, 0.125, 0.105), LimbSegment::new(0.20, 0.102, r)],
                pole_dir: [0.0, 0.0, -1.0],
                end_effector: ee,
            };
            let m = mesher::bake_limb_with_tip("leg-stout", tip_id, &joints, &chain, 1.0, &coat);
            let min_y = m.bounds_min[1];
            assert!(
                (min_y - (joints[2][1] - r)).abs() < 0.015,
                "{tip_id} sole should sit near tip.y - r ({}), got {min_y}",
                joints[2][1] - r
            );
        }

        // 5. Whiskers sweep rearward on cheek; horn-tusk curves outward on jaw; horn-curved clears midline.
        let whisker = bake_procedural_part_mesh("whisker-tuft", PartRole::ChemicalSensor, &coat);
        let q_cheek = math::attachment_frame_quat(math::normalize_or([0.8, 0.0, -0.6], [1.0, 0.0, 0.0]));
        let w_max_z =
            whisker.positions.iter().map(|&p| math::quat_rotate(q_cheek, p)[2]).fold(f32::NEG_INFINITY, f32::max);
        assert!(w_max_z > 0.02, "whisker-tuft should sweep rearward (+Z) on cheek, got max_z={w_max_z}");

        let tusk = bake_procedural_part_mesh("horn-tusk", PartRole::ArmorOrOrnament, &coat);
        let q_jaw = math::attachment_frame_quat(math::normalize_or([0.5, -0.25, -0.85], [0.0, 0.0, -1.0]));
        let t_tip = tusk.positions.iter().copied().max_by(|a, b| a[2].total_cmp(&b[2])).unwrap();
        let t_world = math::quat_rotate(q_jaw, t_tip);
        assert!(t_world[0] > 0.09 && t_world[1] > 0.06, "horn-tusk should curve outward & up on jaw, got {t_world:?}");

        let curved = bake_procedural_part_mesh("horn-curved", PartRole::ArmorOrOrnament, &coat);
        let c_tip = curved.positions.iter().copied().max_by(|a, b| a[2].total_cmp(&b[2])).unwrap();
        for n in [[0.45, 0.80, -0.35], [0.31, 0.92, 0.20]] {
            let q = math::attachment_frame_quat(math::normalize_or(n, [0.0, 1.0, 0.0]));
            let w = math::quat_rotate(q, c_tip);
            assert!(w[0] > 0.06, "horn-curved tip should clear midline on {n:?}, got {w:?}");
        }

        // 6. ear-brush extends outward along +Z; tuft-forelock sweeps rearward on both top and forehead.
        let ear = bake_procedural_part_mesh("ear-brush", PartRole::HearingOrgan, &coat);
        assert!(ear.bounds_max[2] > 0.30, "ear-brush should extend along +Z, got {:?}", ear.bounds_max);
        let forelock = bake_procedural_part_mesh("tuft-forelock", PartRole::ArmorOrOrnament, &coat);
        for n in [[0.0, 1.0, 0.0], [0.0, 0.75, -0.66]] {
            let q = math::dorsal_frame_quat(math::normalize_or(n, [0.0, 1.0, 0.0]));
            let tip = forelock.positions.iter().copied().max_by(|a, b| a[2].total_cmp(&b[2])).unwrap();
            let w = math::quat_rotate(q, tip);
            assert!(w[1] > 0.08, "tuft-forelock should stand up on {n:?}, got {w:?}");
        }

        // 7. leg-insect solves cleanly without inward lateral S-curve kink and preserves bone lengths.
        let mut bug = CreatureBlueprint::preset_blank();
        let cat = PartCatalog::starter_library();
        let desc = cat.get("leg-insect").unwrap();
        let chain = desc.default_limb_chain.clone().unwrap();
        bug.attachments.push(ModularAttachment {
            design: Default::default(),
            id: 1,
            part_id: "leg-insect".into(),
            role: PartRole::LocomotionLimb,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 0,
                t: 0.4,
                radial_dir: [1.0, -0.3, 0.0],
                embed_depth: 0.04,
            },
            symmetry: SymmetryMode::BilateralX,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: Some(chain.clone()),
        });
        let pose = solve_creature_pose(&bug, AnimationActivity::Idle, 0.0, 0.0, 0.0);
        let right_leg = pose.limbs.iter().find(|l| !l.mirrored).unwrap();
        assert_eq!(right_leg.joints.len(), 4);
        assert!(right_leg.joints[1][0] > right_leg.joints[0][0] + 0.08, "insect knee should splay outward");
        assert!(right_leg.joints[2][0] > right_leg.joints[0][0] + 0.05, "insect ankle must not kink inward");
        for (i, seg) in chain.segments.iter().enumerate() {
            let d = len(sub(right_leg.joints[i + 1], right_leg.joints[i]));
            assert!((d - seg.length).abs() < 0.01, "leg-insect seg {i} length mismatch: {d} vs {}", seg.length);
        }

        // 8. SocketAlignment::RearTail centers off-center curved tail stem at x=0; TopCrown sets Dorsal frame.
        let tail_mesh = SourceMesh {
            vertices: vec![[0.40, 0.00, 0.50], [0.42, 0.02, 0.50], [0.38, -0.02, 0.48], [-0.20, 0.30, 0.00]],
            triangles: vec![[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 1]],
            colors: vec![[200, 120, 60]; 4],
            rest: Vec::new(),
            contacts: Vec::new(),
        };
        let mut tail_part = PartBlueprint::from_mesh("Tail", tail_mesh.clone()).unwrap();
        tail_part.align_from_front_mesh(SocketAlignment::RearTail, 0.40, 0.03).unwrap();
        let vs = &tail_part.part.design.source.as_ref().unwrap().vertices;
        let stem_avg_x: f32 = vs.iter().filter(|v| v[2] < 0.03).map(|v| v[0]).sum::<f32>()
            / vs.iter().filter(|v| v[2] < 0.03).count().max(1) as f32;
        assert!(stem_avg_x.abs() < 0.02, "RearTail stem should center at x=0, got {stem_avg_x}");

        let mut crown_part = PartBlueprint::from_mesh("Crown", tail_mesh).unwrap();
        crown_part.align_from_front_mesh(SocketAlignment::TopCrown, 0.25, 0.02).unwrap();
        assert_eq!(crown_part.part.design.frame, AttachmentFrame::Dorsal);
    }

    #[test]
    fn wave2_edit_genetics_head_variants_and_ground_solver_invariants() {
        // 1. Edit::Part preserves existing embed_depth when `at` omits `embed`, and supports `frame`.
        let kiln = CreatureBlueprint::preset_kilnivore();
        let ear_before = kiln.attachments.iter().find(|a| a.part_id == "ear-imp").unwrap().clone();
        let expected_embed = match ear_before.anchor {
            AttachmentAnchor::SdfSurface { embed_depth, .. } => embed_depth,
            _ => panic!("expected SdfSurface on kilnivore ear-imp"),
        };
        assert!((expected_embed - 0.099).abs() < 1e-4);
        let prog = serde_json::json!({
            "version": 1,
            "operations": [{
                "op": "part",
                "target": "ear-imp",
                "at": { "segment": 3, "t": 1.0, "direction": [0.95, 0.2, 0.0] },
                "frame": "dorsal"
            }]
        })
        .to_string();
        let edited = edit::apply(&kiln, prog.as_bytes(), |_| Err("unused".into())).unwrap();
        let ear_after = edited.blueprint.attachments.iter().find(|a| a.part_id == "ear-imp").unwrap();
        match ear_after.anchor {
            AttachmentAnchor::SdfSurface { embed_depth, .. } => {
                assert!((embed_depth - expected_embed).abs() < 1e-5, "embed reset to {embed_depth}");
            }
            _ => panic!("expected SdfSurface"),
        }
        assert_eq!(ear_after.design.frame, AttachmentFrame::Dorsal);

        // 2. Genetics does not lerp scale/rotation across unrelated parts or different frames,
        // and drops mismatched imported BodyDesign rest cages when spine length changes.
        let mut pa = CreatureBlueprint::preset_blank();
        pa.attachments.push(ModularAttachment {
            design: Default::default(),
            id: 1,
            part_id: "shell-kiln".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 1,
                t: 0.5,
                radial_dir: [0.0, 0.0, -1.0],
                embed_depth: 0.03,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [1.0, 1.0, 1.0],
            rotation_xyz: [0.0, 0.0, 0.0],
            limb_chain: None,
        });
        let mut pb = CreatureBlueprint::preset_blank();
        pb.attachments.push(ModularAttachment {
            design: PartDesign { frame: AttachmentFrame::Dorsal, ..Default::default() },
            id: 1,
            part_id: "tuft-forelock".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 2,
                t: 1.0,
                radial_dir: [0.0, 1.0, 0.0],
                embed_depth: 0.024,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [2.0, 2.0, 2.0],
            rotation_xyz: [1.0, 0.5, -0.5],
            limb_chain: None,
        });
        let child = crossover_and_mutate(
            &pa,
            &pb,
            42,
            BreedingConfig { mutation_rate: 0.0, max_mutation_delta: 0.0, ..Default::default() },
        );
        for att in &child.attachments {
            if att.part_id == "shell-kiln" {
                assert_eq!(att.scale, [1.0, 1.0, 1.0]);
                assert_eq!(att.rotation_xyz, [0.0, 0.0, 0.0]);
            } else if att.part_id == "tuft-forelock" {
                assert_eq!(att.scale, [2.0, 2.0, 2.0]);
                assert_eq!(att.rotation_xyz, [1.0, 0.5, -0.5]);
            }
        }

        // 3. Premade sculpted heads keep proportional scale in Baby (0.90), AdultMale (1.0), Elder (1.0),
        // and Pregnant belly leaves upper chest u >= 0.50 un-swollen.
        let mut headed = CreatureBlueprint::preset_biped();
        let head_id = headed.next_attachment_id();
        headed.attachments.push(ModularAttachment {
            design: Default::default(),
            id: head_id,
            part_id: "head-fox".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 3,
                t: 1.0,
                radial_dir: [0.0, 0.0, -1.0],
                embed_depth: 0.055,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        let baby = headed.generate_form(CreatureFormId::Baby);
        let male = headed.generate_form(CreatureFormId::AdultMale);
        let elder = headed.generate_form(CreatureFormId::Elder);
        let pregnant = headed.generate_form(CreatureFormId::Pregnant);
        let s_of = |bp: &CreatureBlueprint| bp.attachments.iter().find(|a| a.id == head_id).unwrap().scale[0];
        assert!((s_of(&baby) - 0.90).abs() < 1e-4, "Baby head-fox scale was {}", s_of(&baby));
        assert!((s_of(&male) - 1.00).abs() < 1e-4, "AdultMale head-fox scale was {}", s_of(&male));
        assert!((s_of(&elder) - 1.00).abs() < 1e-4, "Elder head-fox scale was {}", s_of(&elder));
        if let (BodyCore::SdfSpine { nodes: base_n, .. }, BodyCore::SdfSpine { nodes: preg_n, .. }) =
            (&headed.core, &pregnant.core)
        {
            assert!(
                (preg_n[2].radius - base_n[2].radius).abs() < 1e-5,
                "Pregnant chest node u=0.50 should stay clear, base={} preg={}",
                base_n[2].radius,
                preg_n[2].radius
            );
            assert!(preg_n[1].radius > base_n[1].radius * 1.15, "Pregnant lower belly u=0.25 should swell");
        }

        // 4. Shared solve_leg_chain keeps leg-insect arthropod arch for terrain probes too.
        let joints = solve_leg_chain(
            "leg-insect",
            [0.2, 0.4, 0.0],
            &[0.18, 0.22, 0.20],
            [0.42, 0.0, 0.0],
            [0.78, 0.58, -0.24],
            false,
            8,
        );
        assert_eq!(joints.len(), 4);
        assert!(joints[1][0] > joints[0][0] + 0.08, "arthropod knee should arch outward");
        assert!(joints[2][0] > joints[0][0] + 0.05, "arthropod ankle should not S-kink inward");
    }

    #[test]
    fn wave3_genetics_topology_edit_part_ik_and_sculpt_invariants() {
        // 1. Genetics crossover across unequal spine counts, blank × rigged, and SdfSpine × RiggedBase.
        let mut rigged = CreatureBlueprint::preset_biped();
        rigged.core = BodyCore::RiggedBase {
            base_id: "base-test".into(),
            slots: Default::default(),
            bone_scales: Default::default(),
        };
        rigged.attachments.clear();
        rigged.attachments.push(ModularAttachment {
            design: Default::default(),
            id: 1,
            part_id: "horn-straight".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::BoneSocket { socket: "head".into(), local_offset: [0.0, 0.1, 0.0] },
            symmetry: SymmetryMode::Centerline,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        let pairs = [
            (CreatureBlueprint::preset_serpent(), CreatureBlueprint::preset_biped()),
            (CreatureBlueprint::preset_blank(), CreatureBlueprint::preset_kilnivore()),
            (CreatureBlueprint::preset_biped(), rigged.clone()),
            (rigged, CreatureBlueprint::preset_quadruped()),
        ];
        for (idx, (a, b)) in pairs.iter().enumerate() {
            for seed in 0..8u64 {
                let child = crossover_and_mutate(a, b, seed + idx as u64 * 100, BreedingConfig::default());
                assert!(
                    child.validate().is_ok(),
                    "crossover pair {idx} seed {seed} failed validation: {:?}",
                    child.validate()
                );
            }
        }

        // 2. Genetics MAX_SOURCE_VERTICES pruning also drops orphaned LimbJoint children and clears mismatched tip_profile.
        let big_src = std::sync::Arc::new(SourceMesh {
            vertices: vec![[0.0, 0.0, 0.0]; 4200],
            triangles: vec![[0, 1, 2]],
            colors: Vec::new(),
            rest: Vec::new(),
            contacts: Vec::new(),
        });
        let mut p_heavy_a = CreatureBlueprint::preset_biped();
        let mut p_heavy_b = CreatureBlueprint::preset_quadruped();
        for att in &mut p_heavy_a.attachments {
            if att.limb_chain.is_some() {
                att.design.tip_profile = Some("foot-hoof".into());
            }
        }
        for bp in [&mut p_heavy_a, &mut p_heavy_b] {
            let limb_id = bp.next_attachment_id();
            let mut limb = ModularAttachment {
                design: PartDesign { source: Some(big_src.clone()), ..Default::default() },
                id: limb_id,
                part_id: "leg-stout".into(),
                role: PartRole::LocomotionLimb,
                anchor: AttachmentAnchor::SdfSurface {
                    spine_segment: 0,
                    t: 0.5,
                    radial_dir: [1.0, 0.0, 0.0],
                    embed_depth: 0.04,
                },
                symmetry: SymmetryMode::BilateralX,
                scale: [1.0; 3],
                rotation_xyz: [0.0; 3],
                limb_chain: Some(LimbChain {
                    segments: vec![LimbSegment { length: 0.25, start_radius: 0.06, end_radius: 0.04 }],
                    pole_dir: [0.0, 0.0, -1.0],
                    end_effector: EndEffectorKind::Paw,
                }),
            };
            limb.design.tip_profile = Some("foot-paw".into());
            bp.attachments.push(limb);
            let child_id = bp.next_attachment_id();
            bp.attachments.push(ModularAttachment {
                design: Default::default(),
                id: child_id,
                part_id: "armor-shoulder".into(),
                role: PartRole::ArmorOrOrnament,
                anchor: AttachmentAnchor::LimbJoint {
                    parent_attachment_id: limb_id,
                    segment_index: 0,
                    t: 0.8,
                    radial_dir: [0.0, 1.0, 0.0],
                    parent_mirrored: false,
                },
                symmetry: SymmetryMode::BilateralX,
                scale: [1.0; 3],
                rotation_xyz: [0.0; 3],
                limb_chain: None,
            });
        }
        let child = crossover_and_mutate(&p_heavy_a, &p_heavy_b, 77, BreedingConfig::default());
        assert!(child.validate().is_ok(), "heavy crossover failed validation: {:?}", child.validate());

        // 3. topology::unpair rejects atomically at MAX_ATTACHMENTS when paired children would overflow.
        let mut full = CreatureBlueprint::preset_blank();
        let limb_id = 1;
        full.attachments.push(ModularAttachment {
            design: Default::default(),
            id: limb_id,
            part_id: "arm-clawed".into(),
            role: PartRole::ManipulatorLimb,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 0,
                t: 0.5,
                radial_dir: [1.0, 0.0, 0.0],
                embed_depth: 0.03,
            },
            symmetry: SymmetryMode::BilateralX,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: Some(LimbChain {
                segments: vec![LimbSegment { length: 0.22, start_radius: 0.05, end_radius: 0.035 }],
                pole_dir: [0.0, 0.0, 1.0],
                end_effector: EndEffectorKind::Hand,
            }),
        });
        full.attachments.push(ModularAttachment {
            design: Default::default(),
            id: 2,
            part_id: "armor-shoulder".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::LimbJoint {
                parent_attachment_id: limb_id,
                segment_index: 0,
                t: 0.7,
                radial_dir: [0.0, 1.0, 0.0],
                parent_mirrored: false,
            },
            symmetry: SymmetryMode::BilateralX,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        while full.attachments.len() < crate::blueprint::MAX_ATTACHMENTS - 1 {
            let next = full.next_attachment_id();
            full.attachments.push(ModularAttachment {
                design: Default::default(),
                id: next,
                part_id: "horn-straight".into(),
                role: PartRole::ArmorOrOrnament,
                anchor: AttachmentAnchor::SdfSurface {
                    spine_segment: 0,
                    t: 0.5,
                    radial_dir: [0.0, 1.0, 0.0],
                    embed_depth: 0.02,
                },
                symmetry: SymmetryMode::Centerline,
                scale: [1.0; 3],
                rotation_xyz: [0.0; 3],
                limb_chain: None,
            });
        }
        let snapshot = full.clone();
        // Needs +2 slots (parent + paired child) but only 1 slot remains -> must error without mutating.
        assert!(topology::unpair(&mut full, limb_id, false).is_err());
        assert_eq!(full, snapshot);

        // 4. PartBlueprint::from_attachment preserves embed_depth & symmetry for sculpted non-"mesh" parts.
        let mut att = CreatureBlueprint::preset_biped().attachments[0].clone();
        att.part_id = "ear-pointed".into();
        att.symmetry = SymmetryMode::BilateralX;
        att.anchor =
            AttachmentAnchor::SdfSurface { spine_segment: 2, t: 0.6, radial_dir: [1.0, 0.0, 0.0], embed_depth: 0.077 };
        att.design.source = Some(std::sync::Arc::new(SourceMesh {
            vertices: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
            triangles: vec![[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]],
            colors: Vec::new(),
            rest: Vec::new(),
            contacts: Vec::new(),
        }));
        let saved = PartBlueprint::from_attachment("Custom Ear", &att).unwrap();
        let saved_embed = match saved.part.anchor {
            AttachmentAnchor::SdfSurface { embed_depth, .. } => embed_depth,
            _ => panic!("expected SdfSurface socket"),
        };
        assert!((saved_embed - 0.077).abs() < 1e-6);
        assert_eq!(saved.part.symmetry, SymmetryMode::BilateralX);

        // 5. edit::apply emits reusable PartBlueprint entries for clear_finish, symmetry, and rotation.
        let base_bp = CreatureBlueprint::preset_biped();
        let target_id = base_bp.attachments[0].id;
        for json in [
            format!(r#"{{"version":1,"operations":[{{"op":"part","target":{target_id},"clear_finish":true}}]}}"#),
            format!(r#"{{"version":1,"operations":[{{"op":"part","target":{target_id},"symmetry":"centerline"}}]}}"#),
            format!(r#"{{"version":1,"operations":[{{"op":"part","target":{target_id},"rotation":[0.1,0.2,0.3]}}]}}"#),
        ] {
            let edited = edit::apply(&base_bp, json.as_bytes(), |_| Err("unused".into())).unwrap();
            assert!(!edited.parts.is_empty(), "Edited.parts missed {target_id} for {json}");
        }

        // 6. Blueprint validation rejects out-of-range roll_rad on a SourceMesh rest spine.
        let mut bad_bp = CreatureBlueprint::preset_biped();
        let mut bad_node = SpineNode::new([0.0, 0.2, 0.0], 0.15);
        bad_node.roll_rad = 10.0;
        bad_bp.design.source = Some(std::sync::Arc::new(SourceMesh {
            vertices: vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
            triangles: vec![[0, 1, 2]],
            colors: Vec::new(),
            rest: vec![bad_node, SpineNode::new([0.0, 0.5, 0.0], 0.15)],
            contacts: Vec::new(),
        }));
        assert!(bad_bp.validate().is_err());

        // 7. FABRIK handles zero and NaN segment lengths safely without NaNs.
        for segs in [&[0.0f32, 0.0, 0.0][..], &[f32::NAN, 0.2, 0.2][..]] {
            let solved = solve_fabrik([0.0, 0.5, 0.0], segs, [0.3, 0.1, -0.2], [0.0, 0.0, -1.0], 8);
            assert_eq!(solved.len(), segs.len() + 1);
            for j in solved {
                assert!(j.iter().all(|v| v.is_finite()), "non-finite FABRIK joint {j:?}");
            }
        }

        // 8. All Wave 3 curved-tube / sculpted parts have outward-aligned normals and finite meshes.
        let coat = CoatAppearance::default();
        for (id, role) in [
            ("eye-compound", PartRole::VisionOrgan),
            ("ear-frill", PartRole::HearingOrgan),
            ("ear-floppy", PartRole::HearingOrgan),
            ("ear-round", PartRole::HearingOrgan),
            ("mouth-beak", PartRole::Mouth),
            ("mouth-fangs", PartRole::Mouth),
            ("mouth-grazer", PartRole::Mouth),
            ("mouth-mandibles", PartRole::Mouth),
            ("mouth-proboscis", PartRole::Mouth),
            ("nose-pig", PartRole::ChemicalSensor),
            ("nose-trunk", PartRole::ChemicalSensor),
            ("nose-ridge", PartRole::ChemicalSensor),
            ("antennae-feeler", PartRole::ChemicalSensor),
            ("horn-antler", PartRole::ArmorOrOrnament),
            ("horn-crown", PartRole::ArmorOrOrnament),
            ("shell-spiral", PartRole::ArmorOrOrnament),
            ("armor-scute", PartRole::ArmorOrOrnament),
            ("slime-drip", PartRole::ArmorOrOrnament),
            ("slime-mantle", PartRole::ArmorOrOrnament),
            ("glow-bulb", PartRole::ArmorOrOrnament),
        ] {
            let m = bake_procedural_part_mesh(id, role, &coat);
            assert!(!m.indices.is_empty(), "{id} baked empty mesh");
            assert!(m.positions.iter().all(|p| p.iter().all(|v| v.is_finite())), "{id} has non-finite pos");
            let mut aligned = 0usize;
            let mut total = 0usize;
            for tri in m.indices.as_chunks::<3>().0 {
                let (a, b, c) =
                    (m.positions[tri[0] as usize], m.positions[tri[1] as usize], m.positions[tri[2] as usize]);
                let fn_raw = math::cross(math::sub(b, a), math::sub(c, a));
                if math::len(fn_raw) < 1e-9 {
                    continue;
                }
                let avg_n = math::add(
                    math::add(m.normals[tri[0] as usize], m.normals[tri[1] as usize]),
                    m.normals[tri[2] as usize],
                );
                if math::dot(fn_raw, avg_n) > 0.0 {
                    aligned += 1;
                }
                total += 1;
            }
            assert!(
                total > 0 && (aligned as f32 / total as f32) >= 0.90,
                "{id} outward winding ratio too low: {aligned}/{total}"
            );
        }
    }

    #[test]
    fn wave4_metrics_validation_and_glow_emission_invariants() {
        let catalog = PartCatalog::starter_library();

        // 1. Starter/companion creatures have non-zero sensory scores, kilnivore has armor,
        // and aquatic ripple swims better than terrestrial biped.
        let kiln = analyze_morphology(&CreatureBlueprint::preset_kilnivore(), &catalog);
        let biped = analyze_morphology(&CreatureBlueprint::preset_biped(), &catalog);
        let ripple = analyze_morphology(&CreatureBlueprint::preset_ripple(), &catalog);
        for (name, m) in [("kilnivore", &kiln), ("biped", &biped), ("ripple", &ripple)] {
            assert!(m.vision_score > 0.1, "{name} vision_score was {}", m.vision_score);
            assert!(m.hearing_score > 0.1, "{name} hearing_score was {}", m.hearing_score);
            assert!(m.chemical_score > 0.1, "{name} chemical_score was {}", m.chemical_score);
        }
        assert!(kiln.armor_score > 0.2, "kilnivore armor_score was {}", kiln.armor_score);
        assert!(
            ripple.swim_score > biped.swim_score + 0.05,
            "ripple swim_score {} should exceed biped {}",
            ripple.swim_score,
            biped.swim_score
        );

        // 2. Uncataloged custom sensor mesh does not receive phantom armor weight.
        let mut custom = CreatureBlueprint::preset_blank();
        custom.attachments.push(ModularAttachment {
            design: Default::default(),
            id: 1,
            part_id: "mesh".into(),
            role: PartRole::ChemicalSensor,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 2,
                t: 0.9,
                radial_dir: [0.0, 0.0, -1.0],
                embed_depth: 0.02,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        let custom_m = analyze_morphology(&custom, &catalog);
        assert_eq!(custom_m.armor_score, 0.0);
        assert!(custom_m.chemical_score > 0.1);

        // 3. RiggedBase rejects out-of-range SdfSurface spine_segment (e.g. 255).
        let mut rigged = CreatureBlueprint::preset_blank();
        rigged.core = BodyCore::RiggedBase {
            base_id: "base-test".into(),
            slots: Default::default(),
            bone_scales: Default::default(),
        };
        rigged.attachments.push(ModularAttachment {
            design: Default::default(),
            id: 1,
            part_id: "horn-straight".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 255,
                t: 0.5,
                radial_dir: [0.0, 1.0, 0.0],
                embed_depth: 0.02,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        assert!(rigged.validate().is_err());

        // 4. glow-bulb sets per-vertex emission on the luminous orb/tip while keeping the stalk non-emissive.
        let glow = bake_procedural_part_mesh("glow-bulb", PartRole::ArmorOrOrnament, &CoatAppearance::default());
        assert_eq!(glow.emission.len(), glow.positions.len());
        let stalk_emissive =
            glow.positions.iter().zip(&glow.emission).filter(|(p, _)| p[2] < 0.10).any(|(_, &e)| e > 0.0);
        let bulb_emissive =
            glow.positions.iter().zip(&glow.emission).filter(|(p, _)| p[2] > 0.19).any(|(_, &e)| e > 1.5);
        assert!(!stalk_emissive, "glow-bulb stalk should not emit");
        assert!(bulb_emissive, "glow-bulb orb should emit");

        // 5. SDF raycast safely rejects NaN origins and non-finite max_dist.
        let sdf = SpineSdf::from_blueprint(&CreatureBlueprint::preset_biped());
        assert!(sdf.raycast([f32::NAN, 0.5, 0.0], [0.0, 0.0, -1.0], 5.0).is_none());
        assert!(sdf.raycast([0.0, 0.5, -2.0], [0.0, 0.0, 1.0], f32::NAN).is_none());
    }

    #[test]
    fn wave7_core_math_ik_sdf_blueprint_edit_invariants() {
        // 1. IK solvers remain finite and never panic on extreme / non-finite / empty inputs.
        for (l1, l2) in [(f32::INFINITY, f32::INFINITY), (32768.0, 1.0e-3), (1.0e20, 1.0e20), (f32::NAN, 0.2)] {
            let tri = solve_two_bone_ik([0.0, 0.5, 0.0], [0.4, 0.0, -0.2], l1, l2, [0.0, 0.0, -1.0]);
            assert!(tri.iter().all(|&p| math::all_finite(p)), "non-finite 2-bone IK for ({l1}, {l2}): {tri:?}");
        }
        let nan_tri = solve_two_bone_ik([f32::NAN, 0.0, 0.0], [0.0, f32::NAN, 0.0], 0.3, 0.3, [0.0, 0.0, -1.0]);
        assert!(nan_tri.iter().all(|&p| math::all_finite(p)));

        let fab2 = solve_fabrik([f32::NAN, 0.0, 0.0], &[f32::INFINITY, 0.2], [0.0, -0.3, 0.0], [0.0, 0.0, -1.0], 6);
        assert_eq!(fab2.len(), 3);
        assert!(fab2.iter().all(|&p| math::all_finite(p)));

        let leg = solve_leg_chain(
            "leg-insect",
            [0.0, 0.5, 0.0],
            &[f32::INFINITY, 0.2, 0.2],
            [0.3, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            false,
            6,
        );
        assert_eq!(leg.len(), 4);
        assert!(leg.iter().all(|&p| math::all_finite(p)));

        let pose_nan_ground =
            solve_creature_pose(&CreatureBlueprint::preset_biped(), AnimationActivity::Idle, 0.0, 0.0, f32::NAN);
        assert!(pose_nan_ground.root_y_offset.is_finite());

        let mut empty_chain_bp = CreatureBlueprint::preset_biped();
        if let Some(leg_att) = empty_chain_bp.attachments.iter_mut().find(|a| a.limb_chain.is_some()) {
            let parent_id = leg_att.id;
            leg_att.limb_chain.as_mut().unwrap().segments.clear();
            let pts = resolve_limb_joint_points(
                &empty_chain_bp,
                &pose_nan_ground,
                &AttachmentAnchor::LimbJoint {
                    parent_attachment_id: parent_id,
                    segment_index: 0,
                    t: f32::NAN,
                    radial_dir: [1.0, 0.0, 0.0],
                    parent_mirrored: false,
                },
                SymmetryMode::Single,
            );
            assert!(pts.is_empty());
        }
        // Collinear radial_dir and NaN t produce finite orthogonal normals on valid limbs.
        let biped = CreatureBlueprint::preset_biped();
        let biped_pose = solve_creature_pose(&biped, AnimationActivity::Idle, 0.0, 0.0, 0.0);
        let parent_id = biped.attachments.iter().find(|a| a.limb_chain.is_some()).unwrap().id;
        let pts = resolve_limb_joint_points(
            &biped,
            &biped_pose,
            &AttachmentAnchor::LimbJoint {
                parent_attachment_id: parent_id,
                segment_index: 0,
                t: f32::NAN,
                radial_dir: [0.0, -1.0, 0.0],
                parent_mirrored: false,
            },
            SymmetryMode::Single,
        );
        assert!(!pts.is_empty());
        assert!(pts.iter().all(|p| math::all_finite(p.position) && math::all_finite(p.normal)));

        // Zero-scale limb with_joint_offset returns Err instead of NaN.
        let mut zero_limb = biped.attachments.iter().find(|a| a.limb_chain.is_some()).unwrap().clone();
        zero_limb.scale = [0.0; 3];
        let solved_limb = biped_pose.limbs.iter().find(|l| l.attachment_id == zero_limb.id).unwrap();
        assert!(zero_limb.with_joint_offset(solved_limb, 1, [0.01, 0.0, 0.0]).is_err());

        // 2. Blueprint rejects LimbJoint with limb_chain (including mutual cycles), huge finite vectors,
        // RiggedBase spine_segment >= 3, and nested variants with dedicated error.
        let mut limb_on_limb = CreatureBlueprint::preset_biped();
        let p_id = limb_on_limb.attachments.iter().find(|a| a.limb_chain.is_some()).unwrap().id;
        let mut child_limb = limb_on_limb.attachments.iter().find(|a| a.limb_chain.is_some()).unwrap().clone();
        child_limb.id = limb_on_limb.next_attachment_id();
        child_limb.anchor = AttachmentAnchor::LimbJoint {
            parent_attachment_id: p_id,
            segment_index: 0,
            t: 0.5,
            radial_dir: [1.0, 0.0, 0.0],
            parent_mirrored: false,
        };
        limb_on_limb.attachments.push(child_limb);
        assert!(matches!(
            limb_on_limb.validate(),
            Err(BlueprintError::InvalidAttachment { field: "anchor.limb_on_limb", .. })
        ));

        let mut huge_dir = CreatureBlueprint::preset_biped();
        huge_dir
            .attachments
            .iter_mut()
            .find(|a| a.limb_chain.is_some())
            .unwrap()
            .limb_chain
            .as_mut()
            .unwrap()
            .pole_dir = [1.0e20, 0.0, 0.0];
        assert!(huge_dir.validate().is_err());

        let mut huge_radial = CreatureBlueprint::preset_biped();
        huge_radial.attachments[0].anchor = AttachmentAnchor::SdfSurface {
            spine_segment: 0,
            t: 0.5,
            radial_dir: [1.0e20, 0.0, 0.0],
            embed_depth: 0.01,
        };
        assert!(huge_radial.validate().is_err());

        let mut huge_cage = CreatureBlueprint::preset_biped();
        huge_cage.attachments[0].anchor =
            AttachmentAnchor::Cage { u: 0.5, offset: [0.0; 3], normal: [1.0e20, 0.0, 0.0] };
        assert!(huge_cage.validate().is_err());

        let mut rigged = CreatureBlueprint::preset_blank();
        rigged.core = BodyCore::RiggedBase {
            base_id: "base-test".into(),
            slots: Default::default(),
            bone_scales: [("Spine".into(), [2.5, 0.35, 1.0]), ("Head".into(), [2.5, 1.0, 1.0])].into_iter().collect(),
        };
        rigged.attachments.push(ModularAttachment {
            design: Default::default(),
            id: 1,
            part_id: "horn-straight".into(),
            role: PartRole::ArmorOrOrnament,
            anchor: AttachmentAnchor::SdfSurface {
                spine_segment: 3,
                t: 0.5,
                radial_dir: [0.0, 1.0, 0.0],
                embed_depth: 0.02,
            },
            symmetry: SymmetryMode::Centerline,
            scale: [1.0; 3],
            rotation_xyz: [0.0; 3],
            limb_chain: None,
        });
        assert!(rigged.validate().is_err());
        rigged.attachments[0].anchor =
            AttachmentAnchor::SdfSurface { spine_segment: 2, t: 0.5, radial_dir: [0.0, 1.0, 0.0], embed_depth: 0.02 };
        assert!(rigged.validate().is_ok());
        // RiggedBase fallback SDF stays monotonic in Y and does not double-scale head radius.
        let rigged_sdf = SpineSdf::from_blueprint_spine_only(&rigged);
        for w in rigged_sdf.nodes().windows(2) {
            assert!(w[1].position[1] > w[0].position[1], "RiggedBase spine inverted: {:?}", rigged_sdf.nodes());
        }
        assert!((rigged_sdf.nodes()[3].radius - 0.19).abs() < 1e-5);

        let mut nested = CreatureBlueprint::preset_blank();
        nested.auto_generate_variants();
        nested.variants.as_mut().unwrap().baby.auto_generate_variants();
        assert_eq!(nested.validate(), Err(BlueprintError::NestedVariants));

        // 3. SDF bounds cover 12 clustered nodes at smooth_k=0.65, stretched SdfSurface escapes cleanly,
        // raycast rejects zero/NaN dir, Cage+Centerline zeros normal.x, and smin_poly handles NaN/inf k.
        let clustered: Vec<SpineNode> =
            (0..12).map(|i| SpineNode::new([0.0, 0.5 + i as f32 * 0.01, 0.0], 0.25)).collect();
        let clustered_sdf = SpineSdf::new(clustered, 0.65);
        let (vol, _) = clustered_sdf.estimate_volume_and_centroid(16);
        assert!(vol > 0.0);
        assert!(clustered_sdf.raycast([0.0, 0.55, -4.0], [0.0, 0.0, 1.0], 10.0).is_some());
        assert!(clustered_sdf.raycast([0.0, 0.55, -4.0], [0.0, 0.0, 0.0], 10.0).is_none());
        assert!(clustered_sdf.raycast([0.0, 0.55, -4.0], [f32::NAN, 0.0, 1.0], 10.0).is_none());

        let stretched = SpineSdf::new(
            vec![
                SpineNode::new([0.0, 0.5, 0.0], 0.85).with_stretch([2.75, 0.35, 0.35]),
                SpineNode::new([0.0, 0.6, 0.0], 0.85).with_stretch([2.75, 0.35, 0.35]),
            ],
            0.65,
        );
        let resolved = stretched.resolve_anchor_scaled(
            &AttachmentAnchor::SdfSurface { spine_segment: 0, t: 0.5, radial_dir: [1.0, 0.0, 0.0], embed_depth: 0.0 },
            SymmetryMode::Single,
            [1.0; 3],
        );
        assert!(stretched.eval(resolved[0].position).abs() < 0.02, "stretched march stalled inside SDF");

        let cage_center = stretched.resolve_anchor(
            &AttachmentAnchor::Cage { u: 0.5, offset: [0.3, 0.0, 0.0], normal: [0.6, 0.0, 0.8] },
            SymmetryMode::Centerline,
        );
        assert_eq!(cage_center[0].position[0], 0.0);
        assert_eq!(cage_center[0].normal[0], 0.0);

        let (sm_nan, _) = math::smin_poly(1.0, 2.0, f32::NAN);
        let (sm_inf, _) = math::smin_poly(1.0, 2.0, f32::INFINITY);
        assert_eq!(sm_nan, 1.0);
        assert_eq!(sm_inf, 1.0);

        // 4. Edit::Part with only `at` emits in Edited.parts; no-op Joint/Segment do not.
        let base = CreatureBlueprint::preset_kilnivore();
        let part_at = edit::apply(
            &base,
            br#"{"version":1,"operations":[{"op":"part","target":1,"at":{"segment":3,"t":1.0,"direction":[0.5,0.3,-0.9],"embed":0.03}}]}"#,
            |_| Err("unused".into()),
        )
        .unwrap();
        assert_eq!(part_at.parts.len(), 1);
        let noop_joint = edit::apply(
            &base,
            br#"{"version":1,"operations":[{"op":"joint","target":"arm-stubclaw","index":1,"delta":[0,0,0]}]}"#,
            |_| Err("unused".into()),
        )
        .unwrap();
        assert!(noop_joint.parts.is_empty());
        let noop_seg = edit::apply(
            &base,
            br#"{"version":1,"operations":[{"op":"segment","target":"arm-stubclaw","index":0}]}"#,
            |_| Err("unused".into()),
        )
        .unwrap();
        assert!(noop_seg.parts.is_empty());
        assert!(edit::apply(
            &base,
            br#"{"version":1,"operations":[{"op":"part","target":1,"at":{"segment":3,"t":1.0,"direction":[1e20,0,0]}}]}"#,
            |_| Err("unused".into()),
        )
        .is_err());
    }

    #[test]
    fn base_adult_from_form_roundtrips_all_forms_and_core_types() {
        use crate::blueprint::{
            MAX_COORD_EXTENT, MAX_NODE_RADIUS, MAX_SCALE, MAX_SMOOTH_K, MIN_NODE_RADIUS, MIN_SCALE, MIN_SMOOTH_K,
        };
        let hit_clamp = |v: f32, lo: f32, hi: f32| (v - lo).abs() < 1e-5 || (v - hi).abs() < 1e-5;
        let close_rgb = |a: [u8; 3], b: [u8; 3], d: [u8; 3], tol: i32| {
            a.into_iter()
                .zip(b)
                .zip(d)
                .all(|((x, y), dv)| (i32::from(x) - i32::from(y)).abs() <= tol || dv == 0 || dv == 255)
        };
        let close_f3 = |a: [f32; 3], b: [f32; 3], d: [f32; 3], lo: f32, hi: f32, tol: f32| {
            a.into_iter().zip(b).zip(d).all(|((x, y), dv)| (x - y).abs() <= tol || hit_clamp(dv, lo, hi))
        };

        let mut rigged = CreatureBlueprint::preset_biped();
        rigged.core =
            BodyCore::RiggedBase { base_id: "hero".into(), slots: Default::default(), bone_scales: Default::default() };
        rigged
            .attachments
            .retain(|a| !matches!(a.anchor, AttachmentAnchor::SdfSurface { spine_segment, .. } if spine_segment > 2));
        rigged.validate().unwrap();

        let mut imported = CreatureBlueprint::preset_biped();
        imported.design.source = Some(std::sync::Arc::new(design::SourceMesh {
            vertices: vec![[-0.2, 0.2, -0.2], [0.2, 0.2, -0.2], [0.0, 0.6, 0.2]],
            triangles: vec![[0, 1, 2]],
            colors: vec![[200, 120, 80]; 3],
            rest: match &imported.core {
                BodyCore::SdfSpine { nodes, .. } => nodes.clone(),
                _ => unreachable!(),
            },
            contacts: Vec::new(),
        }));
        imported.validate().unwrap();

        for base in [
            CreatureBlueprint::preset_biped(),
            CreatureBlueprint::preset_kilnivore(),
            CreatureBlueprint::preset_quadruped(),
            CreatureBlueprint::preset_ripple(),
            rigged,
            imported,
        ] {
            for form in CreatureFormId::ALL {
                let derived = base.generate_form(form);
                derived.validate().unwrap();
                let recovered = derived.base_adult_from_form(form);
                recovered.validate().unwrap();

                assert!(
                    close_rgb(recovered.coat.primary_rgb, base.coat.primary_rgb, derived.coat.primary_rgb, 2),
                    "{} {form:?} primary {:?} vs {:?}",
                    base.name,
                    recovered.coat.primary_rgb,
                    base.coat.primary_rgb
                );
                assert!(
                    close_rgb(recovered.coat.secondary_rgb, base.coat.secondary_rgb, derived.coat.secondary_rgb, 2),
                    "{} {form:?} secondary {:?} vs {:?}",
                    base.name,
                    recovered.coat.secondary_rgb,
                    base.coat.secondary_rgb
                );
                assert!(
                    close_rgb(recovered.coat.accent_rgb, base.coat.accent_rgb, derived.coat.accent_rgb, 2),
                    "{} {form:?} accent {:?} vs {:?}",
                    base.name,
                    recovered.coat.accent_rgb,
                    base.coat.accent_rgb
                );
                assert!(
                    (recovered.coat.fur_fluff - base.coat.fur_fluff).abs() < 1e-4
                        || hit_clamp(derived.coat.fur_fluff, 0.0, 1.0),
                    "{} {form:?} fur_fluff {} vs {} (derived {})",
                    base.name,
                    recovered.coat.fur_fluff,
                    base.coat.fur_fluff,
                    derived.coat.fur_fluff
                );
                assert!(
                    (recovered.coat.marking_density - base.coat.marking_density).abs() < 1e-4
                        || hit_clamp(derived.coat.marking_density, 0.0, 1.0),
                    "{} {form:?} marking_density {} vs {} (derived {})",
                    base.name,
                    recovered.coat.marking_density,
                    base.coat.marking_density,
                    derived.coat.marking_density
                );

                match (&base.core, &derived.core, &recovered.core) {
                    (
                        BodyCore::SdfSpine { nodes: a, smooth_k: ka },
                        BodyCore::SdfSpine { nodes: d, smooth_k: kd },
                        BodyCore::SdfSpine { nodes: b, smooth_k: kb },
                    ) => {
                        assert!(
                            (ka - kb).abs() < 1e-3 || hit_clamp(*kd, MIN_SMOOTH_K, MAX_SMOOTH_K),
                            "{} {form:?} smooth_k {ka} vs {kb} (derived {kd})",
                            base.name
                        );
                        for ((na, nd), nb) in a.iter().zip(d).zip(b) {
                            let pos_ok = na.position.into_iter().zip(nb.position).zip(nd.position).enumerate().all(
                                |(axis, ((pa, pb), pd))| {
                                    let lo = if axis == 1 {
                                        match form {
                                            CreatureFormId::Baby => 0.08,
                                            CreatureFormId::Pregnant | CreatureFormId::Elder => 0.06,
                                            _ => -MAX_COORD_EXTENT,
                                        }
                                    } else {
                                        -MAX_COORD_EXTENT
                                    };
                                    (pa - pb).abs() <= 1e-3 || hit_clamp(pd, lo, MAX_COORD_EXTENT)
                                },
                            );
                            assert!(
                                pos_ok,
                                "{} {form:?} pos {:?} vs {:?} (derived {:?})",
                                base.name, na.position, nb.position, nd.position
                            );
                            assert!(
                                (na.radius - nb.radius).abs() < 1e-3
                                    || hit_clamp(nd.radius, MIN_NODE_RADIUS, MAX_NODE_RADIUS),
                                "{} {form:?} radius {} vs {} (derived {})",
                                base.name,
                                na.radius,
                                nb.radius,
                                nd.radius
                            );
                            assert!(
                                close_f3(na.stretch, nb.stretch, nd.stretch, 0.35, 2.75, 1e-3),
                                "{} {form:?} stretch {:?} vs {:?} (derived {:?})",
                                base.name,
                                na.stretch,
                                nb.stretch,
                                nd.stretch
                            );
                        }
                    }
                    (BodyCore::RiggedBase { bone_scales: a, .. }, _, BodyCore::RiggedBase { bone_scales: b, .. }) => {
                        assert_eq!(a, b, "{} {form:?} bone_scales", base.name);
                    }
                    _ => panic!("core variant changed"),
                }

                for ((att_a, att_d), att_b) in
                    base.attachments.iter().zip(&derived.attachments).zip(&recovered.attachments)
                {
                    assert!(
                        close_f3(att_a.scale, att_b.scale, att_d.scale, MIN_SCALE, MAX_SCALE, 1e-3),
                        "{} {form:?} scale {}",
                        base.name,
                        att_a.part_id
                    );
                    if let (Some(ca), Some(cd), Some(cb)) = (&att_a.limb_chain, &att_d.limb_chain, &att_b.limb_chain) {
                        for ((sa, sd), sb) in ca.segments.iter().zip(&cd.segments).zip(&cb.segments) {
                            let hit_clamp = |v: f32, lo: f32, hi: f32| (v - lo).abs() < 1e-5 || (v - hi).abs() < 1e-5;
                            assert!(
                                (sa.length - sb.length).abs() < 1e-3 || hit_clamp(sd.length, 0.06, 1.45),
                                "{} {form:?} {} len {} vs {} (derived {})",
                                base.name,
                                att_a.part_id,
                                sa.length,
                                sb.length,
                                sd.length
                            );
                            assert!(
                                (sa.start_radius - sb.start_radius).abs() < 1e-3
                                    || hit_clamp(sd.start_radius, 0.018, 0.38),
                                "{} {form:?} {} start_r {} vs {} (derived {})",
                                base.name,
                                att_a.part_id,
                                sa.start_radius,
                                sb.start_radius,
                                sd.start_radius
                            );
                            assert!(
                                (sa.end_radius - sb.end_radius).abs() < 1e-3 || hit_clamp(sd.end_radius, 0.014, 0.38),
                                "{} {form:?} {} end_r {} vs {} (derived {})",
                                base.name,
                                att_a.part_id,
                                sa.end_radius,
                                sb.end_radius,
                                sd.end_radius
                            );
                        }
                    }
                }

                // Every form derived from the recovered base also validates cleanly.
                for target in CreatureFormId::ALL {
                    recovered.generate_form(target).validate().unwrap();
                }
            }
        }
    }

    #[test]
    fn part_surface_validation_resolution_topology_genetics_and_glb() {
        let mut bp = CreatureBlueprint::preset_blank();
        let catalog = PartCatalog::starter_library();
        let head_desc = catalog.get("head-fox").unwrap();
        let eye_desc = catalog.get("eye-dewdrop").unwrap();
        let leg_desc = catalog.get("leg-plantigrade").unwrap();
        let head_id = topology::place(
            &mut bp,
            head_desc,
            None,
            AttachmentAnchor::SdfSurface {
                spine_segment: 0,
                t: 1.0,
                radial_dir: [0., 0., 1.],
                embed_depth: head_desc.default_embed_depth,
            },
            SymmetryMode::Centerline,
        )
        .unwrap();
        let eye_id = topology::place(
            &mut bp,
            eye_desc,
            None,
            AttachmentAnchor::PartSurface {
                parent_attachment_id: head_id,
                local_offset: [0.09, 0.06, 0.28],
                local_normal: [0.25, 0.1, 0.96],
                embed_depth: 0.015,
                parent_mirrored: false,
            },
            SymmetryMode::BilateralX,
        )
        .unwrap();
        bp.validate().unwrap();
        let json = bp.to_json_pretty().unwrap();
        assert_eq!(CreatureBlueprint::from_json(&json).unwrap(), bp);
        assert_eq!(bp.resolved_instance_count(bp.attachments.iter().find(|a| a.id == eye_id).unwrap()), 2);

        // Reject self-parent, cycle, limb parent, limb-on-part, non-finite and oversized offsets.
        let mut bad = bp.clone();
        bad.attachments[1].anchor = AttachmentAnchor::PartSurface {
            parent_attachment_id: eye_id,
            local_offset: [0.; 3],
            local_normal: [0., 0., 1.],
            embed_depth: 0.01,
            parent_mirrored: false,
        };
        assert!(bad.validate().is_err());

        let mut cycle = bp.clone();
        cycle.attachments[0].anchor = AttachmentAnchor::PartSurface {
            parent_attachment_id: eye_id,
            local_offset: [0.; 3],
            local_normal: [0., 0., 1.],
            embed_depth: 0.01,
            parent_mirrored: false,
        };
        assert!(cycle.validate().is_err());

        let mut bad_off = bp.clone();
        if let AttachmentAnchor::PartSurface { local_offset, .. } = &mut bad_off.attachments[1].anchor {
            *local_offset = [f32::NAN, 0., 0.];
        }
        assert!(bad_off.validate().is_err());

        let mut bad_limb = bp.clone();
        let leg_id = topology::place(
            &mut bad_limb,
            leg_desc,
            None,
            AttachmentAnchor::SdfSurface { spine_segment: 0, t: 0.2, radial_dir: [1., 0., 0.], embed_depth: 0.03 },
            SymmetryMode::BilateralX,
        )
        .unwrap();
        bad_limb.attachments[1].anchor = AttachmentAnchor::PartSurface {
            parent_attachment_id: leg_id,
            local_offset: [0.; 3],
            local_normal: [0., 0., 1.],
            embed_depth: 0.01,
            parent_mirrored: false,
        };
        assert!(bad_limb.validate().is_err());

        // Moving, rotating, and scaling the head moves, rotates, and scales its eyes.
        let sample = |doc: &CreatureBlueprint| {
            let sdf = SpineSdf::from_blueprint(doc);
            let pose = solve_creature_pose(doc, AnimationActivity::Idle, 0., 0., 0.);
            let eye = doc.attachments.iter().find(|a| a.id == eye_id).unwrap();
            let head = doc.attachments.iter().find(|a| a.id == head_id).unwrap();
            (
                resolve_attachment_points(doc, &sdf, &pose, head)[0].position,
                resolve_attachment_points(doc, &sdf, &pose, eye),
            )
        };
        let (h0, e0) = sample(&bp);
        assert_eq!(e0.len(), 2);
        let mut moved = bp.clone();
        moved.attachments[0].anchor = AttachmentAnchor::SdfSurface {
            spine_segment: 0,
            t: 0.1,
            radial_dir: [0., 0., -1.],
            embed_depth: head_desc.default_embed_depth,
        };
        let (h1, e1) = sample(&moved);
        let delta_h = math::sub(h1, h0);
        let delta_e = math::sub(e1[0].position, e0[0].position);
        assert!(math::len(delta_h) > 0.15);
        assert!(
            math::distance(e1[0].position, h1) - math::distance(e0[0].position, h0) < 0.05 && math::len(delta_e) > 0.15,
            "eye must move with head: dh={delta_h:?} de={delta_e:?}"
        );
        let mut rotated = bp.clone();
        rotated.attachments[0].rotation_xyz = [0., 1.2, 0.];
        let (hr, er) = sample(&rotated);
        assert!(math::distance(er[0].position, e0[0].position) > 0.05, "eye must rotate with head");
        assert!((math::distance(er[0].position, hr) - math::distance(e0[0].position, h0)).abs() < 0.01);

        let mut scaled = bp.clone();
        scaled.attachments[0].scale = [1.5; 3];
        let (hs, es) = sample(&scaled);
        assert!(
            math::distance(es[0].position, hs) > math::distance(e0[0].position, h0) * 1.35,
            "eye offset must scale with head"
        );

        // GLB exports the eye pivot parented under the head pivot (not spine).
        let bytes = export_glb(&bp).expect("export glb with PartSurface");
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
        let nodes = gltf["nodes"].as_array().unwrap();
        let head_node =
            nodes.iter().position(|n| n["name"].as_str() == Some(&format!("head-fox-{head_id}.R"))).unwrap();
        let eye_node =
            nodes.iter().position(|n| n["name"].as_str() == Some(&format!("eye-dewdrop-{eye_id}.R"))).unwrap();
        let head_children = nodes[head_node]["children"].as_array().unwrap();
        assert!(head_children.iter().any(|c| c.as_u64() == Some(eye_node as u64)), "eye pivot must be child of head");

        // Duplicate clones children and remaps parent_attachment_id; delete cascades.
        let mut topo = bp.clone();
        let dup_head = topology::duplicate(&mut topo, head_id, true).unwrap();
        topo.validate().unwrap();
        assert_eq!(topo.attachments.len(), 4);
        assert!(topo.attachments.iter().any(|a| matches!(
            a.anchor,
            AttachmentAnchor::PartSurface { parent_attachment_id, .. } if parent_attachment_id == dup_head
        )));
        topology::delete(&mut topo, head_id);
        topo.validate().unwrap();
        assert_eq!(topo.attachments.len(), 2);

        // Unpairing a bilateral parent splits PartSurface children onto both halves.
        let mut paired = CreatureBlueprint::preset_blank();
        let wing_desc = catalog.get("wing-bat").unwrap();
        let wings_id = topology::place(
            &mut paired,
            wing_desc,
            None,
            AttachmentAnchor::SdfSurface {
                spine_segment: 0,
                t: 0.6,
                radial_dir: [1., 0.2, 0.],
                embed_depth: wing_desc.default_embed_depth,
            },
            SymmetryMode::BilateralX,
        )
        .unwrap();
        let gem_id = topology::place(
            &mut paired,
            eye_desc,
            None,
            AttachmentAnchor::PartSurface {
                parent_attachment_id: wings_id,
                local_offset: [0.1, 0.05, 0.04],
                local_normal: [0., 0., 1.],
                embed_depth: 0.01,
                parent_mirrored: false,
            },
            SymmetryMode::BilateralX,
        )
        .unwrap();
        paired.validate().unwrap();
        let right_wing = topology::unpair(&mut paired, wings_id, true).unwrap();
        paired.validate().unwrap();
        assert_eq!(paired.attachments.len(), 4);
        assert!(paired.attachments.iter().any(|a| a.id == gem_id));
        assert!(paired.attachments.iter().any(|a| matches!(
            a.anchor,
            AttachmentAnchor::PartSurface { parent_attachment_id, .. } if parent_attachment_id == right_wing
        )));

        // Genetics crossover keeps every bred offspring valid.
        for seed in 0..20 {
            let child = crossover_and_mutate(&bp, &bp, seed, BreedingConfig::default());
            child.validate().unwrap();
        }
    }
}
