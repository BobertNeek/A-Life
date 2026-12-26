use ferracotta_core::{
    edit,
    rig::{self, Change, Primitive},
    *,
};
use serde_json::{json, Value};

fn apply(bp: &mut CreatureBlueprint, program: Value) {
    let operations = program.as_array().unwrap().iter().map(|edit| json!({"op":"rig","edit":edit})).collect::<Vec<_>>();
    let program = json!({"version":1,"operations":operations});
    *bp = edit::apply(bp, program.to_string().as_bytes(), |_| Err("unexpected external part".to_string()))
        .unwrap()
        .blueprint;
}
fn hand() -> CreatureBlueprint {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([
            {"op":"new","shape":"box"},
            {"op":"add","name":"Wrist","parent":"Root","position":[0,0.9,0],"radius":0},
            {"op":"add","name":"Thumb","parent":"Wrist","position":[0.7,1.1,0],"radius":0.12,"grow":true},
            {"op":"add","name":"Index","parent":"Wrist","position":[0.2,1.4,0],"radius":0.1,"grow":true},
            {"op":"weight","bone":"Thumb","vertex":7,"value":0.75},
            {"op":"flex","bone":"Thumb","degrees":[0,0,90]}
        ]),
    );
    bp
}

fn header(bp: &CreatureBlueprint) -> Value {
    let bytes = export_glb(bp).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + len]).unwrap()
}

#[test]
fn rest_axes_keep_the_bind_and_turn_a_local_bend_in_studio_keys_and_gltf() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([
            {"op":"new","shape":"ball"},
            {"op":"add","name":"Knuckle","parent":"Root","position":[0,0.5,0],"radius":0},
            {"op":"add","name":"Tip","parent":"Knuckle","position":[0.6,0.5,0],"radius":0.1,"grow":true}
        ]),
    );
    let initial = bp.clone();
    apply(
        &mut bp,
        json!([
            {"op":"orient","bone":"Knuckle","degrees":[0,0,-90]},
            {"op":"orient","bone":"Tip","degrees":[0,0,-90]},
            {"op":"flex","bone":"Knuckle","degrees":[90,0,0]},
            {"op":"key","name":"Point","time":0}
        ]),
    );
    assert_eq!(initial.design.source, bp.design.source);
    let rig = bp.design.rig.as_ref().unwrap();
    let src = bp.design.source.as_ref().unwrap();
    let rest = rig.rest(src, SpineSdf::from_blueprint(&bp).nodes());
    let idle = rig.palette(&rest, AnimationActivity::Idle, 0., 0.);
    let flex = rig.palette(&rest, AnimationActivity::Idle, 0., 1.);
    let key = rig.clip_palette(&rest, "Point", 0.).unwrap();
    let near = |a: [f32; 3], b: [f32; 3]| assert!(math::distance(a, b) < 1e-5, "{a:?} != {b:?}");
    near(idle[2].point(rest[2]), rest[2]);
    near(flex[2].point(rest[2]), [0., 0.5, 0.6]);
    near(key[2].point(rest[2]), flex[2].point(rest[2]));
    let glb = export_glb(&bp).unwrap();
    let doc = header(&bp);
    let nodes = doc["nodes"].as_array().unwrap();
    let joint = nodes.iter().position(|n| n["name"] == "Knuckle").unwrap();
    let tip = nodes.iter().position(|n| n["name"] == "Tip").unwrap();
    let offset: [f32; 3] = serde_json::from_value(nodes[tip]["translation"].clone()).unwrap();
    near(offset, [0., 0.6, 0.]);
    let read = |n: &Value, index: usize| {
        let a = &doc["accessors"][n.as_u64().unwrap() as usize];
        let v = &doc["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
        let start = 28
            + u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize
            + v["byteOffset"].as_u64().unwrap_or(0) as usize
            + a["byteOffset"].as_u64().unwrap_or(0) as usize
            + index * 4;
        f32::from_le_bytes(glb[start..start + 4].try_into().unwrap())
    };
    let clip = doc["animations"].as_array().unwrap().iter().find(|c| c["name"] == "Point").unwrap();
    let channel = clip["channels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["target"]["node"] == joint && c["target"]["path"] == "rotation")
        .unwrap();
    let output = &clip["samplers"][channel["sampler"].as_u64().unwrap() as usize]["output"];
    let rotation = std::array::from_fn(|i| read(output, i));
    near(math::add(rest[1], math::quat_rotate(rotation, offset)), key[2].point(rest[2]));
    let ibm = &doc["skins"][0]["inverseBindMatrices"];
    // Map the absolute pivot back to the origin and its parent's pivot
    // to the expected negative distance along the joint's local Y.
    let unbind = |p: [f32; 3]| {
        std::array::from_fn(|i| {
            (0..3).map(|j| p[j] * read(ibm, 16 * tip + 4 * j + i)).sum::<f32>() + read(ibm, 16 * tip + 12 + i)
        })
    };
    near(unbind(rest[2]), [0.; 3]);
    near(unbind(rest[1]), [0., -0.6, 0.]);
    assert!(rig::apply(&mut bp, &Change::Orient { bone: "Tip".into(), degrees: [181., 0., 0.] }).is_err());
}

#[test]
fn replacing_the_clay_keeps_the_skeleton_motion_and_keyed_poses() {
    let mut bp = hand();
    apply(
        &mut bp,
        json!([
            {"op":"key","name":"Grasp","time":0},
            {"op":"finish","mask":"all","surface":"metal"}
        ]),
    );
    let before = bp.clone();
    apply(
        &mut bp,
        json!([{"op":"shape","shape":"ball","bone":"Thumb","center":[0.7,1.1,0],"size":0.2,"replace":true}]),
    );
    let rig = bp.design.rig.as_ref().unwrap();
    let old = before.design.rig.as_ref().unwrap();
    assert_eq!(rig.bones, old.bones);
    assert_eq!(rig.animations, old.animations);
    assert!(rig.skin.iter().all(|s| s.influence(2) == 1.));
    assert!(rig.surfaces.iter().all(Option::is_none));
    assert_eq!(rig.skin.len(), bp.design.source.as_ref().unwrap().vertices.len());
    bp.validate().unwrap();
}

#[test]
fn branch_weights_bend_and_round_trip_through_all_forms() {
    let mut bp = hand();
    let s = bp.design.source.as_ref().unwrap();
    let r = bp.design.rig.as_ref().unwrap();
    assert_eq!(r.bones[2].parent, Some(1));
    assert_eq!(r.bones[3].parent, Some(1));
    assert!((r.skin[7].influence(2) - 0.75).abs() < 1e-5);
    let rest = r.rest(s, &s.rest);
    let palette = r.palette(&rest, AnimationActivity::Idle, 0., 1.);
    assert!(math::distance(palette[2].point([0.7, 1.2, 0.]), [0.6, 1.1, 0.]) < 1e-5);
    assert_eq!(palette[3].point([0.3, 1.4, 0.]), [0.3, 1.4, 0.]);
    let doc = header(&bp);
    assert_eq!(doc["animations"][0]["name"], "Flex");
    assert_eq!(doc["nodes"][1]["children"], json!([2, 3]));
    bp.auto_generate_variants();
    let baby = &bp.variants.as_ref().unwrap().baby;
    let r = baby.design.rig.as_ref().unwrap();
    let baby_rest = r.rest(baby.design.source.as_ref().unwrap(), SpineSdf::from_blueprint(baby).nodes());
    assert!((math::distance(baby_rest[1], baby_rest[2]) / math::distance(rest[1], rest[2]) - 0.68).abs() < 0.001);
    let reopened = CreatureBlueprint::from_json(&bp.to_json_pretty().unwrap()).unwrap();
    assert_eq!(reopened.digest(), bp.digest());
    assert_eq!(reopened, bp);
}

#[test]
fn pose_and_weight_edits_change_digests_and_are_transactional() {
    let mut bp = hand();
    let digest = bp.digest();
    let visual = bp.visual_digest();
    for bad in [
        json!({"op":"parent","bone":"Wrist","parent":"Index"}),
        json!({"op":"parent","bone":"Root","parent":"Wrist"}),
        json!({"op":"weight","vertex":0,"bone":"Thumb","value":1.5}),
        json!({"op":"remove","bone":"Root"}),
        json!({"op":"rename","bone":"Thumb","name":"Index"}),
        json!({"op":"sculpt","vertex":999999,"delta":[0,0,0]}),
        json!({"op":"split","face":999999}),
        json!({"op":"move","bone":"Thumb","position":[9,0,0]}),
        json!({"op":"flex","bone":"Thumb","degrees":[0,0,181]}),
    ] {
        let change = serde_json::from_value(bad).unwrap();
        assert!(rig::apply(&mut bp, &change).is_err());
        assert_eq!(bp.digest(), digest);
    }
    apply(&mut bp, json!([{"op":"flex","bone":"Thumb","degrees":[5,18,6]}]));
    assert_ne!(bp.visual_digest(), visual);
    let before = bp.digest();
    apply(&mut bp, json!([{"op":"weight","vertex":0,"bone":"Index","value":0.6}]));
    assert_ne!(before, bp.digest());
    apply(&mut bp, json!([{"op":"parent","bone":"Thumb","parent":"Index"},{"op":"remove","bone":"Wrist"}]));
    let r = bp.design.rig.as_ref().unwrap();
    assert_eq!(r.bones[1].parent, Some(2));
    assert_eq!(r.bones[2].parent, Some(0));
    assert_eq!(header(&bp)["nodes"][1]["name"], "Index");
    assert!((r.skin[7].influence(1) - 0.75).abs() < 1e-5);
}

#[test]
fn mesh_tools_do_not_bleed_across_disconnected_surfaces() {
    let mut bp = hand();
    let first = bp.design.source.as_ref().unwrap().vertices.clone();
    apply(
        &mut bp,
        json!([
            {"op":"shape","bone":"Root","shape":"ball","size":0.2,"center":first[7]},
            {"op":"sculpt","vertex":7,"delta":[0.1,0,0],"radius":0.5},
            {"op":"weight","vertex":7,"bone":"Index","value":1,"radius":0.5}
        ]),
    );
    let src = bp.design.source.as_ref().unwrap();
    assert_eq!(src.vertices[7][0], first[7][0] + 0.1);
    assert!((src.vertices[first.len()][1] - (first[7][1] - 0.1)).abs() < 1e-6);
    assert_eq!(bp.design.rig.as_ref().unwrap().skin[first.len()].influence(3), 0.);
    let (v, f) = (src.vertices.len(), src.triangles.len());
    apply(
        &mut bp,
        json!([
            {"op":"split","face":0},{"op":"extrude","face":1,"distance":0.12},
            {"op":"smooth","vertex":2,"strength":0.1,"radius":0.3}
        ]),
    );
    let s = bp.design.source.as_ref().unwrap();
    assert_eq!(s.vertices.len(), v + 4);
    assert_eq!(s.triangles.len(), f + 8);
    bp.validate().unwrap();
}

#[test]
fn moving_a_branch_carries_its_descendants_and_only_its_share_of_each_vertex() {
    let mut bp = hand();
    let before = bp.clone();
    apply(&mut bp, json!([{"op":"move","bone":"Wrist","position":[0.,1.1,0.]}]));
    let rig = bp.design.rig.as_ref().unwrap();
    let src = bp.design.source.as_ref().unwrap();
    assert_eq!(rig.bones[0], before.design.rig.as_ref().unwrap().bones[0]);
    assert!((rig.bones[2].position[1] - 1.3).abs() < 1e-5);
    assert!((rig.bones[3].position[1] - 1.6).abs() < 1e-5);
    assert!((src.vertices[7][1] - 1.15).abs() < 1e-5);
    assert_eq!(src.vertices[0], before.design.source.as_ref().unwrap().vertices[0]);
    let shifted = bp.clone();
    apply(&mut bp, json!([{"op":"move","bone":"Wrist","position":[0.,1.,0.],"carry":false}]));
    assert_eq!(bp.design.source, shifted.design.source);
    assert_eq!(bp.design.rig.as_ref().unwrap().bones[2..], shifted.design.rig.as_ref().unwrap().bones[2..]);
}

#[test]
fn sibling_and_mixed_parent_children_keep_a_coherent_editable_skin() {
    let a = hand();
    let mut b = a.clone();
    apply(
        &mut b,
        json!([
            {"op":"move","bone":"Index","position":[0.3,1.7,0]},
            {"op":"sculpt","vertex":7,"delta":[0,0.2,0]},
            {"op":"weight","bone":"Thumb","vertex":7,"value":0.25}
        ]),
    );
    let mut child = crossover_and_mutate(&a, &b, 45, Default::default());
    let rig = child.design.rig.as_ref().unwrap();
    assert!((1.4..1.7).contains(&rig.bones[3].position[1]));
    assert!((0.25..0.75).contains(&rig.skin[7].influence(2)));
    assert!((1.0..1.2).contains(&child.design.source.as_ref().unwrap().vertices[7][1]));
    assert_eq!(child, crossover_and_mutate(&a, &b, 45, Default::default()));
    apply(&mut child, json!([{"op":"rename","bone":"Thumb","name":"Digit"}]));
    for other in [CreatureBlueprint::preset_glider(), a] {
        for seed in 0..16 {
            let descendant = crossover_and_mutate(&child, &other, seed, Default::default());
            descendant.validate().unwrap();
            assert!(descendant.design.rig.is_some());
        }
    }
}

#[test]
fn reordered_siblings_blend_skin_by_name_and_parent_not_list_index() {
    let a = hand();
    let mut b = a.clone();
    let rig = std::sync::Arc::make_mut(b.design.rig.as_mut().unwrap());
    rig.bones.swap(2, 3);
    for w in std::sync::Arc::make_mut(&mut rig.skin) {
        w.joints = w.joints.map(|j| match j {
            2 => 3,
            3 => 2,
            _ => j,
        });
    }
    apply(&mut b, json!([{"op":"flex","bone":"Thumb","degrees":[0,0,30]}]));
    assert_eq!(rig::inheritance(&a, &b), Some(rig::Inheritance::Compatible));
    for seed in 0..12 {
        let child = crossover_and_mutate(&a, &b, seed, Default::default());
        child.validate().unwrap();
        let r = child.design.rig.unwrap();
        let thumb = r.index("Thumb").unwrap();
        assert!((30.0..90.).contains(&r.bones[thumb].flex[2]));
        assert!((r.skin[7].influence(thumb as u16) - 0.75).abs() < 1e-5);
        assert_eq!(r.skin[7].influence(r.index("Index").unwrap() as u16), 0.);
    }
}

#[test]
fn a_new_welded_finger_keeps_one_surface_and_blends_matching_bends_and_paint_across_ages() {
    let mut a = hand();
    let mut b = a.clone();
    apply(
        &mut a,
        json!([
            {"op":"finish","mask":{"bone":"Thumb"},"rgb":[230,180,11]},
            {"op":"key","name":"Wave","time":0}
        ]),
    );
    apply(
        &mut b,
        json!([
            {"op":"add","name":"Little","parent":"Wrist","position":[-0.7,1.4,0],"grow":true,"weld":true,"radius":0.07},
            {"op":"flex","bone":"Thumb","degrees":[0,0,10]},
            {"op":"finish","mask":{"bone":"Thumb"},"rgb":[10,70,225]},
            {"op":"key","name":"Grip","time":0}
        ]),
    );
    a.auto_generate_variants();
    b.auto_generate_variants();
    for (parent, angle) in [(&mut a, -40), (&mut b, -10)] {
        apply(&mut parent.variants.as_mut().unwrap().baby, json!([{"op":"flex","bone":"Thumb","degrees":[0,0,angle]}]));
    }
    assert_eq!(rig::inheritance(&a, &b), Some(rig::Inheritance::Shared { joints: 3 }));
    let mut donors = std::collections::BTreeSet::new();
    for seed in 0..16 {
        let child = genetics::crossover_family(&a, &b, seed, Default::default());
        assert_eq!(child, genetics::crossover_family(&a, &b, seed, Default::default()));
        child.validate().unwrap();
        let r = child.design.rig.as_ref().unwrap();
        donors.insert(r.bones.len());
        let donor = if r.bones.len() == 4 { &a } else { &b };
        let d = donor.design.rig.as_ref().unwrap();
        let stages = child.variants.as_ref().unwrap();
        for (age, baby) in [
            (&child, false),
            (&stages.baby, true),
            (&stages.male, false),
            (&stages.pregnant, false),
            (&stages.elder, false),
        ] {
            let rig = age.design.rig.as_ref().unwrap();
            let src = age.design.source.as_ref().unwrap();
            assert_eq!(rig.skin, d.skin);
            assert_eq!(rig.animations, d.animations);
            assert_eq!(src.vertices, donor.design.source.as_ref().unwrap().vertices);
            assert_eq!(src.triangles, donor.design.source.as_ref().unwrap().triangles);
            let angle = rig.bones[2].flex[2];
            assert!(if baby { angle > -40. && angle < -10. } else { angle > 10. && angle < 90. });
            assert!(src
                .colors
                .iter()
                .zip(rig.skin.iter())
                .any(|(c, w)| w.influence(2) > 0.95 && c[0] > 10 && c[0] < 230));
        }
    }
    assert_eq!(donors.into_iter().collect::<Vec<_>>(), [4, 5]);
    // One parent without stored stages must not erase the other's baby edit.
    b.variants = None;
    let half = genetics::crossover_family(&a, &b, 38, Default::default());
    let angle = half.variants.unwrap().baby.design.rig.unwrap().bones[2].flex[2];
    assert!(angle > -40. && angle < 10.);
}

#[test]
fn changed_ancestry_and_coincident_seams_do_not_exchange_unrelated_edits() {
    let mut a = hand();
    let mut b = a.clone();
    apply(
        &mut b,
        json!([
            {"op":"parent","bone":"Thumb","parent":"Root"},
            {"op":"flex","bone":"Thumb","degrees":[0,0,1]},
            {"op":"flex","bone":"Index","degrees":[0,0,30]}
        ]),
    );
    assert_eq!(rig::inheritance(&a, &b), Some(rig::Inheritance::Shared { joints: 2 }));
    // Give the mate two candidate vertices with identical positions and influence.
    let src = std::sync::Arc::make_mut(b.design.source.as_mut().unwrap());
    src.vertices[1] = src.vertices[0];
    src.colors[0] = [7, 8, 9];
    src.colors[1] = [71, 81, 91];
    for seed in 0..8 {
        let child = crossover_and_mutate(&a, &b, seed, Default::default());
        let thumb = &child.design.rig.as_ref().unwrap().bones[2];
        let donor = if thumb.parent == Some(0) { &b } else { &a };
        assert_eq!(thumb, &donor.design.rig.as_ref().unwrap().bones[2]);
        assert_eq!(child.design.source.as_ref().unwrap().colors[0], donor.design.source.as_ref().unwrap().colors[0]);
    }
    apply(&mut a, json!([{"op":"rename","bone":"Root","name":"Alien"}]));
    assert_eq!(rig::inheritance(&a, &b), Some(rig::Inheritance::Distinct));
    let c = crossover_and_mutate(&a, &b, 10, Default::default());
    assert!(c.design == a.design || c.design == b.design);
}

#[test]
fn captures_actual_creature_skin_and_preserves_movement_and_attached_parts() {
    for mut bp in [CreatureBlueprint::preset_biped(), CreatureBlueprint::preset_kilnivore()] {
        let original = header(&bp);
        let count = original["skins"][0]["joints"].as_array().unwrap().len();
        apply(&mut bp, json!([{"op":"bind"}]));
        let r = bp.design.rig.as_ref().unwrap();
        assert_eq!(r.bones.len(), count);
        assert!(r.skin.len() > 1000);
        let src = bp.design.source.as_ref().unwrap();
        let rest = r.rest(src, &src.rest);
        let p = r.palette(&rest, AnimationActivity::Moving, 0.3, 0.);
        assert!(p.iter().any(|m| math::len(m.translation) > 0.01));
        let h = header(&bp);
        assert_eq!(h["animations"][0]["name"], "Walk");
        assert_eq!(h["animations"][1]["name"], "Greet");
        assert_eq!(h["skins"][0]["joints"].as_array().unwrap().len(), count);
    }
    let mut bp = CreatureBlueprint::preset_biped();
    let original = bp.attachments.clone();
    rig::apply(&mut bp, &Change::Bind { body_only: true }).unwrap();
    assert_eq!(bp.attachments, original);
    assert!(header(&bp)["meshes"].as_array().unwrap().len() > 1);
}

#[test]
fn captured_walk_has_one_root_transform_and_supports_the_feet() {
    let mut bp = CreatureBlueprint::preset_kilnivore();
    rig::apply(&mut bp, &Change::Bind { body_only: false }).unwrap();
    let rig = bp.design.rig.as_ref().unwrap();
    let src = bp.design.source.as_ref().unwrap();
    let sdf = SpineSdf::from_blueprint(&bp);
    let rest = rig.rest(src, sdf.nodes());
    let points = src.vertices.iter().map(|&p| src.fitted_position(p, sdf.nodes())).collect::<Vec<_>>();
    for time in [0., 0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77] {
        let pose = solve_creature_pose(&bp, AnimationActivity::Moving, time, 1., 0.);
        let palette = rig.palette(&rest, AnimationActivity::Moving, time, 0.);
        assert_eq!(palette[0].rotation, [0., 0., 0., 1.]);
        assert_eq!(palette[0].translation, [0.; 3]);
        let turn = math::quat_from_euler_xyz(pose.root_rotation_xyz);
        let height = |i: usize| {
            let p = rig.skin[i]
                .iter()
                .fold([0.; 3], |v, (j, w)| math::add(v, math::scale(palette[j as usize].point(points[i]), w)));
            math::quat_rotate(turn, p)[1] + pose.root_y_offset
        };
        let sampled = src.contacts.iter().map(|&i| height(i as usize)).fold(f32::INFINITY, f32::min);
        assert!(sampled.abs() < 1e-4, "pose {time} support {sampled}");
        let foot = (0..points.len()).map(height).fold(f32::INFINITY, f32::min);
        assert!(foot.abs() < 0.025, "pose {time} foot height {foot}");
    }
}

#[test]
fn reshape_and_fuse_join_pieces_without_losing_the_skin_keys_or_paint() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([
            {"op":"new","shape":"ball"},
            {"op":"reshape","vertex":0,"scale":[1.1,1.0,0.42],"offset":[0,0.07,0],"rotation":[0,0,3]},
            {"op":"add","name":"Tip","parent":"Root","position":[0,1.0,0],"radius":0},
            {"op":"shape","shape":"ball","bone":"Tip","center":[0,1.18,0],"size":0.4,"scale":[0.69,1.76,0.7]},
            {"op":"finish","mask":{"bone":"Tip"},"surface":"metal","rgb":[230,152,61]},
            {"op":"flex","bone":"Tip","degrees":[20,0,0]},
            {"op":"key","name":"Bend","time":0.7}
        ]),
    );
    let before = bp.clone();
    let change = Change::Fuse { detail: 64, smooth: 0.6, pieces: vec![] };
    rig::apply(&mut bp, &change).unwrap();
    let mut second = before.clone();
    rig::apply(&mut second, &change).unwrap();
    assert_eq!(bp.digest(), second.digest());
    let s = bp.design.source.as_ref().unwrap();
    let r = bp.design.rig.as_ref().unwrap();
    let old = before.design.rig.as_ref().unwrap();
    assert_eq!(r.bones, old.bones);
    assert_eq!(r.animations, old.animations);
    assert_eq!(s.vertices.len(), r.skin.len());
    assert!(r.skin.iter().any(|w| (0.1..0.9).contains(&w.influence(1))));
    assert!(r.surfaces.contains(&Some(SurfaceTexture::Metal)));
    assert!(s.colors.contains(&[230, 152, 61]));
    assert!(s.colors.contains(&[208, 125, 81]));
    let mut edges = std::collections::BTreeSet::new();
    let mut volume = 0.;
    for &[a, b, c] in &s.triangles {
        let [x, y, z] = [a, b, c].map(|i| s.vertices[i as usize]);
        volume += math::dot(x, math::cross(y, z)) / 6.;
        for e in [(a, b), (b, c), (c, a)] {
            assert!(edges.insert(e));
        }
    }
    assert!(edges.iter().all(|&(a, b)| edges.contains(&(b, a))));
    assert_eq!(s.triangles.len() + s.vertices.len(), edges.len() / 2 + 2, "one closed outer surface");
    assert!((0.22..0.32).contains(&volume), "outward signed volume {volume}");
    bp.validate().unwrap();
    assert_eq!(header(&bp)["animations"][1]["name"], "Bend");
    let mut open = before.clone();
    std::sync::Arc::make_mut(open.design.source.as_mut().unwrap()).triangles.pop();
    let saved = open.clone();
    assert!(rig::apply(&mut open, &change).unwrap_err().contains("closed"));
    assert_eq!(open, saved);
    assert!(rig::apply(&mut open, &Change::Fuse { detail: 193, smooth: 0., pieces: vec![] }).is_err());
}

#[test]
fn a_local_join_preserves_an_unselected_accent_and_its_material() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([
            {"op":"new","shape":"ball"},
            {"op":"shape","shape":"ball","center":[0.55,0.5,0],"size":0.45,"bone":"Root"},
            {"op":"shape","shape":"box","center":[0.5,0.62,0],"size":0.15,"bone":"Root"}
        ]),
    );
    let accent = bp.design.source.as_ref().unwrap().vertices.len() - 8;
    apply(&mut bp, json!([{"op":"finish","mask":{"shell":accent},"surface":"metal","rgb":[23,168,147]}]));
    let before = bp.clone();
    apply(&mut bp, json!([{"op":"fuse","detail":48,"smooth":0.6,"pieces":[0,accent-1]}]));
    let s = bp.design.source.as_ref().unwrap();
    let old = before.design.source.as_ref().unwrap();
    let k = s.vertices.len() - 8;
    assert_ne!(k, accent);
    assert_eq!(&s.vertices[k..], &old.vertices[accent..]);
    assert_eq!(&s.colors[k..], &old.colors[accent..]);
    let rig = bp.design.rig.as_ref().unwrap();
    assert!(rig.surfaces[k..].iter().all(|&m| m == Some(SurfaceTexture::Metal)));
    assert!(rig.surfaces[..k].iter().all(Option::is_none));
    assert_eq!(rig::piece_mask(s, &[k]).unwrap().iter().filter(|&&v| v).count(), 8);
    assert_eq!(rig::piece_mask(s, &[0]).unwrap().iter().filter(|&&v| v).count(), k);
}

#[test]
fn a_hollow_band_keeps_its_two_lips_and_hole_after_fusion() {
    let mut bp = CreatureBlueprint::preset_blank();
    rig::apply(&mut bp, &Change::New { shape: Primitive::Ring }).unwrap();
    for rebuild in [false, true] {
        if rebuild {
            rig::apply(&mut bp, &Change::Fuse { detail: 48, smooth: 0.35, pieces: vec![] }).unwrap();
        }
        closed_shell(&bp, 0);
        let mesh = bp.design.source.as_ref().unwrap();
        assert!(mesh.vertices.iter().all(|[x, _, z]| x.hypot(*z) > 0.37));
        assert!(mesh.vertices.iter().any(|p| p[1] > 0.67));
        assert!(mesh.vertices.iter().any(|p| p[1] < 0.33));
    }
}

#[test]
fn primitive_faces_point_out_and_add_uses_auto_weights() {
    for shape in [Primitive::Ball, Primitive::Box, Primitive::Rod] {
        let mut bp = CreatureBlueprint::preset_blank();
        rig::apply(&mut bp, &Change::New { shape }).unwrap();
        let s = bp.design.source.as_ref().unwrap();
        for tri in &s.triangles {
            let [a, b, c] = tri.map(|i| s.vertices[i as usize]);
            assert!(math::dot(math::cross(math::sub(b, a), math::sub(c, a)), math::sub(a, [0., 0.5, 0.])) > 0.);
        }
        let p = s.vertices[0];
        apply(&mut bp, json!([{"op":"add","name":"Tip","parent":"Root","position":p}]));
        assert_eq!(bp.design.rig.as_ref().unwrap().skin[0].influence(1), 1.);
    }
}

#[test]
fn binding_preserves_growth_and_reopens_shared_and_edited_stages() {
    let mut bp = CreatureBlueprint::preset_biped();
    let original = bp.clone();
    apply(&mut bp, json!([{"op":"bind"}]));
    for form in [CreatureFormId::Baby, CreatureFormId::Pregnant] {
        let expected = original.generate_form(form);
        let grown = bp.generate_form(form);
        assert_eq!(grown.core, expected.core);
        assert_eq!(grown.base_adult_from_form(form).core, expected.base_adult_from_form(form).core);
    }
    bp.auto_generate_variants();
    let json = bp.to_json_pretty().unwrap();
    assert_eq!(json.matches("\"triangles\"").count(), 1);
    let mut opened = CreatureBlueprint::from_json(&json).unwrap();
    assert_eq!(opened, bp);
    let baby = &mut opened.variants.as_mut().unwrap().baby;
    assert!(std::sync::Arc::ptr_eq(opened.design.rig.as_ref().unwrap(), baby.design.rig.as_ref().unwrap()));
    let name = baby.design.rig.as_ref().unwrap().bones[0].name.clone();
    rig::apply(baby, &Change::Flex { bone: name, degrees: [10., 0., 0.] }).unwrap();
    let json = opened.to_json_pretty().unwrap();
    assert_eq!(json.matches("\"skin\"").count(), 1);
    assert_eq!(CreatureBlueprint::from_json(&json).unwrap(), opened);
    let mut v: Value = serde_json::from_str(&json).unwrap();
    v["shared_from_adult"][0] = json!(255);
    assert!(serde_json::from_value::<CreatureBlueprint>(v).is_err());
}
fn closed_mesh(bp: &CreatureBlueprint) {
    closed_shell(bp, 2);
}

fn closed_shell(bp: &CreatureBlueprint, euler_characteristic: usize) {
    let s = bp.design.source.as_ref().unwrap();
    let mut edges = std::collections::BTreeMap::new();
    for &[a, b, c] in &s.triangles {
        for (i, j) in [(a, b), (b, c), (c, a)] {
            assert!(edges.insert((i, j), ()).is_none(), "duplicate edge {i} {j}");
        }
    }
    for &(i, j) in edges.keys() {
        assert!(edges.contains_key(&(j, i)), "boundary {i} {j}");
    }
    assert_eq!(s.vertices.len() + s.triangles.len(), edges.len() / 2 + euler_characteristic);
}
#[test]
fn welded_branch_is_closed_before_and_after_simplification() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([{"op":"new","shape":"ball"},{"op":"add","name":"Tip","parent":"Root","position":[0,1.42,0],"radius":0.14,"grow":true,"weld":true}]),
    );
    closed_mesh(&bp);
    let n = bp.design.source.as_ref().unwrap().triangles.len();
    apply(&mut bp, json!([{"op":"reduce","fraction":0.55}]));
    closed_mesh(&bp);
    assert!(bp.design.source.as_ref().unwrap().triangles.len() < n);
    assert!(bp.design.rig.as_ref().unwrap().skin.iter().any(|w| w.influence(1) > 0.9));
}
#[test]
fn mask_transforms_and_named_keys_survive_export() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([{"op":"new","shape":"box"},{"op":"add","name":"Leaf","parent":"Root","position":[0,1,0],"radius":0}]),
    );
    let base = bp.design.source.as_ref().unwrap().vertices.len();
    apply(
        &mut bp,
        json!([
          {"op":"shape","bone":"Leaf","shape":"box","center":[0,1,0],"size":0.2,"scale":[3,1,1],"rotation":[0,0,90]},
          {"op":"finish","mask":{"bone":"Leaf"},"surface":"metal","rgb":[12,42,96]},
          {"op":"finish","mask":{"shell":0},"surface":"bark"},

          {"op":"key","name":"Wave","time":0},
          {"op":"flex","bone":"Leaf","degrees":[0,0,80]},
          {"op":"key","name":"Wave","time":1},
          {"op":"recall","name":"Wave","time":0.5},
          {"op":"key","name":"Curl","time":1}
        ]),
    );
    let wrong =
        serde_json::from_value(json!({"op":"finish","mask":{"shell":0},"vertex":base,"rgb":[252,52,10]})).unwrap();
    assert!(rig::apply(&mut bp, &wrong).is_err());
    let source = bp.design.source.as_ref().unwrap();
    let r = bp.design.rig.as_ref().unwrap();
    assert_eq!(r.bones[1].flex, [0., 0., 40.]);
    assert_eq!(r.surfaces[0], Some(SurfaceTexture::Bark));
    assert_eq!(r.surfaces[base], Some(SurfaceTexture::Metal));
    assert_eq!(source.colors[base], [12, 42, 96]);
    let width = |i: usize| {
        source.vertices[base..].iter().map(|p| p[i]).fold(f32::NEG_INFINITY, f32::max)
            - source.vertices[base..].iter().map(|p| p[i]).fold(f32::INFINITY, f32::min)
    };
    assert!((width(1) / width(0) - 3.).abs() < 0.001);
    let doc = header(&bp);
    assert!(doc["meshes"][0]["primitives"].as_array().unwrap().len() >= 2);
    for name in ["Wave", "Curl"] {
        assert!(doc["animations"].as_array().unwrap().iter().any(|c| c["name"] == name));
    }
    apply(&mut bp, json!([{"op":"delete_key","name":"Curl","time":1}]));
    assert_eq!(bp.design.rig.as_ref().unwrap().animations.len(), 1);
}

#[test]
fn malformed_edits_report_valid_bounds_and_part_segment_count() {
    let mut bp = CreatureBlueprint::preset_biped();
    let limb = bp.attachments.iter_mut().find(|a| a.limb_chain.is_some()).unwrap();
    let n = limb.limb_chain.as_ref().unwrap().segments.len();
    let id = limb.id;
    limb.design.joint_directions = vec![[1., 0., 0.]; n + 1];
    let error = bp.validate().unwrap_err().to_string();
    assert!(
        error.contains(&format!("expected {n} unit vectors")) && error.contains(&format!("got {}", n + 1)),
        "{error}"
    );
    let mut bp = CreatureBlueprint::preset_biped();
    for op in [
        json!({"op":"joint","target":id,"index":99,"delta":[0,0,0]}),
        json!({"op":"segment","target":id,"index":99,"length":0.3}),
    ] {
        let recipe = json!({"version":1,"operations":[op]}).to_string();
        let message = edit::apply(&bp, recipe.as_bytes(), |_| Err("unused".into())).err().unwrap().to_string();
        assert!(message.contains(&format!("{n} segments")) && message.contains("got 99"), "{message}");
    }
    bp.attachments[0].scale = [10.; 3];
    assert!(bp.validate().unwrap_err().to_string().contains("0.15 to 4"));
}
