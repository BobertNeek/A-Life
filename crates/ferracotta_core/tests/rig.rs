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
