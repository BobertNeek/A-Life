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

#[test]
fn hold_can_fix_one_joint_or_a_reparented_branch_without_changing_its_neighbours() {
    let mut bp = hand();
    apply(
        &mut bp,
        json!([
            {"op":"parent","bone":"Thumb","parent":"Index"},
            {"op":"key","name":"Point","time":1},
            {"op":"flex","bone":"Thumb","degrees":[20,0,40]},
            {"op":"flex","bone":"Index","degrees":[35,0,0]},
            {"op":"flex","bone":"Wrist","degrees":[0,18,0]},
            {"op":"key","name":"Point","time":2},
            {"op":"key","name":"Other","time":0},
            {"op":"walk","name":"Point"}
        ]),
    );
    let original = bp.clone();
    let before = original.design.rig.as_ref().unwrap();
    let thumb = before.index("Thumb").unwrap();
    let index = before.index("Index").unwrap();
    assert!(thumb < index);
    assert!(before.branch_mask(before.bones.len()).is_err());
    for branch in [false, true] {
        let mut copy = original.clone();
        let mut edit = json!({"op":"hold","name":"Point","bone":"Index"});
        if branch {
            edit["branch"] = true.into()
        }
        apply(&mut copy, json!([edit]));
        let rig = copy.design.rig.as_ref().unwrap();
        let clip = &rig.animations[0];
        assert!(clip.walk);
        assert_eq!(clip.keys.len(), 3);
        assert_eq!(rig.animations[1], before.animations[1]);
        assert_eq!(rig.bones, before.bones);
        assert_eq!(rig.skin, before.skin);
        assert_eq!(copy.design.source, original.design.source);
        for time in [0., 0.5, 1., 1.5, 2.] {
            let mut expected = before.animations[0].sample(time);
            expected[index] = before.bones[index].flex;
            if branch {
                expected[thumb] = before.bones[thumb].flex;
            }
            assert_eq!(clip.sample(time), expected);
        }
        let once = copy.clone();
        apply(&mut copy, json!([edit]));
        assert!(copy == once);
    }
    for (name, bone) in [("Lost", "Index"), ("Point", "Lost")] {
        assert!(rig::apply(&mut bp, &Change::Hold { name: name.into(), bone: bone.into(), branch: true }).is_err());
        assert!(bp == original);
    }
}

#[test]
fn holds_never_drop_a_key_to_make_room_for_the_initial_bend() {
    let mut bp = hand();
    let keys = (1..=128).map(|i| json!({"op":"key","name":"Full","time":i as f32 / 4.})).collect();
    apply(&mut bp, Value::Array(keys));
    let original = bp.clone();
    let hold = Change::Hold { name: "Full".into(), bone: "Thumb".into(), branch: false };
    assert!(rig::apply(&mut bp, &hold).unwrap_err().contains("key at zero"));
    assert!(bp == original);
    apply(&mut bp, json!([{"op":"flex","bone":"Thumb","degrees":[0,0,0]}]));
    rig::apply(&mut bp, &hold).unwrap();
    let clip = &bp.design.rig.as_ref().unwrap().animations[0];
    assert_eq!(clip.keys.len(), 128);
    assert_eq!(clip.keys[0].time, 0.25);
    assert!(clip.keys.iter().all(|key| key.angles[2] == [0.; 3]));
}

fn header(bp: &CreatureBlueprint) -> Value {
    let bytes = export_glb(bp).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + len]).unwrap()
}

#[test]
fn front_and_back_paws_share_the_floor_as_a_bound_family_grows() {
    let mut bp = CreatureBlueprint::preset_quadruped();
    apply(&mut bp, json!([{"op":"bind"}]));
    let document: Value = serde_json::from_str(&bp.to_json_pretty().unwrap()).unwrap();
    let feet = document["design"]["rig"]["feet"].as_array().unwrap();
    assert_eq!(feet.len(), 4);
    let label = bp.design.rig.as_ref().unwrap().bones[feet[0].as_u64().unwrap() as usize].name.clone();
    apply(&mut bp, json!([{"op":"rename","bone":label,"name":"Boot"}]));
    let mut keyed = bp.clone();
    apply(
        &mut keyed,
        json!([
            {"op":"key","name":"Pace","time":0},
            {"op":"flex","bone":"Boot","degrees":[8,0,0]},
            {"op":"key","name":"Pace","time":0.4},
            {"op":"flex","bone":"Boot","degrees":[0,0,0]},
            {"op":"key","name":"Pace","time":0.8},
            {"op":"walk","name":"Pace"}
        ]),
    );
    let mut compensated = false;
    for (family, age) in [&bp, &keyed]
        .into_iter()
        .flat_map(|family| [CreatureFormId::Baby, CreatureFormId::Pregnant].map(|age| (family, age)))
    {
        let body = family.generate_form(age);
        let rig = body.design.rig.as_ref().unwrap();
        let s = body.design.source.as_ref().unwrap();
        let sdf = SpineSdf::from_blueprint(&body);
        let rest = rig.rest(s, sdf.nodes());
        let ground = rig::GroundSurface::new(rig, s, sdf.nodes());
        let mut ends: Vec<_> = feet.iter().map(|v| v.as_u64().unwrap() as usize).collect();
        ends.sort_by(|&a, &b| rest[a][2].total_cmp(&rest[b][2]));
        let mut paw_points = [vec![], vec![]];
        let mut authored = [f32::INFINITY; 2];
        for ((&p, w), used) in s.vertices.iter().zip(rig.skin.iter()).zip(s.surface_vertices()) {
            if !used {
                continue;
            }
            let j = w.dominant().unwrap().0 as usize;
            if let Some(i) = ends.iter().position(|&v| v == j) {
                paw_points[i / 2].push((s.fitted_position(p, sdf.nodes()), w));
                authored[i / 2] = authored[i / 2].min(p[1]);
            }
        }
        let stride = ends
            .iter()
            .map(|&j| {
                let k = rig.bones[j].parent.unwrap() as usize;
                let h = rig.bones[k].parent.unwrap() as usize;
                let span = |a, b, c| math::distance(a, b) + math::distance(b, c);
                span(rest[h], rest[k], rest[j])
                    / span(rig.bones[h].position, rig.bones[k].position, rig.bones[j].position)
            })
            .fold(f32::INFINITY, f32::min);
        for step in 0..12 {
            let t = step as f32 * rig.walk_duration().unwrap() / 12.;
            let act = AnimationActivity::Moving;
            let palette = rig.fitted_palette(&rest, act, t, 0., 0., ground.walk_fit());
            if step == 0 && rig.animations.iter().any(|clip| clip.walk) {
                // The source has unequal front and rear leg lengths.
                // Before the body tilts onto the floor, the neutral key
                // preserves that difference at the scale of the stride.
                let raw = rig.palette(&rest, act, t, 0.);
                let expected = (authored[0] - authored[1]) * stride;
                let spread = |transforms: &[rig::Transform]| {
                    let heights = paw_points.each_ref().map(|patch| {
                        patch
                            .iter()
                            .map(|&(p, w)| w.iter().map(|(j, k)| transforms[j as usize].point(p)[1] * k).sum::<f32>())
                            .fold(f32::INFINITY, f32::min)
                    });
                    heights[0] - heights[1]
                };
                let (before, after) = (spread(&raw), spread(&palette));
                assert!((after - expected).abs() < 0.0001, "{age:?} expected {expected}, measured {after}");
                compensated |= (before - after).abs() > 0.001;
            }
            let pose = ik::solve_with_skin(&body, act, t, 1., 0., 0., Some((&ground, &palette)));
            let once = solve_creature_pose(&body, act, t, 1., 0.);
            assert!((once.root_y_offset - pose.root_y_offset).abs() < 1e-5);
            assert!(math::distance(once.root_rotation_xyz, pose.root_rotation_xyz) < 1e-5);
            let q = math::quat_from_euler_xyz(pose.root_rotation_xyz);
            let height = |points: &Vec<([f32; 3], &rig::Weights)>| {
                points
                    .iter()
                    .map(|&(p, w)| {
                        let v = w
                            .iter()
                            .fold([0.; 3], |s, (j, k)| math::add(s, math::scale(palette[j as usize].point(p), k)));
                        math::quat_rotate(q, v)[1] + pose.root_y_offset
                    })
                    .fold(f32::INFINITY, f32::min)
            };
            let (fore, hind) = (height(&paw_points[0]), height(&paw_points[1]));
            assert!((fore - hind).abs() < 0.0001, "{age:?} step {step}, front {fore} back {hind}");
        }
    }
    assert!(compensated, "test must exercise unequal growth of the two pairs of paw pads");
    apply(&mut bp, json!([{"op":"remove","bone":"Boot"}]));
    bp.validate().unwrap();
    let document: Value = serde_json::from_str(&bp.to_json_pretty().unwrap()).unwrap();
    assert_eq!(document["design"]["rig"]["feet"].as_array().unwrap().len(), 3);
}

#[test]
fn an_authored_step_keeps_its_travel_when_only_one_leg_grows_longer() {
    let mut bp = CreatureBlueprint::preset_quadruped();
    apply(&mut bp, json!([{"op":"bind"}]));
    let rig = bp.design.rig.as_ref().unwrap();
    let foot = serde_json::to_value(rig).unwrap()["feet"][0].as_u64().unwrap() as usize;
    let knee = rig.bones[foot].parent.unwrap() as usize;
    let hip = rig.bones[knee].parent.unwrap() as usize;
    let label = rig.bones[hip].name.clone();
    apply(
        &mut bp,
        json!([
            {"op":"key","name":"Step","time":0.},
            {"op":"flex","bone":label,"degrees":[9,0,0]},
            {"op":"key","name":"Step","time":0.4},
            {"op":"flex","bone":label,"degrees":[0,0,0]},
            {"op":"key","name":"Step","time":0.8},
            {"op":"walk","name":"Step"}
        ]),
    );
    let rig = bp.design.rig.as_ref().unwrap();
    let original: Vec<_> = rig.bones.iter().map(|b| b.position).collect();
    let mut grown = original.clone();
    // Scale just this chain about its planted toe. Replaying the identical
    // angles would make it drag 30% farther than the other three paws.
    for i in [hip, knee] {
        grown[i] = math::add(original[foot], math::scale(math::sub(original[i], original[foot]), 1.3));
    }
    let paw = |rest: &[[f32; 3]], t| rig.palette(rest, AnimationActivity::Moving, t, 0.)[foot].point(rest[foot]);
    assert!((paw(&original, 0.4)[2] - original[foot][2]).abs() > 0.01);
    for t in [0., 0.23, 0.4, 0.55, 0.8] {
        let (a, b) = (paw(&original, t), paw(&grown, t));
        assert!(math::distance(a, b) < 0.0002, "{t} s: {a:?} vs {b:?}");
    }
}

#[test]
fn angle_programs_stop_on_the_first_bad_joint_even_before_a_correcting_key() {
    let bp = hand();
    let saved = bp.clone();
    for op in ["flex", "orient"] {
        let turn = |bone: &str, degrees: i32| json!({"op":"rig","edit":{"op":op,"bone":bone,"degrees":[0,degrees,0]}});
        for bad in [turn("Index", 181), turn("Index", -181), turn("Missing", 10)] {
            let script = json!({"version":1,"operations":[turn("Index", 180), bad, turn("Index", 0)]});
            let error = edit::apply(&bp, script.to_string().as_bytes(), |_| unreachable!()).unwrap_err();
            assert_eq!(error.operation, Some(1));
            assert_eq!(bp, saved);
        }
    }
}

#[test]
fn an_unused_point_cannot_lift_the_rendered_body_off_the_stand() {
    let mut bp = hand();
    let expected = solve_creature_pose(&bp, AnimationActivity::Idle, 0., 1., 0.).root_y_offset;
    let src = std::sync::Arc::make_mut(bp.design.source.as_mut().unwrap());
    let spare = src.vertices.len() as u32;
    src.vertices.push([0., -5., 0.]);
    if !src.colors.is_empty() {
        src.colors.push(src.colors[0]);
    }
    src.fit_contacts();
    assert!(!src.contacts.contains(&spare));
    let rig = std::sync::Arc::make_mut(bp.design.rig.as_mut().unwrap());
    let skin = std::sync::Arc::make_mut(&mut rig.skin);
    skin.push(skin[0]);
    bp.validate().unwrap();
    let rig = bp.design.rig.as_ref().unwrap();
    let source = bp.design.source.as_ref().unwrap();
    let sdf = SpineSdf::from_blueprint(&bp);
    let palette = rig.palette(&rig.rest(source, sdf.nodes()), AnimationActivity::Idle, 0., 0.);
    let ground = rig::GroundSurface::new(rig, source, sdf.nodes());
    for data in [None, Some((&ground, palette.as_slice()))] {
        let pose = ik::solve_with_skin(&bp, AnimationActivity::Idle, 0., 1., 0., 0., data);
        assert!((pose.root_y_offset - expected).abs() < 0.00001);
    }
}

#[test]
fn ground_follows_weighted_vertices_outside_the_rest_contacts() {
    let mut bp = hand();
    apply(
        &mut bp,
        json!([
            {"op":"shape","bone":"Thumb","shape":"ball","center":[0.65,0.2,0],"size":0.2},
            {"op":"key","name":"Tuck","time":0},
            {"op":"flex","bone":"Thumb","degrees":[0,0,-130]},
            {"op":"key","name":"Tuck","time":1}
        ]),
    );
    // Model a legacy card whose sparse contact guesses missed a moving foot.
    std::sync::Arc::make_mut(bp.design.source.as_mut().unwrap()).contacts = vec![7];
    let source = bp.design.source.as_ref().unwrap();
    let rig = bp.design.rig.as_ref().unwrap();
    let sdf = SpineSdf::from_blueprint(&bp);
    let rest = rig.rest(source, sdf.nodes());
    let ground = rig::GroundSurface::new(rig, source, sdf.nodes());
    let floor = 0.53;
    let check = |pose: &SolvedCreaturePose, palette: &[rig::Transform]| {
        let turn = math::quat_from_euler_xyz(pose.root_rotation_xyz);
        let low = source
            .vertices
            .iter()
            .zip(rig.skin.iter())
            .map(|(&v, w)| {
                let p = source.fitted_position(v, sdf.nodes());
                let q = w
                    .iter()
                    .fold([0.; 3], |s, (j, weight)| math::add(s, math::scale(palette[j as usize].point(p), weight)));
                math::quat_rotate(turn, q)[1] + pose.root_y_offset
            })
            .fold(f32::INFINITY, f32::min);
        assert!((low - floor).abs() < 0.00001, "{low} vs {floor}");
    };
    for i in 0..25 {
        let t = i as f32 / 24.;
        let activity = AnimationActivity::Moving;
        let native = rig.palette(&rest, activity, t, 0.);
        check(&solve_creature_pose(&bp, activity, t, 1., floor), &native);
        let keys = rig.clip_palette(&rest, "Tuck", t).unwrap();
        let pose = ik::solve_with_skin(&bp, activity, t, 1., floor, 0., Some((&ground, &keys)));
        check(&pose, &keys);
    }
}

#[test]
fn named_stride_loops_in_motion_exports_and_clears_without_losing_keys() {
    let mut bp = hand();
    apply(
        &mut bp,
        json!([
            {"op":"key","name":"Step","time":0},
            {"op":"flex","bone":"Index","degrees":[0,0,60]},
            {"op":"key","name":"Step","time":0.375},
            {"op":"flex","bone":"Index","degrees":[0,0,0]},
            {"op":"key","name":"Step","time":0.75}
        ]),
    );
    let unassigned = bp.digest();
    assert!(rig::apply(&mut bp, &Change::Walk { name: Some("Unknown".into()) }).is_err());
    assert_eq!(bp.digest(), unassigned);
    apply(&mut bp, json!([{"op":"walk","name":"Step"}]));
    assert_ne!(bp.digest(), unassigned);
    let r = bp.design.rig.as_ref().unwrap();
    assert_eq!(r.walk_duration(), Some(0.75));
    let rest = r.rest(bp.design.source.as_ref().unwrap(), SpineSdf::from_blueprint(&bp).nodes());
    let i = r.index("Index").unwrap();
    let mark = [0.35, 1.6, 0.];
    for t in [0., 0.1875, 0.375, 0.5, 0.75, 1.125] {
        let played = r.palette(&rest, AnimationActivity::Moving, t, 0.);
        let preview = r.clip_palette(&rest, "Step", t % 0.75).unwrap();
        for (a, b) in played.iter().zip(preview) {
            assert!(math::distance(a.point(mark), b.point(mark)) < 1e-5);
        }
    }
    let held = r.palette(&rest, AnimationActivity::Idle, 0.375, 0.);
    let step = r.palette(&rest, AnimationActivity::Moving, 0.375, 0.);
    assert!(math::distance(held[i].point(mark), step[i].point(mark)) > 0.1);
    let doc = header(&bp);
    let clips = doc["animations"].as_array().unwrap();
    let baked = clips.iter().find(|c| c["name"] == "Walk").unwrap();
    let clock = baked["samplers"][0]["input"].as_u64().unwrap() as usize;
    assert_eq!(doc["accessors"][clock]["max"][0], 0.75);
    assert!(clips.iter().any(|c| c["name"] == "Step"));
    assert_eq!(CreatureBlueprint::from_json(&bp.to_json_pretty().unwrap()).unwrap().digest(), bp.digest());
    apply(&mut bp, json!([{"op":"walk","name":null}]));
    assert_eq!(bp.digest(), unassigned);
    apply(&mut bp, json!([{"op":"walk","name":"Step"},{"op":"eyelids","name":"Step"}]));
    let clip = &bp.design.rig.as_ref().unwrap().animations[0];
    assert!(clip.eyelids && !clip.walk);
}

#[test]
fn a_named_greeting_loops_when_signalling_exports_and_can_revert_to_the_capture() {
    let mut bp = hand();
    apply(
        &mut bp,
        json!([
            {"op":"key","name":"Stride","time":0},
            {"op":"walk","name":"Stride"},
            {"op":"key","name":"Wave","time":0},
            {"op":"flex","bone":"Index","degrees":[0,0,50]},
            {"op":"key","name":"Wave","time":0.375},
            {"op":"flex","bone":"Index","degrees":[0,0,0]},
            {"op":"key","name":"Wave","time":0.75}
        ]),
    );
    let original = bp.clone();
    assert!(rig::apply(&mut bp, &Change::Greet { name: Some("Missing".into()) }).is_err());
    assert!(bp == original);
    apply(&mut bp, json!([{"op":"greet","name":"Wave"}]));
    assert_ne!(bp.digest(), original.digest());
    let r = bp.design.rig.as_ref().unwrap();
    assert!(r.animations[0].walk && r.animations[1].greet);
    let rest = r.rest(bp.design.source.as_ref().unwrap(), SpineSdf::from_blueprint(&bp).nodes());
    let mark = [0.35, 1.6, 0.];
    for t in [0., 0.1875, 0.375, 0.75, 1.125] {
        let played = r.palette(&rest, AnimationActivity::Signaling, t, 0.);
        let expected = r.clip_palette(&rest, "Wave", t % 0.75).unwrap();
        for (a, b) in played.iter().zip(expected) {
            assert!(math::distance(a.point(mark), b.point(mark)) < 1e-5);
        }
    }
    let doc = header(&bp);
    let actions = doc["animations"].as_array().unwrap();
    let greeting = actions.iter().find(|a| a["name"] == "Greet").unwrap();
    let clock = greeting["samplers"][0]["input"].as_u64().unwrap() as usize;
    assert_eq!(doc["accessors"][clock]["max"][0], 0.75);
    assert!(actions.iter().any(|a| a["name"] == "Wave"));
    assert_eq!(CreatureBlueprint::from_json(&bp.to_json_pretty().unwrap()).unwrap().digest(), bp.digest());
    apply(&mut bp, json!([{"op":"greet","name":null}]));
    assert!(bp == original);
    apply(&mut bp, json!([{"op":"greet","name":"Wave"},{"op":"greet","name":"Stride"}]));
    let clips = &bp.design.rig.as_ref().unwrap().animations;
    assert!(clips[0].greet && !clips[0].walk && !clips[1].greet);
    apply(&mut bp, json!([{"op":"eyelids","name":"Stride"}]));
    let clips = &bp.design.rig.as_ref().unwrap().animations;
    assert!(clips[0].eyelids && !clips[0].greet);
}

#[test]
fn eyelid_keys_layer_only_the_changing_joints_and_can_be_reassigned() {
    let mut bp = hand();
    apply(
        &mut bp,
        json!([
            {"op":"key","name":"Closed","time":0},
            {"op":"key","name":"Blink","time":0},
            {"op":"flex","bone":"Index","degrees":[0,0,-80]},
            {"op":"key","name":"Blink","time":0.5},
            {"op":"flex","bone":"Index","degrees":[0,0,-90]},
            {"op":"key","name":"Blink","time":1},
            {"op":"flex","bone":"Index","degrees":[0,0,0]}
        ]),
    );
    let unassigned = bp.digest();
    apply(&mut bp, json!([{"op":"eyelids","name":"Blink"}]));
    assert_ne!(bp.digest(), unassigned);
    let assigned = bp.clone();
    assert!(rig::apply(&mut bp, &Change::Eyelids { name: Some("Unknown".into()) }).is_err());
    assert_eq!(bp.digest(), assigned.digest());
    let r = bp.design.rig.as_ref().unwrap();
    let rest = r.rest(bp.design.source.as_ref().unwrap(), SpineSdf::from_blueprint(&bp).nodes());
    let idle = AnimationActivity::Idle;
    let open = r.palette(&rest, idle, 0., 0.5);
    let half = r.palette_with_eyelids(&rest, idle, 0., 0.5, 0.5);
    let closed = r.palette_with_eyelids(&rest, idle, 0., 0.5, 1.);
    assert_eq!(open[2].rotation, half[2].rotation, "constant keys must not add a second bend");
    assert_eq!(open[2].rotation, closed[2].rotation);
    let keyed = r.clip_palette(&rest, "Blink", 0.5).unwrap();
    assert_eq!(keyed[3].rotation, half[3].rotation, "middle keys should control the timing");
    assert_ne!(half[3].rotation, closed[3].rotation);
    let mut invalid = (**r).clone();
    invalid.animations[0].eyelids = true;
    assert!(invalid.validate(bp.design.source.as_ref().unwrap()).is_err());
    apply(&mut bp, json!([{"op":"eyelids","name":"Closed"}]));
    let r = bp.design.rig.as_ref().unwrap();
    assert!(r.animations[0].eyelids && !r.animations[1].eyelids);
    let one = r.palette_with_eyelids(&rest, idle, 0., 0., 0.5);
    assert_eq!(one[2].rotation, open[2].rotation);
    apply(&mut bp, json!([{"op":"eyelids","name":null}]));
    assert_eq!(bp.digest(), unassigned);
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
        json!({"op":"soften","vertex":7,"passes":0}),
        json!({"op":"soften","vertex":7,"passes":97}),
        json!({"op":"soften","vertex":7,"passes":1,"radius":-1.0}),
        json!({"op":"soften","vertex":999999,"passes":1}),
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
fn a_whole_piece_takes_one_weight_even_where_it_touches_another_surface() {
    let mut bp = hand();
    let first = bp.design.source.as_ref().unwrap().vertices.len();
    let center = bp.design.source.as_ref().unwrap().vertices[7];
    apply(&mut bp, json!([{"op":"shape","bone":"Root","shape":"ball","size":0.2,"center":center}]));
    let old = bp.clone();
    let count = bp.design.source.as_ref().unwrap().vertices.len();
    apply(&mut bp, json!([{"op":"weight_piece","bone":"Thumb","vertex":first+5,"value":0.625}]));
    let weights = &bp.design.rig.as_ref().unwrap().skin;
    assert_eq!(weights[..first], old.design.rig.as_ref().unwrap().skin[..first]);
    assert!(weights[first..].iter().all(|w| w.influence(2) == 0.625 && w.influence(0) == 0.375));
    assert_eq!(bp.design.source.as_ref().unwrap().vertices, old.design.source.as_ref().unwrap().vertices);
    let piece = |vertex, value| Change::WeightPiece { vertex, value, bone: "Thumb".into() };
    rig::apply(&mut bp, &piece(first, 1.)).unwrap();
    assert!(bp.design.rig.as_ref().unwrap().skin[first..].iter().all(|w| w.influence(2) == 1.));
    let digest = bp.visual_digest();
    for bad in [piece(count, 1.), piece(first, -0.2), piece(first, f32::NAN)] {
        assert!(rig::apply(&mut bp, &bad).is_err());
    }
    assert!(rig::apply_stroke(&mut bp, &piece(first, 0.), &[7]).is_err());
    assert_eq!(bp.visual_digest(), digest);
    rig::apply(&mut bp, &piece(first, 0.)).unwrap();
    assert!(bp.design.rig.as_ref().unwrap().skin[first..].iter().all(|w| w.influence(1) == 1.));
}

#[test]
fn soften_blends_joint_weights_only_on_the_requested_clay() {
    let mut bp = hand();
    let first = bp.design.source.as_ref().unwrap().vertices.len();
    let at = bp.design.source.as_ref().unwrap().vertices[7];
    apply(&mut bp, json!([{"op":"shape","bone":"Root","shape":"ball","size":0.2,"center":at}]));
    let before = bp.design.rig.as_ref().unwrap().skin.clone();
    let source = bp.design.source.clone();
    let visual = bp.visual_digest();
    apply(&mut bp, json!([{"op":"soften","vertex":7,"passes":1,"radius":0}]));
    let single = &bp.design.rig.as_ref().unwrap().skin;
    assert_ne!(bp.visual_digest(), visual);
    assert!(single[7].influence(2) > 0. && single[7].influence(2) < before[7].influence(2));
    assert_eq!(single[..7], before[..7]);
    assert_eq!(single[8..], before[8..]);
    apply(&mut bp, json!([{"op":"soften","vertex":7,"passes":6}]));
    let skin = &bp.design.rig.as_ref().unwrap().skin;
    assert!(skin[..7].iter().any(|w| w.influence(2) > 0.));
    assert_eq!(skin[first..], before[first..]);
    assert_eq!(source.as_ref().unwrap().vertices, bp.design.source.as_ref().unwrap().vertices);
    assert!(skin.iter().all(|w| (w.weights.iter().sum::<f32>() - 1.).abs() < 1e-5));
}

#[test]
fn fast_finish_and_weight_strokes_match_individual_dabs_and_roll_back_bad_samples() {
    let mut slow = hand();
    let mut fast = slow.clone();
    let via = [1, 4, 2, 4, 1];
    let finish = |vertex| Change::Finish {
        vertex: Some(vertex),
        mask: rig::Mask::Brush,
        radius: Some(1.4),
        rgb: Some([16, 201, 192]),
        surface: Some(SurfaceTexture::Metal),
        strength: 0.48,
    };
    for dab in [finish as fn(usize) -> Change, |vertex| Change::Weight {
        vertex,
        bone: "Thumb".to_string(),
        value: 0.72,
        radius: 1.4,
    }] {
        for v in via.into_iter().chain([6]) {
            rig::apply(&mut slow, &dab(v)).unwrap();
        }
        rig::apply_stroke(&mut fast, &dab(6), &via).unwrap();
        assert_eq!(fast, slow);
        assert!(rig::apply_stroke(&mut fast, &dab(6), &[3, usize::MAX]).is_err());
        assert_eq!(fast, slow);
    }
    assert!(rig::apply_stroke(&mut fast, &Change::Split { face: 0 }, &via).is_err());
    assert_eq!(fast, slow);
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
    let area = rig::brush_selection(src, 7, 0.5).unwrap();
    assert!(area.contains(&(7, 1.)));
    assert!(area.iter().all(|&(i, _)| i < first.len()));
    assert_eq!(rig::brush_selection(src, 7, 0.).unwrap(), [(7, 1.)]);
    let mut invalid = (**src).clone();
    invalid.triangles[0][2] = u32::MAX;
    assert!(rig::brush_selection(&invalid, 7, 0.5).is_err());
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
        // The extremities at rest can all be above the supporting toe.
        // Require contact for the actual lowest weighted vertex.
        let foot = src.triangles.iter().flatten().map(|&i| height(i as usize)).fold(f32::INFINITY, f32::min);
        assert!(foot.abs() < 1e-5, "pose {time} foot height {foot}");
    }
}

#[test]
fn extending_a_rounded_tip_keeps_the_knuckle_as_wide_as_the_previous_segment() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([
            {"op":"new","shape":"ball"},
            {"op":"add","name":"Knuckle","parent":"Root","position":[0,1.3,0],"radius":0.1,"grow":true,"weld":true}
        ]),
    );
    let before = bp.design.source.clone().unwrap();
    let mut crooked = bp.clone();
    apply(
        &mut crooked,
        json!([
            {"op":"add","name":"Tip","parent":"Knuckle","position":[0.18,1.54,0],"radius":0.08,"grow":true,"weld":true}
        ]),
    );
    let elbow = crooked.design.source.as_ref().unwrap();
    let center = [0., 1.3, 0.];
    let new_axis = [0.6, 0.8, 0.];
    let cut = math::normalize_or(math::add([0., 1., 0.], new_axis), new_axis);
    for (i, &[x, y, z]) in before.vertices.iter().enumerate() {
        if (y - 1.354).abs() < 1e-4 && (x.hypot(z) - 0.054).abs() < 1e-4 {
            let p = math::sub(elbow.vertices[i], center);
            assert!((math::dot(p, cut) - 0.054).abs() < 1e-4);
            assert!((0.075..0.082).contains(&math::len(math::cross(p, cut))));
        }
    }
    closed_mesh(&crooked);
    apply(
        &mut bp,
        json!([
            {"op":"add","name":"Tip","parent":"Knuckle","position":[0,1.6,0],"radius":0.08,"grow":true,"weld":true}
        ]),
    );
    let after = bp.design.source.as_ref().unwrap();
    let mut widened = 0;
    for (i, &[x, y, z]) in before.vertices.iter().enumerate() {
        if (y - 1.354).abs() < 1e-4 && (x.hypot(z) - 0.054).abs() < 1e-4 {
            let [u, h, v] = after.vertices[i];
            assert!((0.075..0.082).contains(&u.hypot(v)));
            assert!((h - y).abs() < 1e-5);
            widened += 1;
        }
    }
    assert!(widened >= 12);
}

#[test]
fn a_thin_detail_follows_its_curved_support_without_losing_its_finish() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([
            {"op":"new","shape":"ball"},
            {"op":"add","name":"Pad","parent":"Root","position":[0,1.8,0],"radius":0},
            {"op":"shape","shape":"ball","bone":"Pad","center":[0,1.8,0],"size":1.0},
            {"op":"shape","shape":"ball","bone":"Root","center":[0,2.36,0],"size":0.5,"scale":[1,0.08,0.7],"rotation":[0,28,0]},
            {"op":"finish","mask":{"shell":524},"surface":"metal","rgb":[215,127,52]}
        ]),
    );
    let old = bp.clone();
    apply(&mut bp, json!([{"op":"reshape","vertex":524,"fit":true}]));
    let s = bp.design.source.as_ref().unwrap();
    let r = bp.design.rig.as_ref().unwrap();
    let before = old.design.source.as_ref().unwrap();
    assert_eq!(s.colors, before.colors);
    assert_eq!(r.surfaces, old.design.rig.as_ref().unwrap().surfaces);
    assert_eq!(s.vertices[..524], before.vertices[..524]);
    assert_eq!(s.triangles, before.triangles);
    for (p, w) in s.vertices[524..].iter().zip(&r.skin[524..]) {
        assert_eq!(w.dominant().unwrap().0, 1);
        let d = math::len(math::sub(*p, [0., 1.8, 0.]));
        assert!((0.46..0.53).contains(&d), "{d}");
    }
    let before = bp.clone();
    let invalid: Change = serde_json::from_value(json!({"op":"reshape","vertex":0,"fit":true})).unwrap();
    assert!(rig::apply(&mut bp, &invalid).is_err());
    assert_eq!(bp, before);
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
fn tiny_eyes_keep_their_outline_when_they_share_the_heads_joint() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([
            {"op":"new","shape":"ball"},
            {"op":"shape","shape":"ball","bone":"Root","center":[1.,0.55,0.],"size":0.045},
            {"op":"shape","shape":"ball","bone":"Root","center":[1.,0.55,0.02],"size":0.012}
        ]),
    );
    let outlines = |bp: &CreatureBlueprint| {
        let s = bp.design.source.as_ref().unwrap();
        let mut seen = vec![false; s.vertices.len()];
        let mut bounds = Vec::new();
        for i in 0..seen.len() {
            if seen[i] {
                continue;
            }
            let mask = rig::piece_mask(s, &[i]).unwrap();
            let mut lo = s.vertices[i];
            let mut hi = lo;
            for (index, inside) in mask.into_iter().enumerate() {
                if inside {
                    seen[index] = true;
                    lo = math::min3(lo, s.vertices[index]);
                    hi = math::max3(hi, s.vertices[index]);
                }
            }
            bounds.push((lo, hi));
        }
        bounds
    };
    let original = outlines(&bp);
    let n = bp.design.source.as_ref().unwrap().triangles.len();
    let mut repeat = bp.clone();
    for model in [&mut bp, &mut repeat] {
        apply(model, json!([{"op":"reduce","fraction":0.1}]));
        closed_shell(model, 6);
        assert_eq!(outlines(model), original);
        assert!(model.design.source.as_ref().unwrap().triangles.len() < n / 4);
    }
    assert_eq!(bp.digest(), repeat.digest());
}

#[test]
fn simplifying_keeps_the_reach_of_each_claw_in_rest_and_full_flex() {
    let mut bp = CreatureBlueprint::preset_blank();
    apply(
        &mut bp,
        json!([
            {"op":"new","shape":"box"},
            {"op":"add","name":"Claw","parent":"Root","position":[0.6,0.5,0],"radius":0},
            {"op":"shape","shape":"ball","bone":"Claw","center":[0.6,0.9,0],"size":0.15,"scale":[1.,3.,1.]},
            {"op":"flex","bone":"Claw","degrees":[0,0,38]}
        ]),
    );
    let extent = |bp: &CreatureBlueprint, grip| {
        let rig = bp.design.rig.as_ref().unwrap();
        let src = bp.design.source.as_ref().unwrap();
        let rest = rig.rest(src, SpineSdf::from_blueprint(bp).nodes());
        let pose = rig.palette(&rest, AnimationActivity::Idle, 0., grip);
        let mut bounds = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for (&p, w) in src.vertices.iter().zip(rig.skin.iter()) {
            if w.influence(1) > 0.999 {
                let p = pose[1].point(p);
                bounds = (math::min3(bounds.0, p), math::max3(bounds.1, p));
            }
        }
        assert!(bounds.0[1] < bounds.1[1]);
        bounds
    };
    let before = [0., 1.].map(|g| extent(&bp, g));
    let n = bp.design.source.as_ref().unwrap().triangles.len();
    apply(&mut bp, json!([{"op":"reduce","fraction":0.22}]));
    assert!(bp.design.source.as_ref().unwrap().triangles.len() < n / 2);
    assert_eq!(before, [0., 1.].map(|g| extent(&bp, g)));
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
