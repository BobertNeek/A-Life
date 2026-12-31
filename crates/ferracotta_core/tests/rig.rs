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
