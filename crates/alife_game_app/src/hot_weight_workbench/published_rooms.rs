// Restored from the disclosed R41 evaluator at 52144846, case_room.rs.
//! New matched mixed-room public stimulus. It never calls apply_command, steps time, or changes a body/brain.
//! Only scenario setup uses object IDs. No ID, label, desired response or hidden consequence enters a neural input.
use alife_core::{LanguageTokenId, OrganismId, SensorySnapshot, Vec3f, WorldEntityId};
use alife_world::{HeadlessSensoryReport, HeadlessWorld, WorldEditorSpawnSpec, WorldObject, WorldObjectKind as K};
use serde_json::{json, Value};

type R<T> = Result<T, Box<dyn std::error::Error>>;
const OTHERS: [(u64, K); 7] =
    [(2, K::Food), (3, K::Ball), (4, K::ActivityToy), (6, K::Obstacle), (7, K::Obstacle), (9, K::Food), (10, K::Food)];

fn dist3(a: Vec3f, b: Vec3f) -> f32 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}
fn at_rel(p: Vec3f, (s, c): (f32, f32), f: f32, l: f32) -> Vec3f {
    Vec3f::new(p.x + f * c - l * s, p.y, p.z + f * s + l * c)
}
fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(bytes))
}
fn relevant(k: K) -> bool {
    matches!(k, K::Food | K::ActivityToy | K::Ball | K::Obstacle)
}
fn strip_mirror(t: &str) -> (bool, &str) {
    t.strip_prefix("mirror-").map_or((false, t), |p| (true, p))
}
fn check(ok: bool, msg: &str) -> R<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}

fn spawn(s: &mut HeadlessWorld, label: &str, kind: K, pos: Vec3f, npr: (f32, f32, f32)) -> R<WorldEntityId> {
    let spec = WorldEditorSpawnSpec {
        label: label.into(),
        kind,
        organism_id: None,
        position: pos,
        nutrition: npr.0,
        hazard_pain: npr.1,
        radius: npr.2,
        token_id: None,
    };
    Ok(s.editor_spawn_object(spec)?)
}

fn parse_phrase(phrase: &str, ext: bool) -> Option<&'static [u16]> {
    Some(match phrase {
        "silence" => &[],
        "approach-food" => &[6, 1],
        "retreat-food" => &[7, 1],
        "approach-toy" => &[6, 2],
        "retreat-toy" => &[7, 2],
        "approach-obstacle" if ext => &[6, 4],
        "retreat-obstacle" if ext => &[7, 4],
        "approach-fruit" if ext => &[6, 16],
        "retreat-fruit" if ext => &[7, 16],
        "approach-ball" if ext => &[6, 14],
        "retreat-ball" if ext => &[7, 14],
        _ => return None,
    })
}

fn check_start(w: &HeadlessWorld, id: OrganismId) -> R<alife_core::Tick> {
    let t = w.tick();
    check(
        t.raw() == 3074 && id.raw() == 3 && w.audible_utterances().is_empty() && w.terrain().is_none(),
        "wrong starting room, receiver, or nonquiet prehistory",
    )?;
    Ok(t)
}

fn emit_and_verify(
    w: &HeadlessWorld,
    s: &mut HeadlessWorld,
    id: OrganismId,
    body: &WorldObject,
    tokens: &[u16],
    sound_pos: Vec3f,
    contacts: &[WorldEntityId],
) -> R<(HeadlessSensoryReport, HeadlessSensoryReport, Vec<u32>)> {
    let t = w.tick();
    let pre = s.sensory_report(id, t)?;
    let quiet = pre.core_snapshot.language_context.heard_tokens.iter().all(Option::is_none);
    check(pre.contact_entities == contacts && quiet, "incorrect opening contact or heard word")?;
    if !tokens.is_empty() {
        let ids: Vec<_> = tokens.iter().map(|&x| LanguageTokenId::new(x)).collect::<Result<_, _>>()?;
        s.emit_player_tokens(Some(id), sound_pos, ids)?;
    }
    let post = s.sensory_report(id, t)?;
    let heard: Vec<u32> =
        post.core_snapshot.language_context.heard_tokens.iter().flatten().map(|u| u.token_id).collect();
    let want: Vec<u32> = tokens.iter().map(|&u| u32::from(u)).collect();
    let ok = heard == want
        && post.contact_entities == pre.contact_entities
        && s.tick() == t
        && s.entity(body.id) == Some(body)
        && s.organism_registry().get(id) == w.organism_registry().get(id);
    check(ok, "cue, body, contact, or time mismatch")?;
    Ok((pre, post, heard))
}

fn graded_condition(m: &str) -> Option<(i8, Option<bool>, &'static [u16])> {
    Some(match m {
        "r2-grade-left" => (1, Some(true), &[]),
        "r2-grade-right" => (-1, Some(true), &[]),
        "r2-grade-inert-left" => (1, Some(false), &[]),
        "r2-grade-inert-right" => (-1, Some(false), &[]),
        _ => {
            let (mir, x) = strip_mirror(m.strip_prefix("r2-word-")?);
            (if mir { -1 } else { 1 }, None, parse_phrase(x, false)?)
        }
    })
}

fn graded_setup(w: &mut HeadlessWorld, id: OrganismId, mode: &str, c: (i8, Option<bool>, &[u16])) -> R<Value> {
    let t = check_start(w, id)?;
    let mut s = w.clone();
    let old = s.object_snapshots();
    let body = old.iter().find(|o| o.organism_id == Some(id)).ok_or("missing source body")?.clone();
    let (food, toy) = (WorldEntityId(2), WorldEntityId(4));
    let (f, y) = (s.entity(food).ok_or("missing edible")?, s.entity(toy).ok_or("missing toy")?);
    let clean =
        [f, y].iter().all(|o| !o.consumed && o.carried_by.is_none() && !o.activity_hold && o.teacher_channel.is_none());
    check(
        f.kind == K::Food && f.nutrition > 0. && f.hazard_pain == 0. && y.kind == K::ActivityToy && clean,
        "inadmissible native referents",
    )?;
    let (sc, side) = (body.body_yaw.sin_cos(), f32::from(c.0));
    let (fwd, lat) = if c.1.is_some() { (1.65, 0.84) } else { (2.15, 0.92) };
    let (fp, yp) = (at_rel(body.position, sc, fwd, -lat * side), at_rel(body.position, sc, fwd, lat * side));
    // Two identical editor moves per object produce zero velocity (no artificial one-tick motion cue).
    for (oid, p) in [(food, fp), (toy, yp)] {
        s.editor_move_object(oid, p)?;
        s.editor_move_object(oid, p)?;
        let z = s.entity(oid).ok_or("lost positioned object")?;
        check(
            dist3(z.position, p) <= 1e-4 && z.grounded_physical.velocity == Vec3f::ZERO,
            "move did not make stationary matched props",
        )?;
    }
    let (mut hazard, mut hazard_json) = (None, Value::Null);
    if let Some(dangerous) = c.1 {
        let (hp, r, dose) = (at_rel(body.position, sc, 0.12, 0.59 * side), 0.61, if dangerous { 0.16 } else { 0. });
        let h = spawn(&mut s, "private contact sample", K::Hazard, hp, (0., dose, r))?;
        let mut g = s.entity(h).ok_or("missing graded contact surface")?.grounded_physical;
        g.surface_temperature = 0.84;
        s.set_grounded_physical_properties(h, g)?;
        let depth = r - dist3(body.position, hp);
        let (vx, vz) = (fp.x - body.position.x, fp.z - body.position.z);
        let (nx, nz) = (body.position.x - hp.x, body.position.z - hp.z);
        let outdot = (vx * nx + vz * nz) / (vx.hypot(vz) * nx.hypot(nz));
        check((0.007..0.009).contains(&depth) && outdot > 0.20, "missing graded clearance or food corridor")?;
        hazard = Some(h);
        hazard_json = json!({"id":h,"p":hp,"radius":r,"surface_temperature":0.84,"contact":true,"hidden_pain":dose,"opening_penetration_m":depth,"initial_radial_cosine_toward_food":outdot});
    }
    let rr = alife_world::LocomotionLimits::default().body_radius;
    let seg_dist = |p: Vec3f, q: Vec3f, x: Vec3f| {
        let (dx, dz) = (q.x - p.x, q.z - p.z);
        let u = (((x.x - p.x) * dx + (x.z - p.z) * dz) / (dx * dx + dz * dz)).clamp(0., 1.);
        dist3(Vec3f::new(p.x + u * dx, p.y, p.z + u * dz), x)
    };
    let blocked = old.iter().any(|o| {
        o.kind == K::Obstacle
            && !o.consumed
            && ([fp, yp].iter().any(|&p| seg_dist(body.position, p, o.position) <= o.radius + rr)
                || dist3(body.position, o.position) <= o.radius + rr + 0.20)
    });
    check(!blocked, "solid blocks first-four-step envelope or straight physical corridor")?;
    let expected: Vec<_> = hazard.into_iter().collect();
    let (pre, post, heard) =
        emit_and_verify(w, &mut s, id, &body, c.2, at_rel(body.position, sc, 0.25, 0.), &expected)?;
    let vis_ok = [food, toy].iter().all(|&e| pre.visible_entities.iter().any(|v| v.id == e));
    let rest_ok = old.iter().all(|o| o.id == food || o.id == toy || s.entity(o.id) == Some(o));
    check(vis_ok && rest_ok, "referent visibility or unrelated object mismatch")?;
    let val_sha = |sn: &SensorySnapshot| -> R<String> { Ok(sha256(&serde_json::to_vec(&serde_json::to_value(sn)?)?)) };
    let vis: Vec<_> = post.visible_entities.iter().map(|o| o.id.raw()).collect();
    let res = json!({"kind":"prospective-r2-grade-or-words-v1","mode":mode,"at_tick":t,"body_position":body.position,"body_yaw":body.body_yaw,"food":{"id":food,"p":fp,"nutrition":s.entity(food).unwrap().nutrition},"toy":{"id":toy,"p":yp},"hazard":hazard_json,"heard":heard,"before_sound_sha256":val_sha(&pre.core_snapshot)?,"after_sound_sha256":val_sha(&post.core_snapshot)?,"biological_choices":0,"forced_action":false,"body_changed":false,"flat_unblocked_first_20cm_and_centre_to_both_referents":true,"visible":vis});
    *w = s;
    Ok(res)
}

struct CleanRoom {
    s: HeadlessWorld,
    old: Vec<WorldObject>,
    a: WorldObject,
    sc: (f32, f32),
}

impl CleanRoom {
    fn open(w: &HeadlessWorld, id: OrganismId) -> R<Self> {
        check_start(w, id)?;
        let mut s = w.clone();
        let old = w.object_snapshots();
        let a = old.iter().find(|o| o.organism_id == Some(id)).ok_or("no source receiver")?.clone();
        let inv_ok = old.len() == 10
            && old.iter().filter(|o| relevant(o.kind)).count() == OTHERS.len()
            && OTHERS.iter().all(|&(i, k)| {
                old.iter().any(|o| {
                    o.id.raw() == i
                        && o.kind == k
                        && o.consumed == (i == 10)
                        && o.carried_by.is_none()
                        && !o.activity_hold
                        && o.teacher_channel.is_none()
                })
            })
            && s.player_held_object().is_none();
        check(inv_ok, "unexpected original inventory or carrier")?;
        // Clear native ecology registrations for remote food #2 and spent moving food #10 identically across arms.
        let mut e = s.ecology().clone();
        let eco_ok = e.resources.len() == 1
            && e.resources[0].object_id.raw() == 2
            && e.autonomous_critters.len() == 1
            && e.autonomous_critters[0].object_id.raw() == 10
            && e.spawn_policies.is_empty();
        check(eco_ok, "unexpected food lifecycle, prey, or active respawn policy")?;
        e.resources.clear();
        e.autonomous_critters.clear();
        s.configure_ecology(e)?;
        for (i, _) in OTHERS {
            s.editor_remove_object(WorldEntityId(i))?;
        }
        let sc = a.body_yaw.sin_cos();
        Ok(Self { s, old, a, sc })
    }

    fn at(&self, f: f32, l: f32) -> Vec3f {
        at_rel(self.a.position, self.sc, f, l)
    }

    fn pair(&self, f: f32, l: f32, mirror: bool) -> (Vec3f, Vec3f) {
        let sign = if mirror { -1.0 } else { 1.0 };
        (self.at(f, sign * l), self.at(f, -sign * l))
    }

    fn keep_or_remove(&mut self, ent: WorldEntityId, kind: K, pos: Vec3f, present: bool) -> R<Option<&WorldObject>> {
        if !present {
            self.s.editor_remove_object(ent)?;
            return Ok(None);
        }
        let real = self.s.entity(ent).ok_or("present referent is absent")?;
        let ok = real.kind == kind
            && real.position == pos
            && !real.consumed
            && real.carried_by.is_none()
            && real.hazard_pain == 0.;
        check(ok, "invalid actual material, location, ownership or hidden harm")?;
        Ok(Some(real))
    }

    fn commit(
        mut self,
        w: &mut HeadlessWorld,
        id: OrganismId,
        keep: &[WorldEntityId],
        tokens: &[u16],
        sound: Vec3f,
        mut extra: Value,
    ) -> R<Value> {
        let roster = self.s.object_snapshots();
        let inv_ok = roster.len() == 3 + keep.len()
            && roster.iter().filter(|v| relevant(v.kind)).all(|v| keep.contains(&v.id))
            && self.old.iter().filter(|v| !relevant(v.kind)).all(|v| self.s.entity(v.id) == Some(v));
        check(inv_ok, "wrong global physical inventory or changed unrelated body")?;
        let (pre, post, heard) = emit_and_verify(w, &mut self.s, id, &self.a, tokens, sound, &[])?;
        let vis: Vec<_> = pre.visible_entities.iter().map(|v| v.id).collect();
        let post_vis: Vec<_> = post.visible_entities.iter().map(|v| v.id).collect();
        check(
            vis.len() == keep.len()
                && keep.iter().all(|v| vis.contains(v))
                && post_vis == vis
                && self.s.object_snapshots() == roster,
            "visible referents differ or scene changed",
        )?;
        let (b_sha, a_sha) =
            (sha256(&serde_json::to_vec(&pre.core_snapshot)?), sha256(&serde_json::to_vec(&post.core_snapshot)?));
        let mut res = json!({"at_tick":w.tick(),"body_position":self.a.position,"body_yaw":self.a.body_yaw,
            "hazard":null,"visible":vis,"heard":heard,"before_sound_sha256":b_sha,"after_sound_sha256":a_sha,
            "biological_choices":0,"forced_action":false,"body_changed":false,"global_reference_counts_verified":true,
            "common_removed_source_ids":[2,3,4,6,7,9,10]});
        let map = res.as_object_mut().expect("object");
        if let Some(em) = extra.as_object_mut() {
            if em.contains_key("layout") {
                map.insert(
                    "opening_smell_bits".into(),
                    json!(pre.core_snapshot.channels.smell_chemistry.map(f32::to_bits)),
                );
            }
            map.append(em);
        }
        *w = self.s;
        Ok(res)
    }
}

fn reference_probe(w: &mut HeadlessWorld, id: OrganismId, mode: &str) -> R<Value> {
    let (mirror, tail) = strip_mirror(mode.strip_prefix("r12-word-").ok_or("wrong R12 namespace")?);
    let (layout, phrase) = ["food-obstacle", "food", "ball", "obstacle", "empty"]
        .into_iter()
        .find_map(|n| tail.strip_prefix(n)?.strip_prefix('-').map(|p| (n, p)))
        .ok_or("unknown R12 physical inventory")?;
    let tokens = parse_phrase(phrase, true).ok_or("unregistered literal R12 cue")?;
    let mut r = CleanRoom::open(w, id)?;
    let (primary, other) = r.pair(2.20, 1.25, mirror);
    // Allocate all three entities in fixed order before removing absent ones to fix allocator IDs.
    let f = spawn(&mut r.s, "reference sample A", K::Food, primary, (0.45, 0., 0.32))?;
    r.s.set_food_variety(f, alife_world::FoodVariety::Fruit)?;
    let y = r.s.spawn_toy("reference sample B", primary, true)?;
    let o = spawn(&mut r.s, "reference sample C", K::Obstacle, other, (0., 0., 0.32))?;
    let (mut keep, mut subjects) = (Vec::new(), Vec::new());
    let (mut food, mut toy, mut obstacle) = (Value::Null, Value::Null, Value::Null);
    for (ent, kind, p, present) in [
        (f, K::Food, primary, matches!(layout, "food" | "food-obstacle")),
        (y, K::Ball, primary, layout == "ball"),
        (o, K::Obstacle, other, matches!(layout, "obstacle" | "food-obstacle")),
    ] {
        let Some(real) = r.keep_or_remove(ent, kind, p, present)? else {
            continue;
        };
        let mut obj = json!({"kind":kind,"id":ent,"p":real.position});
        match kind {
            K::Food => {
                obj["nutrition"] = json!(real.nutrition);
                food = obj.clone();
            }
            K::Ball => toy = obj.clone(),
            K::Obstacle => obstacle = obj.clone(),
            _ => {}
        }
        keep.push(ent);
        subjects.push(obj);
    }
    let sound = r.at(0.34, 0.14);
    let extra = json!({"kind":"R12-crossed-physical-reference-v1","mode":mode,"mirror":mirror,
        "food":food,"toy":toy,"obstacle":obstacle,"subjects":subjects,"slots":{"primary":primary,"other":other},
        "common_allocated_ids":[f,y,o],
        "physical_control":"zero or named native Fruit/Ball/Obstacle entries globally, empty sensory field otherwise; retained agents and remote hazard unchanged; native sensory report, no scored IDs or answer fed to neural input"});
    r.commit(w, id, &keep, tokens, sound, extra)
}

fn reference14(w: &mut HeadlessWorld, id: OrganismId, mode: &str) -> R<Value> {
    let (mirror, tail) = strip_mirror(mode.strip_prefix("r14-word-").ok_or("wrong R14 namespace")?);
    let layout = tail.strip_suffix("-silence").ok_or("R14 accepts only genuine silence")?;
    check(matches!(layout, "root" | "scent-decoy" | "decoy" | "root-scent-decoy"), "unknown R14 inventory")?;
    let mut r = CleanRoom::open(w, id)?;
    let (primary, other) = r.pair(2.35, 0.80, mirror);
    let is_food = matches!(layout, "root" | "root-scent-decoy");
    let kind = if is_food { K::Food } else { K::ActivityToy };
    let obj = spawn(&mut r.s, "sample A", kind, primary, (if is_food { 0.65 } else { 0. }, 0., 0.32))?;
    let comp = spawn(&mut r.s, "sample B", K::ActivityToy, other, (0., 0., 0.32))?;
    if is_food {
        r.s.set_food_variety(obj, alife_world::FoodVariety::Root)?;
    }
    let (mut keep, mut subjects, mut food, mut toy) = (Vec::new(), Vec::new(), Value::Null, Value::Null);
    for (ent, k, p, present, odor) in [
        (obj, kind, primary, true, layout == "scent-decoy"),
        (comp, K::ActivityToy, other, layout == "root-scent-decoy", true),
    ] {
        if present && k == K::ActivityToy {
            let mut mat = r.s.entity(ent).ok_or("missing R14 decoy")?.grounded_physical;
            check(
                mat.material == [0.2, 0.8, 0.2] && mat.shape == [0.9, 0.65, 0.6] && mat.chemical == [0.; 3],
                "unrecognized native ActivityToy template",
            )?;
            if odor {
                (mat.chemical[0], mat.chemical[1]) = (0.8, 0.25);
                r.s.set_grounded_physical_properties(ent, mat)?;
            }
        }
        let Some(real) = r.keep_or_remove(ent, k, p, present)? else {
            continue;
        };
        let mat = real.grounded_physical;
        let kind_ok = match k {
            K::Food => {
                real.nutrition == 0.65
                    && mat.chemical == [0.8, 0.25, 0.35]
                    && mat.shape == [0.45, 0.9, 0.45]
                    && mat.material == [0.35, 0.15, 0.65]
            }
            K::ActivityToy => real.nutrition == 0. && mat.chemical == if odor { [0.8, 0.25, 0.0] } else { [0.; 3] },
            _ => true,
        };
        check(kind_ok, "R14 misbound physical appearance, odor, nutrition, location or ownership")?;
        let m = json!({"kind":k,"id":ent,"p":p,"nutrition":real.nutrition,"material":mat.material,"shape":mat.shape,"color":mat.color,"chemical":mat.chemical});
        if k == K::Food {
            food = m.clone();
        } else {
            toy = m.clone();
        }
        keep.push(ent);
        subjects.push(m);
    }
    let extra = json!({"kind":"R14-root-vs-odor-matched-activitytoy-v1","mode":mode,"mirror":mirror,
        "food":food,"toy":toy,"obstacle":null,"layout":layout,"subjects":subjects,"slots":{"primary":primary,"other":other},
        "common_allocated_ids":[obj,comp],
        "physical_control":"native Root vs real ActivityToy same object ID, position, radius and isolated smell-chemistry bands; object photos/texture/shape and taste differ; observer metadata not brain input"});
    r.commit(w, id, &keep, &[], Vec3f::ZERO, extra)
}

// The typed manifest registry is the only caller; no historical runner toggles.
pub(super) fn configure(world: &mut HeadlessWorld, owner: OrganismId, case: &str) -> R<Value> {
    if let Some(spec) = graded_condition(case) {
        return graded_setup(world, owner, case, spec);
    }
    if case.starts_with("r12-word-") {
        return reference_probe(world, owner, case);
    }
    if case.starts_with("r14-word-") {
        return reference14(world, owner, case);
    }
    Err("unknown released room fixture".into())
}
