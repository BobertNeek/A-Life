//! Joint and vertex numbers are local to a card. A child always keeps one
//! coherent topology. Only corresponding parts may exchange visual traits.
use super::*;
use crate::{BodyCore, CoatAppearance, CreatureBlueprint, SourceMesh};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inheritance {
    Single,
    Compatible,
    Shared { joints: usize },
    Distinct,
}

/// Describe what can cross at this age. The same correspondence is used to breed.
pub fn inheritance(a: &CreatureBlueprint, b: &CreatureBlueprint) -> Option<Inheritance> {
    match (&a.design.rig, &b.design.rig) {
        (None, None) => None,
        (Some(_), None) | (None, Some(_)) => Some(Inheritance::Single),
        (Some(l), Some(r)) => Some(pair(l, r, a.design.source.as_ref()?, b.design.source.as_ref()?).0),
    }
}

// The map points from the donor to its mate. Require the whole parent path,
// not just the final label. Two tips can have the same name on different limbs.
fn pair(l: &Rig, r: &Rig, ls: &SourceMesh, rs: &SourceMesh) -> (Inheritance, Vec<Option<usize>>) {
    let mut map = vec![None; l.bones.len()];
    if ls.rest != rs.rest || l.procedural != r.procedural {
        return (Inheritance::Distinct, map);
    }
    let Ok(order) = l.order() else { return (Inheritance::Distinct, map) };
    let names: HashMap<_, _> = r.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    for &i in &order {
        let b = &l.bones[i];
        let Some(&j) = names.get(b.name.as_str()) else { continue };
        // A bend has the same meaning only in a common rest frame.
        if b.axes != r.bones[j].axes {
            continue;
        }
        if match (b.parent, r.bones[j].parent) {
            (Some(p), Some(q)) => map[p as usize] == Some(q as usize),
            (None, None) => true,
            _ => false,
        } {
            map[i] = Some(j);
        }
    }
    if l.bones.len() == r.bones.len()
        && map.iter().all(Option::is_some)
        && ls.vertices.len() == rs.vertices.len()
        && ls.triangles == rs.triangles
    {
        return (Inheritance::Compatible, map);
    }
    // Different surfaces cannot safely exchange vertex IDs, weights or pivot
    // offsets. Only transfer bends along coincident branches, in bind space.
    for i in order {
        let Some(j) = map[i] else { continue };
        let b = &l.bones[i];
        if b.position != r.bones[j].position || b.parent.is_some_and(|p| map[p as usize].is_none()) {
            map[i] = None;
        }
    }
    let joints = map.iter().skip(1).flatten().count();
    (if joints == 0 { Inheritance::Distinct } else { Inheritance::Shared { joints } }, map)
}

fn pigment(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    std::array::from_fn(|i| lerp(a[i] as f32, b[i] as f32, t).round() as u8)
}

// A weld can reuse a vertex as the end cap, and a reduction renumbers the
// entire mesh. Match exact positions on the same joint. Skip duplicate points
// on either side, which may be unrelated paint seams.
fn shared_pigment(mesh: &mut SourceMesh, l: &Rig, rs: &SourceMesh, r: &Rig, map: &[Option<usize>], t: f32) {
    let key = |v: V, j: usize| (v.map(f32::to_bits), j);
    let mut points = HashMap::with_capacity(mesh.vertices.len());
    for (i, (&p, skin)) in mesh.vertices.iter().zip(l.skin.iter()).enumerate() {
        let Some(j) = skin.dominant().and_then(|(k, _)| map[k as usize]) else { continue };
        points.entry(key(p, j)).and_modify(|e| *e = None).or_insert(Some((i, None)));
    }
    for (i, (&p, skin)) in rs.vertices.iter().zip(r.skin.iter()).enumerate() {
        let Some((j, _)) = skin.dominant() else { continue };
        if let Some(entry) = points.get_mut(&key(p, j as usize)) {
            *entry = match *entry {
                Some((v, None)) => Some((v, Some(i))),
                _ => None,
            };
        }
    }
    for (i, other) in points.into_values().flatten() {
        if let Some(j) = other {
            mesh.colors[i] = pigment(mesh.colors[i], rs.colors[j], t);
        }
    }
}

pub(crate) fn inherit(
    a: &CreatureBlueprint,
    b: &CreatureBlueprint,
    seed: u64,
    core: BodyCore,
    coat: CoatAppearance,
    name: String,
) -> CreatureBlueprint {
    // The same donor across age forms, independent of modular part counts.
    let mut rng = SplitMix64::new(seed ^ 0xCA6E_5A17);
    let (donor, other) =
        if a.design.rig.is_none() || (b.design.rig.is_some() && rng.chance(0.5)) { (b, a) } else { (a, b) };
    let mut child = donor.clone();
    child.variants = None;
    child.name = name;
    child.coat = coat;
    let (Some(left), Some(right), Some(ls), Some(rs)) = (
        donor.design.rig.as_deref(),
        other.design.rig.as_deref(),
        donor.design.source.as_deref(),
        other.design.source.as_deref(),
    ) else {
        return child;
    };
    let (kind, map) = pair(left, right, ls, rs);
    if kind == Inheritance::Distinct {
        return child;
    }
    let t = 0.28 + 0.44 * rng.next_f32();
    let mesh = Arc::make_mut(child.design.source.as_mut().unwrap());
    let rig = Arc::make_mut(child.design.rig.as_mut().unwrap());
    for (i, other) in map.iter().enumerate() {
        if let Some(j) = *other {
            rig.bones[i].flex = lerp3(left.bones[i].flex, right.bones[j].flex, t);
        }
    }
    if matches!(kind, Inheritance::Shared { .. }) {
        shared_pigment(mesh, left, rs, right, &map, t);
        return child;
    }
    let mut inverse = vec![0; map.len()];
    for (i, j) in map.into_iter().enumerate() {
        let j = j.expect("complete correspondence");
        inverse[j] = i as u16;
        rig.bones[i].position = lerp3(left.bones[i].position, right.bones[j].position, t);
    }
    let skin = Arc::make_mut(&mut rig.skin);
    for (i, v) in mesh.vertices.iter_mut().enumerate() {
        *v = lerp3(*v, rs.vertices[i], t);
        mesh.colors[i] = pigment(ls.colors[i], rs.colors[i], t);
        let mut mate = right.skin[i];
        mate.joints = mate.joints.map(|j| inverse[j as usize]);
        skin[i] = left.skin[i].blend(&mate, t);
    }
    mesh.fit_contacts();
    if let (BodyCore::SdfSpine { nodes, .. }, BodyCore::SdfSpine { nodes: old, .. }) = (&core, &child.core) {
        if nodes.len() == old.len() {
            child.core = core;
        }
    }
    child
}
