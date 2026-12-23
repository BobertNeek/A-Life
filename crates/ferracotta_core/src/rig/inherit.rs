//! A rig is one visual trait. A joint number is meaningful only alongside
//! the exact skin and triangles it was painted on.
use super::*;
use crate::{BodyCore, CoatAppearance, CreatureBlueprint};
use std::sync::Arc;

pub(crate) fn inherit(
    a: &CreatureBlueprint,
    b: &CreatureBlueprint,
    seed: u64,
    core: BodyCore,
    coat: CoatAppearance,
    name: String,
) -> CreatureBlueprint {
    // The same donor across all age forms even if they have different numbers
    // of modular parts. A lone custom mesh remains editable in the offspring.
    let mut rng = SplitMix64::new(seed ^ 0xCA6E_5A17);
    let (donor, other) =
        if a.design.rig.is_none() || (b.design.rig.is_some() && rng.chance(0.5)) { (b, a) } else { (a, b) };
    let mut child = donor.clone();
    child.variants = None;
    child.name = name;
    child.coat = coat;
    if let (Some(left), Some(right), Some(ls), Some(rs)) = (
        donor.design.rig.as_deref(),
        other.design.rig.as_deref(),
        donor.design.source.as_deref(),
        other.design.source.as_deref(),
    ) {
        let compatible = ls.vertices.len() == rs.vertices.len()
            && ls.triangles == rs.triangles
            && ls.rest == rs.rest
            && left.bones.len() == right.bones.len()
            && left.bones.iter().zip(&right.bones).all(|(x, y)| x.name == y.name && x.parent == y.parent);
        if compatible {
            // A common blend amount across the surface avoids noisy or torn seams.
            let t = 0.28 + 0.44 * rng.next_f32();
            let mesh = Arc::make_mut(child.design.source.as_mut().unwrap());
            let rig = Arc::make_mut(child.design.rig.as_mut().unwrap());
            let skin = Arc::make_mut(&mut rig.skin);
            for (j, v) in mesh.vertices.iter_mut().enumerate() {
                *v = lerp3(*v, rs.vertices[j], t);
                mesh.colors[j] =
                    std::array::from_fn(|i| lerp(ls.colors[j][i] as f32, rs.colors[j][i] as f32, t).round() as u8);
                skin[j] = left.skin[j].blend(&right.skin[j], t);
            }
            for (x, y) in rig.bones.iter_mut().zip(&right.bones) {
                x.position = lerp3(x.position, y.position, t);
                x.flex = lerp3(x.flex, y.flex, t);
            }
            mesh.fit_contacts();
            // Live spine edits remain heritable too. Preserve the donor's
            // attachment anchors if crossover changed their segment count.
            if let (BodyCore::SdfSpine { nodes, .. }, BodyCore::SdfSpine { nodes: old, .. }) = (&core, &child.core) {
                if nodes.len() == old.len() {
                    child.core = core;
                }
            }
        }
    }
    child
}
