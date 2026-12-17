//! Topology edits are atomic. A rejected drop must never strand a child on
//! a removed bone, discard a fingertip, or consume the user's undo history.
use super::*;
use creature_forge_core::blueprint::{
    MAX_ATTACHMENTS, MAX_LIMB_SEGMENTS, MAX_SPINE_NODES, MIN_NODE_RADIUS, MIN_SPINE_NODES,
};

type Change<T> = Result<T, &'static str>;

pub(super) fn mirror(anchor: &mut AttachmentAnchor) {
    match anchor {
        AttachmentAnchor::SdfSurface { radial_dir, .. } => radial_dir[0] *= -1.,
        AttachmentAnchor::Cage { offset, normal, .. } => {
            offset[0] *= -1.;
            normal[0] *= -1.;
        }
        AttachmentAnchor::BoneSocket { local_offset, .. } => local_offset[0] *= -1.,
        AttachmentAnchor::LimbJoint { parent_mirrored, .. } => *parent_mirrored = !*parent_mirrored,
    }
}

pub(super) fn commit<T>(
    bp: &mut CreatureBlueprintComponent,
    history: &mut StudioHistory,
    edit: impl FnOnce(&mut CreatureBlueprint) -> Change<T>,
) -> Change<T> {
    let mut next = bp.blueprint.clone();
    let result = edit(&mut next)?;
    next.validate().map_err(|_| "That edit exceeds the creature or imported mesh limits")?;
    if next != bp.blueprint {
        history.push(std::mem::replace(&mut bp.blueprint, next));
        bp.mark_dirty();
    }
    Ok(result)
}

pub(super) fn delete(bp: &mut CreatureBlueprint, id: u32) {
    bp.attachments.retain(|a| {
        a.id != id
            && !matches!(a.anchor,AttachmentAnchor::LimbJoint{parent_attachment_id,..} if parent_attachment_id==id)
    });
}

fn reflect_part(part: &mut ModularAttachment) {
    part.rotation_xyz[1] *= -1.;
    part.rotation_xyz[2] *= -1.;
    if let Some(limb) = &mut part.limb_chain {
        limb.pole_dir[0] *= -1.;
    } else {
        part.design.flipped = !part.design.flipped;
    }
}

/// Realize the two sides of a mirror pair as independently editable parts.
/// A single ornament belongs only to its original arm. A mirrored ornament
/// becomes two children, each on the matching side of the new assembly.
pub(super) fn unpair(bp: &mut CreatureBlueprint, id: u32, mirrored: bool) -> Change<u32> {
    let i = bp.attachments.iter().position(|a| a.id == id).ok_or("Select a pair")?;
    if bp.attachments[i].symmetry != SymmetryMode::BilateralX {
        return Err("Select a mirror pair");
    }
    if bp.attachments.len() >= MAX_ATTACHMENTS {
        return Err("Separating the pair would exceed 32 parts");
    }
    let next = bp.next_attachment_id();
    let mut right = bp.attachments[i].clone();
    right.id = next;
    right.symmetry = SymmetryMode::Single;
    bp.attachments[i].symmetry = SymmetryMode::Single;
    if let AttachmentAnchor::LimbJoint { parent_attachment_id, parent_mirrored, radial_dir, .. } = &mut right.anchor {
        let pair =
            bp.attachments.iter().any(|p| p.id == *parent_attachment_id && p.symmetry == SymmetryMode::BilateralX);
        if let AttachmentAnchor::LimbJoint { parent_mirrored, .. } = &mut bp.attachments[i].anchor {
            *parent_mirrored = false;
        }
        *parent_mirrored = pair;
        if !pair {
            radial_dir[0] *= -1.;
            reflect_part(&mut right);
        }
    } else {
        mirror(&mut right.anchor);
        reflect_part(&mut right);
    }
    bp.attachments.push(right);
    let count = bp.attachments.len();
    for idx in 0..count {
        let mut child = bp.attachments[idx].clone();
        let AttachmentAnchor::LimbJoint { parent_attachment_id, parent_mirrored, radial_dir, .. } = &mut child.anchor
        else {
            continue;
        };
        if *parent_attachment_id != id {
            continue;
        }
        let paired = child.symmetry != SymmetryMode::Single;
        if !paired && !*parent_mirrored {
            continue;
        }
        *parent_attachment_id = next;
        *parent_mirrored = false;
        radial_dir[0] *= -1.;
        reflect_part(&mut child);
        child.symmetry = SymmetryMode::Single;
        if paired {
            if bp.attachments.len() >= MAX_ATTACHMENTS {
                return Err("Separating the ornaments would exceed 32 parts");
            }
            bp.attachments[idx].symmetry = SymmetryMode::Single;
            if let AttachmentAnchor::LimbJoint { parent_mirrored, .. } = &mut bp.attachments[idx].anchor {
                *parent_mirrored = false;
            }
            child.id = bp.next_attachment_id();
            bp.attachments.push(child);
        } else {
            bp.attachments[idx] = child;
        }
    }
    Ok(if mirrored { next } else { id })
}

/// Duplicate the assembly including mounted ornaments. Leave it on the same
/// socket for Alt-drag so a quick click cannot cause a jump.
pub(super) fn duplicate(bp: &mut CreatureBlueprint, id: u32, nudge: bool) -> Change<u32> {
    let mut copy = bp.attachments.iter().find(|a| a.id == id).cloned().ok_or("Select a part to duplicate")?;
    let extras: Vec<_> = bp
        .attachments
        .iter()
        .filter(|a| matches!(a.anchor,AttachmentAnchor::LimbJoint{parent_attachment_id,..} if parent_attachment_id==id))
        .cloned()
        .collect();
    if bp.attachments.len() + 1 + extras.len() > MAX_ATTACHMENTS {
        return Err("The copy would exceed 32 parts");
    }
    if nudge {
        match &mut copy.anchor {
            AttachmentAnchor::SdfSurface { t, .. } | AttachmentAnchor::LimbJoint { t, .. } => {
                *t += if *t > 0.80 { -0.19 } else { 0.19 }
            }
            AttachmentAnchor::BoneSocket { local_offset, .. } => local_offset[1] += 0.06,
            AttachmentAnchor::Cage { offset, .. } => offset[1] += 0.32,
        }
    }
    let new_id = bp.next_attachment_id();
    copy.id = new_id;
    bp.attachments.push(copy);
    for mut child in extras {
        child.id = bp.next_attachment_id();
        if let AttachmentAnchor::LimbJoint { parent_attachment_id, .. } = &mut child.anchor {
            *parent_attachment_id = new_id;
        }
        bp.attachments.push(child);
    }
    Ok(new_id)
}

#[derive(Clone, Copy)]
pub(super) struct Section {
    pub id: u32,
    pub index: usize,
    pub start: Vec2,
}
/// Control-drag a joint to transplant the distal section to a different
/// chain or a new shoulder. A tip drag transfers just the end effector.
pub(super) fn transplant(bp: &mut CreatureBlueprint, section: Section, drop: AttachmentAnchor) -> Change<u32> {
    let Section { id, index, .. } = section;
    let mut part = bp.attachments.iter().find(|a| a.id == id).cloned().ok_or("Select a limb")?;
    let chain = part.limb_chain.as_mut().ok_or("Select a limb joint")?;
    if index > chain.segments.len() {
        return Err("This limb changed during the drag");
    }
    chain.segments.drain(..index);
    let old_tip = chain.end_effector;
    let (new_id, offset) = if let AttachmentAnchor::LimbJoint { parent_attachment_id: other, .. } = drop {
        if id == other {
            return Err("Drop onto another limb or the body");
        }
        let dest = bp
            .attachments
            .iter_mut()
            .find(|a| a.id == other)
            .and_then(|a| a.limb_chain.as_mut())
            .ok_or("Choose a limb")?;
        let offset = dest.segments.len();
        if offset + chain.segments.len() > MAX_LIMB_SEGMENTS {
            return Err("A limb can have up to four segments");
        }
        dest.segments.append(&mut chain.segments);
        dest.end_effector = old_tip;
        (other, offset)
    } else {
        if chain.segments.is_empty() {
            return Err("Drop a hand or foot on another limb");
        }
        if index == 0 {
            bp.attachments.iter_mut().find(|a| a.id == id).unwrap().anchor = drop;
            return Ok(id);
        }
        if bp.attachments.len() >= MAX_ATTACHMENTS {
            return Err("This split would exceed 32 parts");
        }
        let new_id = bp.next_attachment_id();
        part.anchor = drop;
        part.id = new_id;
        bp.attachments.push(part);
        (new_id, 0)
    };
    for child in &mut bp.attachments {
        if let AttachmentAnchor::LimbJoint { parent_attachment_id, segment_index, .. } = &mut child.anchor {
            if *parent_attachment_id == id && usize::from(*segment_index) >= index {
                *parent_attachment_id = new_id;
                *segment_index = (offset + usize::from(*segment_index) - index) as u8;
            }
        }
    }
    if index == 0 {
        bp.attachments.retain(|a| a.id != id);
    } else if let Some(chain) = bp.attachments.iter_mut().find(|a| a.id == id).and_then(|a| a.limb_chain.as_mut()) {
        chain.segments.truncate(index);
        chain.end_effector = EndEffectorKind::Tip;
    }
    Ok(new_id)
}

/// Map coordinate on the pre-edit polyline to the post-edit polyline.
/// Inserting a point between two existing points should not move the eyes.
fn remap(x: f32, index: usize, adding: bool) -> f32 {
    let k = index as f32;
    if adding {
        if index == 0 || x >= k {
            x + 1.
        } else if x >= k - 1. {
            2. * x - k + 1.
        } else {
            x
        }
    } else if index == 0 {
        (x - 1.).max(0.)
    } else if x >= k + 1. {
        x - 1.
    } else if x >= k - 1. {
        (x + k - 1.) * 0.5
    } else {
        x
    }
}

pub(super) fn spine(bp: &mut CreatureBlueprint, idx: Option<usize>, adding: bool, front: bool) -> Change<usize> {
    let BodyCore::SdfSpine { nodes, .. } = &mut bp.core else { return Err("This base has no editable spine") };
    let n = nodes.len();
    let idx = idx.unwrap_or(n - 1).min(n - 1);
    let k = if adding && !front {
        idx + 1
    } else if front {
        0
    } else {
        idx
    };
    if adding {
        if n >= MAX_SPINE_NODES {
            return Err("The spine has reached its twelve joint limit");
        }
        let new_node = if k > 0 && k < n {
            let [a, b] = [nodes[k - 1], nodes[k]];
            SpineNode {
                position: math::lerp3(a.position, b.position, 0.5),
                radius: (a.radius + b.radius) * 0.5,
                stretch: math::lerp3(a.stretch, b.stretch, 0.5),
                roll_rad: (a.roll_rad + b.roll_rad) * 0.5,
            }
        } else {
            let (last, prev) = if front { (nodes[0], nodes[1]) } else { (nodes[n - 1], nodes[n - 2]) };
            let dir =
                math::normalize_or(math::sub(last.position, prev.position), [0., 0., if front { 1. } else { -1. }]);
            let position = math::add(last.position, math::scale(dir, 0.17)).map(|v| v.clamp(-4., 4.));
            SpineNode { position, radius: (last.radius * 0.92).max(MIN_NODE_RADIUS), ..last }
        };
        nodes.insert(k, new_node);
    } else {
        if n <= MIN_SPINE_NODES {
            return Err("Keep at least two spine joints");
        }
        nodes.remove(k);
    }
    let last = nodes.len() - 1;
    let map = |x: f32| {
        if adding && k == n {
            x
        } else if !adding && k + 1 == n {
            x.min(last as f32)
        } else {
            remap(x, k, adding).clamp(0., last as f32)
        }
    };
    for part in &mut bp.attachments {
        match &mut part.anchor {
            AttachmentAnchor::SdfSurface { spine_segment, t, .. } => {
                let x = map(*spine_segment as f32 + *t);
                *spine_segment = (x.floor() as usize).min(last - 1) as u8;
                *t = x - (*spine_segment as f32);
            }
            AttachmentAnchor::Cage { u, .. } => *u = map(*u * (n - 1) as f32) / last as f32,
            _ => {}
        }
    }
    Ok(k.min(last))
}

pub(super) fn place(
    bp: &mut CreatureBlueprint,
    desc: &creature_forge_core::PartDescriptor,
    anchor: AttachmentAnchor,
    symmetry: SymmetryMode,
) -> Change<u32> {
    if let AttachmentAnchor::LimbJoint { parent_attachment_id, segment_index, t, .. } = &anchor {
        let chain = bp
            .attachments
            .iter_mut()
            .find(|a| a.id == *parent_attachment_id)
            .and_then(|a| a.limb_chain.as_mut())
            .ok_or("Select a different limb")?;
        // End pieces replace the current tip. The remainder of the limb and
        // its attached ornaments survive the swap.
        if *segment_index as usize + 1 == chain.segments.len() && *t >= 0.52 {
            if let Some(tip) = tip_for(desc) {
                chain.end_effector = tip;
                return Ok(*parent_attachment_id);
            }
        }
        if desc.default_limb_chain.is_some() {
            return Err("Drop an arm at the wrist or on the torso");
        }
    }
    if bp.attachments.len() >= MAX_ATTACHMENTS {
        return Err("This creature already has 32 parts");
    }
    let id = bp.next_attachment_id();
    bp.attachments.push(ModularAttachment {
        design: default(),
        id,
        part_id: desc.id.clone(),
        role: desc.default_role,
        anchor,
        symmetry,
        scale: desc.default_scale,
        rotation_xyz: [0.; 3],
        limb_chain: desc.default_limb_chain.clone(),
    });
    Ok(id)
}
pub(super) fn tip_for(desc: &creature_forge_core::PartDescriptor) -> Option<EndEffectorKind> {
    use EndEffectorKind::*;
    Some(match desc.id.as_str() {
        "foot-paw" => Paw,
        "foot-hoof" => Hoof,
        "foot-talon" => Talon,
        "foot-webbed" => Webbed,
        "foot-pad" => Pad,
        "foot-flipper" => Flipper,
        _ if desc.default_role == creature_forge_core::PartRole::ManipulatorLimb => {
            desc.default_limb_chain.as_ref()?.end_effector
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mount(id: u32, index: u8) -> AttachmentAnchor {
        AttachmentAnchor::LimbJoint {
            parent_attachment_id: id,
            segment_index: index,
            t: 1.,
            radial_dir: [1., 0., 0.],
            parent_mirrored: false,
        }
    }
    #[test]
    fn split_transfer_and_duplicate_keep_children_valid() {
        let mut bp = CreatureBlueprint::preset_biped();
        let mut horn = bp.attachments[0].clone();
        horn.id = bp.next_attachment_id();
        horn.anchor = mount(4, 1);
        let horn_id = horn.id;
        bp.attachments.push(horn);
        let start = Vec2::ZERO;
        let original = bp.attachments.len();
        let new = transplant(
            &mut bp,
            Section { id: 4, index: 1, start },
            AttachmentAnchor::SdfSurface { spine_segment: 0, t: 0.7, radial_dir: [1., 0., 0.], embed_depth: 0.02 },
        )
        .unwrap();
        bp.validate().unwrap();
        assert_eq!(bp.attachments.iter().find(|a| a.id == horn_id).unwrap().anchor, mount(new, 0));
        assert_eq!(transplant(&mut bp, Section { id: new, index: 0, start }, mount(4, 0)), Ok(4));
        assert_eq!(bp.attachments.iter().find(|a| a.id == horn_id).unwrap().anchor, mount(4, 1));
        bp.validate().unwrap();
        let copy = duplicate(&mut bp, 4, true).unwrap();
        assert_eq!(bp.attachments.len(), original + 2);
        delete(&mut bp, 4);
        bp.validate().unwrap();
        assert_eq!(bp.attachments.len(), original);
        assert!(bp.attachments.iter().any(|a| a.anchor == mount(copy, 1)));
    }
    #[test]
    fn inserting_and_removing_an_interior_joint_preserves_sockets() {
        let mut bp = CreatureBlueprint::preset_biped();
        let before = bp.clone();
        let k = spine(&mut bp, Some(1), true, false).unwrap();
        bp.validate().unwrap();
        spine(&mut bp, Some(k), false, false).unwrap();
        bp.validate().unwrap();
        for (a, b) in bp.attachments.iter().zip(before.attachments) {
            if let (
                AttachmentAnchor::SdfSurface { spine_segment: i, t: x, .. },
                AttachmentAnchor::SdfSurface { spine_segment: j, t: y, .. },
            ) = (&a.anchor, b.anchor)
            {
                assert!((*i as f32 + x - j as f32 - y).abs() < 0.00001)
            }
        }
    }
    #[test]
    fn replacing_a_tip_does_not_stack_two_feet() {
        let mut bp = CreatureBlueprint::preset_biped();
        let count = bp.attachments.len();
        let catalog = creature_forge_core::PartCatalog::starter_library();
        for (i, id) in
            ["foot-paw", "foot-hoof", "foot-talon", "foot-webbed", "foot-pad", "foot-flipper"].into_iter().enumerate()
        {
            let d = catalog.get(id).unwrap();
            assert_eq!(place(&mut bp, d, mount(5, 1), SymmetryMode::BilateralX), Ok(5));
            assert_eq!(bp.attachments.len(), count);
            assert_eq!(
                bp.attachments.iter().find(|a| a.id == 5).unwrap().limb_chain.as_ref().unwrap().end_effector,
                tip_for(d).unwrap(),
                "{i}"
            );
            bp.validate().unwrap();
        }
    }
}
