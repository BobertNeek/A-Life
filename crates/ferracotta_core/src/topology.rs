//! Shared topology operations for interactive and scripted edits.
//! Apply to a working copy and validate before committing the document.
use crate::blueprint::{MAX_ATTACHMENTS, MAX_LIMB_SEGMENTS, MAX_SPINE_NODES, MIN_NODE_RADIUS, MIN_SPINE_NODES};
use crate::{
    math, AttachmentAnchor, BodyCore, CreatureBlueprint, EndEffectorKind, ModularAttachment, SpineNode, SymmetryMode,
};

pub type Change<T> = Result<T, &'static str>;

pub fn mirror(anchor: &mut AttachmentAnchor) {
    match anchor {
        AttachmentAnchor::SdfSurface { radial_dir, .. } => radial_dir[0] *= -1.,
        AttachmentAnchor::Cage { offset, normal, .. } => {
            offset[0] *= -1.;
            normal[0] *= -1.;
        }
        AttachmentAnchor::BoneSocket { local_offset, .. } => local_offset[0] *= -1.,
        AttachmentAnchor::LimbJoint { parent_mirrored, .. } => *parent_mirrored = !*parent_mirrored,
        AttachmentAnchor::PartSurface { local_offset, local_normal, .. } => {
            local_offset[0] *= -1.;
            local_normal[0] *= -1.;
        }
    }
}

/// Mirror an anchor taking its parent attachment's bilateral symmetry into account.
pub fn mirror_in(bp: &CreatureBlueprint, anchor: &mut AttachmentAnchor) {
    if let AttachmentAnchor::PartSurface { parent_attachment_id, parent_mirrored, local_offset, local_normal, .. } =
        anchor
    {
        if bp.attachments.iter().any(|p| p.id == *parent_attachment_id && p.symmetry == SymmetryMode::BilateralX) {
            *parent_mirrored = !*parent_mirrored;
        } else {
            local_offset[0] *= -1.;
            local_normal[0] *= -1.;
        }
    } else {
        mirror(anchor);
    }
}

pub fn delete(bp: &mut CreatureBlueprint, id: u32) {
    bp.attachments.retain(|a| a.id != id);
    loop {
        let before = bp.attachments.len();
        let valid: std::collections::BTreeSet<u32> = bp.attachments.iter().map(|a| a.id).collect();
        bp.attachments.retain(|a| CreatureBlueprint::attachment_parent_id(a).is_none_or(|pid| valid.contains(&pid)));
        if bp.attachments.len() == before {
            for layer in 0..4 {
                bp.design.layer_mut(layer).retain(|s| s.target.is_none_or(|(owner, _)| valid.contains(&owner)));
            }
            break;
        }
    }
}

fn reflect_part(part: &mut ModularAttachment) {
    if let Some(tip) = &mut part.design.tip_transform {
        tip.yaw *= -1.;
    }
    part.rotation_xyz[1] *= -1.;
    part.rotation_xyz[2] *= -1.;
    if let Some(limb) = &mut part.limb_chain {
        limb.pole_dir[0] *= -1.;
        for direction in &mut part.design.joint_directions {
            direction[0] *= -1.;
        }
    } else {
        part.design.flipped = !part.design.flipped;
    }
}

/// Realize the two sides of a mirror pair as independently editable parts.
/// A single ornament belongs only to its original arm. A mirrored ornament
/// becomes two children, each on the matching side of the new assembly.
pub fn unpair(bp: &mut CreatureBlueprint, id: u32, mirrored: bool) -> Change<u32> {
    let i = bp.attachments.iter().position(|a| a.id == id).ok_or("Select a pair")?;
    if bp.attachments[i].symmetry != SymmetryMode::BilateralX {
        return Err("Select a mirror pair");
    }
    // A single-sided child ends the split. Its own descendants stay together.
    // Count the entire paired subtree before changing any IDs.
    let mut split = vec![id];
    let mut cursor = 0;
    while cursor < split.len() {
        let parent = split[cursor];
        for a in &bp.attachments {
            if CreatureBlueprint::attachment_parent_id(a) == Some(parent) && a.symmetry != SymmetryMode::Single {
                if split.contains(&a.id) {
                    return Err("Invalid attachment cycle");
                }
                split.push(a.id);
            }
        }
        cursor += 1;
    }
    if bp.attachments.len() + split.len() > MAX_ATTACHMENTS {
        return Err(if split.len() > 1 {
            "Separating the ornaments would exceed 32 parts"
        } else {
            "Separating the pair would exceed 32 parts"
        });
    }
    let original_count = bp.attachments.len();
    let next = bp.next_attachment_id();
    let mut right = bp.attachments[i].clone();
    right.id = next;
    right.symmetry = SymmetryMode::Single;
    bp.attachments[i].symmetry = SymmetryMode::Single;
    if let AttachmentAnchor::LimbJoint { parent_attachment_id, parent_mirrored, radial_dir, .. } = &mut right.anchor {
        let pair = bp.attachments.iter().any(|p| p.id == *parent_attachment_id && bp.resolved_instance_count(p) == 2);
        if let AttachmentAnchor::LimbJoint { parent_mirrored, .. } = &mut bp.attachments[i].anchor {
            *parent_mirrored = false;
        }
        *parent_mirrored = pair;
        if !pair {
            radial_dir[0] *= -1.;
            reflect_part(&mut right);
        }
    } else if let AttachmentAnchor::PartSurface {
        parent_attachment_id,
        parent_mirrored,
        local_offset,
        local_normal,
        ..
    } = &mut right.anchor
    {
        let pair = bp.attachments.iter().any(|p| p.id == *parent_attachment_id && bp.resolved_instance_count(p) == 2);
        if let AttachmentAnchor::PartSurface { parent_mirrored, .. } = &mut bp.attachments[i].anchor {
            *parent_mirrored = false;
        }
        *parent_mirrored = pair;
        if !pair {
            local_offset[0] *= -1.;
            local_normal[0] *= -1.;
            reflect_part(&mut right);
        }
    } else {
        mirror(&mut right.anchor);
        reflect_part(&mut right);
    }
    bp.attachments.push(right);
    let mut copies = std::collections::BTreeMap::from([(id, next)]);
    for parent in split {
        let other = copies[&parent];
        for idx in 0..original_count {
            if CreatureBlueprint::attachment_parent_id(&bp.attachments[idx]) != Some(parent) {
                continue;
            }
            let mut child = bp.attachments[idx].clone();
            let paired = child.symmetry != SymmetryMode::Single;
            let (pid, side) = match &mut child.anchor {
                AttachmentAnchor::LimbJoint { parent_attachment_id, parent_mirrored, radial_dir, .. } => {
                    radial_dir[0] *= -1.;
                    (parent_attachment_id, parent_mirrored)
                }
                AttachmentAnchor::PartSurface {
                    parent_attachment_id,
                    parent_mirrored,
                    local_offset,
                    local_normal,
                    ..
                } => {
                    local_offset[0] *= -1.;
                    local_normal[0] *= -1.;
                    (parent_attachment_id, parent_mirrored)
                }
                _ => unreachable!(),
            };
            if !paired && !*side {
                continue;
            }
            *pid = other;
            *side = false;
            reflect_part(&mut child);
            if paired {
                bp.attachments[idx].symmetry = SymmetryMode::Single;
                match &mut bp.attachments[idx].anchor {
                    AttachmentAnchor::LimbJoint { parent_mirrored, .. }
                    | AttachmentAnchor::PartSurface { parent_mirrored, .. } => *parent_mirrored = false,
                    _ => unreachable!(),
                }
                let new_id = bp.next_attachment_id();
                copies.insert(child.id, new_id);
                child.symmetry = SymmetryMode::Single;
                child.id = new_id;
                bp.attachments.push(child);
            } else {
                bp.attachments[idx] = child;
            }
        }
    }
    Ok(if mirrored { next } else { id })
}

/// Duplicate the assembly including mounted ornaments. Leave it on the same
/// socket for Alt-drag so a quick click cannot cause a jump.
pub fn duplicate(bp: &mut CreatureBlueprint, id: u32, nudge: bool) -> Change<u32> {
    let mut copy = bp.attachments.iter().find(|a| a.id == id).cloned().ok_or("Select a part to duplicate")?;
    bp.design.detach(&mut copy)?;
    // Collect all LimbJoint and PartSurface descendants in topological order (parents before children).
    let mut extras = Vec::new();
    let mut frontier = vec![id];
    let mut seen = std::collections::BTreeSet::from([id]);
    while let Some(pid) = frontier.pop() {
        for att in &bp.attachments {
            if CreatureBlueprint::attachment_parent_id(att) == Some(pid) && seen.insert(att.id) {
                extras.push(att.clone());
                frontier.push(att.id);
            }
        }
    }
    if bp.attachments.len() + 1 + extras.len() > MAX_ATTACHMENTS {
        return Err("The copy would exceed 32 parts");
    }
    if nudge {
        match &mut copy.anchor {
            AttachmentAnchor::SdfSurface { t, .. } | AttachmentAnchor::LimbJoint { t, .. } => {
                *t += if *t > 0.80 { -0.19 } else { 0.19 }
            }
            AttachmentAnchor::BoneSocket { local_offset, .. } => {
                local_offset[1] = (local_offset[1] + 0.06)
                    .clamp(-crate::blueprint::MAX_COORD_EXTENT, crate::blueprint::MAX_COORD_EXTENT);
            }
            AttachmentAnchor::PartSurface { local_offset, .. } => {
                local_offset[1] = (local_offset[1] + 0.04)
                    .clamp(-crate::blueprint::MAX_COORD_EXTENT, crate::blueprint::MAX_COORD_EXTENT);
            }
            AttachmentAnchor::Cage { offset, .. } => {
                offset[1] = (offset[1] + 0.32).clamp(-256.0, 256.0);
            }
        }
    }
    let new_id = bp.next_attachment_id();
    let mut old_to_new = std::collections::BTreeMap::from([(id, new_id)]);
    copy.id = new_id;
    bp.attachments.push(copy);
    for mut child in extras {
        let old_child_id = child.id;
        let child_new_id = bp.next_attachment_id();
        child.id = child_new_id;
        old_to_new.insert(old_child_id, child_new_id);
        match &mut child.anchor {
            AttachmentAnchor::LimbJoint { parent_attachment_id, .. }
            | AttachmentAnchor::PartSurface { parent_attachment_id, .. } => {
                if let Some(&mapped) = old_to_new.get(parent_attachment_id) {
                    *parent_attachment_id = mapped;
                }
            }
            _ => {}
        }
        bp.attachments.push(child);
    }
    Ok(new_id)
}

/// Control-drag a joint to transplant the distal section to a different
/// chain or a new shoulder. A tip drag transfers just the end effector.
pub fn transplant(bp: &mut CreatureBlueprint, id: u32, index: usize, drop: AttachmentAnchor) -> Change<u32> {
    let mut part = bp.attachments.iter().find(|a| a.id == id).cloned().ok_or("Select a limb")?;
    let chain = part.limb_chain.as_mut().ok_or("Select a limb joint")?;
    if index > chain.segments.len() {
        return Err("This limb changed during the drag");
    }
    chain.segments.drain(..index);
    if !part.design.joint_directions.is_empty() {
        part.design.joint_directions.drain(..index);
    }
    let old_tip = chain.end_effector;
    let (new_id, offset) = if let AttachmentAnchor::LimbJoint { parent_attachment_id: other, .. } = drop {
        if id == other {
            return Err("Drop onto another limb or the body");
        }
        let slot = bp.attachments.iter().position(|a| a.id == other).ok_or("Choose a limb")?;
        let target = &bp.attachments[slot];
        let offset = target.limb_chain.as_ref().ok_or("Choose a limb")?.segments.len();
        if offset + chain.segments.len() > MAX_LIMB_SEGMENTS {
            return Err("A limb can have up to four segments");
        }
        // A posed elbow must stay put when a procedural forearm is attached
        // (and vice versa). Convert both spans to the receiving socket's axes.
        // Two untouched limbs keep their usual procedural animation.
        if !chain.segments.is_empty()
            && (!target.design.joint_directions.is_empty() || !part.design.joint_directions.is_empty())
        {
            let pose = crate::solve_creature_pose(bp, crate::AnimationActivity::Idle, 0., 0., 0.);
            let joints = |key| {
                pose.limbs
                    .iter()
                    .find(|l| l.attachment_id == key && !l.mirrored)
                    .map(|l| l.joints.as_slice())
                    .ok_or("Cannot pose this joint")
            };
            let [x, y, z, w] = math::quat_from_euler_xyz(target.rotation_xyz);
            let dirs: Vec<_> = joints(other)?
                .windows(2)
                .chain(joints(id)?.windows(2).skip(index))
                .map(|p| math::normalize_or(math::quat_rotate([-x, -y, -z, w], math::sub(p[1], p[0])), [0., -1., 0.]))
                .collect();
            if dirs.len() != offset + chain.segments.len() {
                return Err("This limb changed during the drag");
            }
            bp.attachments[slot].design.joint_directions = dirs;
        }
        let target = &mut bp.attachments[slot];
        let dest = target.limb_chain.as_mut().ok_or("Choose a limb")?;
        dest.segments.append(&mut chain.segments);
        let tip_id = part.design.tip_profile.as_ref().unwrap_or(&part.part_id);
        target.design.tip_profile = (target.part_id != *tip_id).then(|| tip_id.clone());
        target.design.tip_transform = part.design.tip_transform;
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
    } else if let Some(source) = bp.attachments.iter_mut().find(|a| a.id == id) {
        source.design.joint_directions.truncate(index);
        source.design.tip_profile = None;
        source.design.tip_transform = None;
        let chain = source.limb_chain.as_mut().ok_or("Choose a limb")?;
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

pub fn spine(bp: &mut CreatureBlueprint, idx: Option<usize>, adding: bool, front: bool) -> Change<usize> {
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

pub fn place(
    bp: &mut CreatureBlueprint,
    desc: &crate::PartDescriptor,
    recipe: Option<&ModularAttachment>,
    anchor: AttachmentAnchor,
    symmetry: SymmetryMode,
) -> Change<u32> {
    if let AttachmentAnchor::LimbJoint { parent_attachment_id, segment_index, t, parent_mirrored, .. } = &anchor {
        let parent = bp.attachments.iter().find(|a| a.id == *parent_attachment_id).ok_or("Choose a limb")?;
        let chain = parent.limb_chain.as_ref().ok_or("Select a different limb")?;
        // End pieces replace the current tip. The remainder of the limb and
        // its attached ornaments survive the swap.
        if *segment_index as usize + 1 == chain.segments.len() && *t >= 0.52 {
            if let Some(tip) = tip_for(desc) {
                let id = if symmetry == SymmetryMode::Single && parent.symmetry == SymmetryMode::BilateralX {
                    unpair(bp, *parent_attachment_id, *parent_mirrored)?
                } else {
                    *parent_attachment_id
                };
                let target = bp.attachments.iter_mut().find(|a| a.id == id).ok_or("Select a limb")?;
                let profile = recipe.map_or(&desc.id, |a| a.design.tip_profile.as_ref().unwrap_or(&a.part_id));
                target.design.tip_profile = (target.part_id != *profile).then(|| profile.clone());
                target.design.tip_transform = recipe.and_then(|a| a.design.tip_transform);
                target.limb_chain.as_mut().ok_or("Select a limb")?.end_effector = tip;
                return Ok(id);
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
        design: recipe.map_or_else(Default::default, |a| a.design.clone()),
        id,
        part_id: desc.id.clone(),
        role: desc.default_role,
        anchor,
        symmetry,
        scale: desc.default_scale,
        rotation_xyz: recipe.map_or([0.; 3], |a| a.rotation_xyz),
        limb_chain: desc.default_limb_chain.clone(),
    });
    Ok(id)
}
pub fn tip_for(desc: &crate::PartDescriptor) -> Option<EndEffectorKind> {
    use EndEffectorKind::*;
    Some(match desc.id.as_str() {
        "foot-paw" => Paw,
        "foot-hoof" => Hoof,
        "foot-talon" => Talon,
        "foot-webbed" => Webbed,
        "foot-pad" | "foot-boot" => Pad,
        "foot-flipper" => Flipper,
        _ if desc.default_role == crate::PartRole::ManipulatorLimb => desc.default_limb_chain.as_ref()?.end_effector,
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
    fn unpair_splits_nested_ornaments_even_if_stored_before_their_parents() {
        use crate::PartCatalog;
        let catalog = PartCatalog::starter_library();
        let mut bp = CreatureBlueprint::preset_biped();
        let wing =
            place(&mut bp, catalog.get("wing-bat").unwrap(), None, mount(4, 0), SymmetryMode::BilateralX).unwrap();
        let eye = place(
            &mut bp,
            catalog.get("eye-dewdrop").unwrap(),
            None,
            AttachmentAnchor::PartSurface {
                parent_attachment_id: wing,
                local_offset: [0.10, 0.05, 0.04],
                local_normal: [0., 0., 1.],
                embed_depth: 0.01,
                parent_mirrored: false,
            },
            SymmetryMode::BilateralX,
        )
        .unwrap();
        bp.attachments.reverse();
        bp.validate().unwrap();
        let mut full = bp.clone();
        while full.attachments.len() < MAX_ATTACHMENTS - 2 {
            let mut extra = full.attachments.iter().find(|a| a.id == eye).unwrap().clone();
            extra.id = full.next_attachment_id();
            extra.symmetry = SymmetryMode::Single;
            full.attachments.push(extra);
        }
        let before = full.clone();
        assert!(unpair(&mut full, 4, true).is_err());
        assert_eq!(full, before);
        let other = unpair(&mut bp, 4, true).unwrap();
        bp.validate().unwrap();
        assert_eq!(bp.attachment_descendants(4), std::collections::BTreeSet::from([wing, eye]));
        assert_eq!(bp.attachment_descendants(other).len(), 2);
        delete(&mut bp, 4);
        bp.validate().unwrap();
        let survivors = bp.attachment_descendants(other);
        let gem = bp.attachments.iter().find(|a| survivors.contains(&a.id) && a.part_id == "eye-dewdrop").unwrap();
        assert_eq!(bp.resolved_instance_count(gem), 1);
    }

    #[test]
    fn split_transfer_and_duplicate_keep_children_valid() {
        let mut bp = CreatureBlueprint::preset_biped();
        let mut horn = bp.attachments[0].clone();
        horn.id = bp.next_attachment_id();
        horn.anchor = mount(4, 1);
        let horn_id = horn.id;
        bp.attachments.push(horn);
        let original = bp.attachments.len();
        let new = transplant(
            &mut bp,
            4,
            1,
            AttachmentAnchor::SdfSurface { spine_segment: 0, t: 0.7, radial_dir: [1., 0., 0.], embed_depth: 0.02 },
        )
        .unwrap();
        bp.validate().unwrap();
        assert_eq!(bp.attachments.iter().find(|a| a.id == horn_id).unwrap().anchor, mount(new, 0));
        assert_eq!(transplant(&mut bp, new, 0, mount(4, 0)), Ok(4));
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
    fn rechain_a_posed_limb_and_an_automatic_limb_without_losing_the_bend() {
        for posed in [4, 5] {
            let mut bp = CreatureBlueprint::preset_biped();
            let solve = |bp: &CreatureBlueprint, id| {
                crate::solve_creature_pose(bp, crate::AnimationActivity::Idle, 0., 0., 0.)
                    .limbs
                    .into_iter()
                    .find(|l| l.attachment_id == id && !l.mirrored)
                    .unwrap()
            };
            let pose = solve(&bp, posed);
            let part = bp.attachments.iter_mut().find(|p| p.id == posed).unwrap();
            *part = part.with_joint_offset(&pose, 1, [0.052, -0.03, 0.04]).unwrap();
            let arm = solve(&bp, 4);
            let leg = solve(&bp, 5);
            transplant(&mut bp, 5, 1, mount(4, 1)).unwrap();
            bp.validate().unwrap();
            let after = solve(&bp, 4);
            for (&a, &b) in arm.joints.iter().zip(&after.joints) {
                assert!(math::distance(a, b) < 0.00001);
            }
            let dir = |a, b| math::normalize_or(math::sub(b, a), [0.; 3]);
            assert!(math::distance(dir(leg.joints[1], leg.joints[2]), dir(after.joints[2], after.joints[3])) < 0.00001);
        }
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
    fn two_hands_with_the_same_grip_swap_meshes_but_preserve_the_arm() {
        let mut bp = CreatureBlueprint::preset_kilnivore();
        let old = bp.attachments.iter().find(|a| a.part_id == "arm-stubclaw").unwrap().clone();
        let chain = old.limb_chain.as_ref().unwrap();
        let catalog = crate::PartCatalog::starter_library();
        let hand = catalog.get("arm-grabber").unwrap();
        assert_eq!(Some(chain.end_effector), tip_for(hand));
        let key = bp.visual_digest();
        let socket = mount(old.id, chain.segments.len() as u8 - 1);
        assert_eq!(place(&mut bp, hand, None, socket, old.symmetry), Ok(old.id));
        bp.validate().unwrap();
        let bp: CreatureBlueprint = serde_json::from_slice(&serde_json::to_vec(&bp).unwrap()).unwrap();
        let now = bp.attachments.iter().find(|a| a.id == old.id).unwrap();
        assert_eq!(old.part_id, now.part_id);
        assert_eq!(old.limb_chain, now.limb_chain);
        assert_ne!(key, bp.visual_digest());
        assert_eq!(now.design.tip_profile.as_deref(), Some("arm-grabber"));
        let joints = [[0.2, 0.5, 0.], [0.26, 0.36, 0.], [0.32, 0.2, 0.]];
        let bake = |p: &ModularAttachment| {
            let tip = p.design.tip_profile.as_deref().unwrap_or(&p.part_id);
            crate::mesher::bake_limb_with_tip(&p.part_id, tip, &joints, chain, 1., &bp.coat)
        };
        assert_ne!(bake(&old).positions, bake(now).positions);
    }

    #[test]
    fn placed_hand_transform_moves_the_grip_without_changing_the_arm() {
        let mut bp = CreatureBlueprint::preset_kilnivore();
        let key = bp.visual_digest();
        let arm = bp.attachments.iter_mut().find(|a| a.part_id == "arm-stubclaw").unwrap();
        let joints = [[0.2, 0.5, 0.], [0.26, 0.36, 0.], [0.32, 0.2, 0.]];
        let bake = |p: &ModularAttachment, mirrored| {
            crate::mesher::bake_attached_limb(p, p.limb_chain.as_ref().unwrap(), &joints, mirrored, 1., &bp.coat)
        };
        let (before, pivots) = bake(arm, false);
        let edit = crate::design::TipTransform { scale: 1.5, pitch: -0.3, yaw: 0.45 };
        arm.design.tip_transform = Some(edit);
        let wrist = joints[2];
        for mirrored in [false, true] {
            let (after, grip) = bake(arm, mirrored);
            let move_point = |p| {
                let delta = math::quat_rotate(edit.rotation(mirrored), math::sub(p, wrist));
                math::add(wrist, math::scale(delta, edit.scale))
            };
            assert_eq!(grip.unwrap(), pivots.unwrap().map(move_point));
            assert_ne!(after.positions, before.positions);
            for ((&a, &b), bone) in before.positions.iter().zip(&after.positions).zip(&before.joint_indices) {
                assert_eq!(b, if bone[0] == 2 { move_point(a) } else { a });
            }
        }
        bp.validate().unwrap();
        assert_ne!(bp.visual_digest(), key);
        let saved = serde_json::to_vec(&bp).unwrap();
        assert_eq!(serde_json::from_slice::<CreatureBlueprint>(&saved).unwrap(), bp);
    }

    #[test]
    fn replacing_a_tip_does_not_stack_two_feet() {
        let mut bp = CreatureBlueprint::preset_biped();
        let count = bp.attachments.len();
        let catalog = crate::PartCatalog::starter_library();
        for (i, id) in ["foot-paw", "foot-hoof", "foot-talon", "foot-webbed", "foot-pad", "foot-boot", "foot-flipper"]
            .into_iter()
            .enumerate()
        {
            let d = catalog.get(id).unwrap();
            assert_eq!(place(&mut bp, d, None, mount(5, 1), SymmetryMode::BilateralX), Ok(5));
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
