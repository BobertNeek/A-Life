//! Deterministic sexual reproduction: blueprint crossover, bounded mutation, and validation.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::blueprint::{
    AttachmentAnchor, BodyCore, CoatAppearance, CoatPattern, CreatureBlueprint, LimbChain, LimbSegment,
    ModularAttachment, PartRole, SpineNode, SurfaceTexture, SymmetryMode, CREATURE_BLUEPRINT_SCHEMA_VERSION,
    MAX_ATTACHMENTS, MAX_COORD_EXTENT, MAX_NODE_RADIUS, MAX_SCALE, MAX_SMOOTH_K, MAX_SPINE_NODES, MIN_NODE_RADIUS,
    MIN_SCALE, MIN_SMOOTH_K, MIN_SPINE_NODES,
};
use crate::math::{distance, lerp, lerp3, normalize_or, SplitMix64};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BreedingConfig {
    /// Probability `[0, 1]` that any scalar gene mutates.
    pub mutation_rate: f32,
    /// Relative maximum mutation step `[0, 0.5]`.
    pub max_mutation_delta: f32,
    /// Probability `[0, 1]` of mutating a discrete trait (coat pattern, symmetry, etc.).
    pub discrete_mutation_rate: f32,
}

impl Default for BreedingConfig {
    fn default() -> Self {
        Self { mutation_rate: 0.22, max_mutation_delta: 0.14, discrete_mutation_rate: 0.08 }
    }
}

/// Breed all authored stages with the same seed. Only generate a missing
/// parent's stages. A saved baby or elder may have its own rig and pigments.
pub fn crossover_family(
    a: &CreatureBlueprint,
    b: &CreatureBlueprint,
    seed: u64,
    config: BreedingConfig,
) -> CreatureBlueprint {
    let cross = |x, y| crossover_and_mutate(x, y, seed, config);
    let mut child = cross(a, b);
    if a.variants.is_none() && b.variants.is_none() {
        child.auto_generate_variants();
        return child;
    }
    fn stages(p: &CreatureBlueprint) -> std::borrow::Cow<'_, crate::CreatureVariantSet> {
        if let Some(v) = &p.variants {
            std::borrow::Cow::Borrowed(v)
        } else {
            let mut base = p.clone();
            base.auto_generate_variants();
            std::borrow::Cow::Owned(base.variants.unwrap())
        }
    }
    let (l, r) = (stages(a), stages(b));
    child.variants = Some(crate::CreatureVariantSet {
        baby: Box::new(cross(&l.baby, &r.baby)),
        male: Box::new(cross(&l.male, &r.male)),
        pregnant: Box::new(cross(&l.pregnant, &r.pregnant)),
        elder: Box::new(cross(&l.elder, &r.elder)),
    });
    child
}

/// Deterministically breed two parent `CreatureBlueprint`s into a validated offspring blueprint.
pub fn crossover_and_mutate(
    parent_a: &CreatureBlueprint,
    parent_b: &CreatureBlueprint,
    seed: u64,
    config: BreedingConfig,
) -> CreatureBlueprint {
    let mut rng = SplitMix64::new(seed ^ 0xC4EA_7000_B4EE_D001);
    let mut_rate = config.mutation_rate.clamp(0.0, 1.0);
    let delta = config.max_mutation_delta.clamp(0.0, 0.5);
    let disc_rate = config.discrete_mutation_rate.clamp(0.0, 1.0);

    let core = breed_core(&parent_a.core, &parent_b.core, &mut rng, mut_rate, delta);
    let max_segment = match &core {
        BodyCore::SdfSpine { nodes, .. } => Some((nodes.len().saturating_sub(2)) as u8),
        BodyCore::RiggedBase { .. } => None,
    };

    let mut attachments =
        breed_attachments(&parent_a.attachments, &parent_b.attachments, max_segment, &mut rng, mut_rate, delta);

    let coat = breed_coat(parent_a.coat, parent_b.coat, &mut rng, mut_rate, delta, disc_rate);

    let name = breed_name(&parent_a.name, &parent_b.name, &mut rng);

    if parent_a.design.rig.is_some() || parent_b.design.rig.is_some() {
        return crate::rig::inherit(parent_a, parent_b, seed, core, coat, name);
    }

    // Keep one coherent imported cage and its markings. Drop an imported body mesh
    // if the bred spine length no longer matches its saved rest nodes.
    let mut design = if rng.chance(0.5) { parent_a.design.clone() } else { parent_b.design.clone() };
    let spine_len = match &core {
        BodyCore::SdfSpine { nodes, .. } => nodes.len(),
        BodyCore::RiggedBase { .. } => 0,
    };
    if design.source.as_ref().is_some_and(|src| !src.rest.is_empty() && src.rest.len() != spine_len) {
        design.source = None;
        design.regions.clear();
    }
    let mut remaining =
        crate::MAX_SOURCE_VERTICES.saturating_sub(design.source.as_ref().map_or(0, |src| src.vertices.len()));
    let mut inherited_regions = std::collections::BTreeSet::new();
    attachments.retain(|p| {
        if p.part_id.starts_with("region-")
            && (parent_a.design.region(p).is_some() || parent_b.design.region(p).is_some())
            && (design.region(p).is_none() || !inherited_regions.insert(p.part_id.clone()))
        {
            return false;
        }

        let n = p.design.source.as_ref().map_or(0, |src| src.vertices.len());
        if n > remaining {
            return false;
        }
        remaining -= n;
        true
    });
    // Re-validate LimbJoint and PartSurface parents after MAX_SOURCE_VERTICES pruning and normalize
    // anchors if SdfSpine x RiggedBase crossover mixed incompatible core types.
    let valid_limbs: std::collections::BTreeSet<u32> =
        attachments.iter().filter(|a| a.limb_chain.is_some()).map(|a| a.id).collect();
    let valid_part_hosts: std::collections::BTreeSet<u32> =
        attachments.iter().filter(|a| a.limb_chain.is_none()).map(|a| a.id).collect();
    let is_rigged = matches!(core, BodyCore::RiggedBase { .. });
    let fallback_anchor = |dir: [f32; 3]| {
        if is_rigged {
            AttachmentAnchor::BoneSocket { socket: "spine".into(), local_offset: [0.0; 3] }
        } else {
            AttachmentAnchor::SdfSurface {
                spine_segment: max_segment.unwrap_or(0) / 2,
                t: 0.5,
                radial_dir: normalize_or(dir, [1., 0., 0.]),
                embed_depth: 0.03,
            }
        }
    };
    for idx in 0..attachments.len() {
        let mut reset_dir = None;
        match &attachments[idx].anchor {
            AttachmentAnchor::LimbJoint { parent_attachment_id, radial_dir, .. } => {
                if !valid_limbs.contains(parent_attachment_id) {
                    reset_dir = Some(*radial_dir);
                }
            }
            AttachmentAnchor::PartSurface { parent_attachment_id, local_normal, .. } => {
                let id = attachments[idx].id;
                let mut ok = *parent_attachment_id != id && valid_part_hosts.contains(parent_attachment_id);
                if ok {
                    let mut seen = std::collections::BTreeSet::from([id]);
                    let mut cur_pid = Some(*parent_attachment_id);
                    for _ in 0..=attachments.len() {
                        let Some(pid) = cur_pid else { break };
                        if !seen.insert(pid) {
                            ok = false;
                            break;
                        }
                        cur_pid =
                            attachments.iter().find(|p| p.id == pid).and_then(CreatureBlueprint::attachment_parent_id);
                    }
                }
                if !ok {
                    reset_dir = Some(*local_normal);
                }
            }
            _ => {}
        }
        if let Some(dir) = reset_dir {
            attachments[idx].anchor = fallback_anchor(dir);
        }
        match (&core, &mut attachments[idx].anchor) {
            (BodyCore::SdfSpine { .. }, AttachmentAnchor::BoneSocket { .. }) => {
                attachments[idx].anchor = AttachmentAnchor::SdfSurface {
                    spine_segment: max_segment.unwrap_or(0) / 2,
                    t: 0.5,
                    radial_dir: [1.0, 0.0, 0.0],
                    embed_depth: 0.03,
                };
            }
            (BodyCore::RiggedBase { .. }, AttachmentAnchor::SdfSurface { .. } | AttachmentAnchor::Cage { .. }) => {
                attachments[idx].anchor =
                    AttachmentAnchor::BoneSocket { socket: "spine".into(), local_offset: [0.0; 3] };
            }
            _ => {}
        }
    }
    let offspring = CreatureBlueprint {
        design,
        schema_version: CREATURE_BLUEPRINT_SCHEMA_VERSION,
        name,
        core,
        attachments,
        coat,
        variants: None,
    };

    // Offspring must always satisfy blueprint invariants.
    debug_assert!(offspring.validate().is_ok(), "bred offspring failed validation: {:?}", offspring.validate());
    offspring
}

fn breed_core(a: &BodyCore, b: &BodyCore, rng: &mut SplitMix64, mut_rate: f32, delta: f32) -> BodyCore {
    match (a, b) {
        (
            BodyCore::SdfSpine { nodes: nodes_a, smooth_k: k_a },
            BodyCore::SdfSpine { nodes: nodes_b, smooth_k: k_b },
        ) => {
            let avg_len = ((nodes_a.len() + nodes_b.len()) as f32 * 0.5).round() as usize;
            let mut target_len = avg_len.clamp(MIN_SPINE_NODES, MAX_SPINE_NODES);
            if rng.chance(mut_rate * 0.35) {
                if rng.chance(0.5) && target_len < MAX_SPINE_NODES {
                    target_len += 1;
                } else if target_len > MIN_SPINE_NODES {
                    target_len -= 1;
                }
            }

            let resampled_a = resample_spine(nodes_a, target_len);
            let resampled_b = resample_spine(nodes_b, target_len);

            let mut nodes = Vec::with_capacity(target_len);
            for i in 0..target_len {
                let na = resampled_a[i];
                let nb = resampled_b[i];
                let w = rng.next_f32();
                let mut pos = lerp3(na.position, nb.position, w);
                let mut radius = lerp(na.radius, nb.radius, w);
                let mut stretch = lerp3(na.stretch, nb.stretch, w);
                let mut roll = lerp(na.roll_rad, nb.roll_rad, w);

                if rng.chance(mut_rate) {
                    // Keep spine centered near sagittal plane unless parents are curved laterally.
                    pos[0] = (pos[0] + rng.next_signed() * delta * 0.08).clamp(-MAX_COORD_EXTENT, MAX_COORD_EXTENT);
                    pos[1] = (pos[1] + rng.next_signed() * delta * 0.18).clamp(0.05, MAX_COORD_EXTENT);
                    pos[2] = (pos[2] + rng.next_signed() * delta * 0.22).clamp(-MAX_COORD_EXTENT, MAX_COORD_EXTENT);
                }
                if rng.chance(mut_rate) {
                    radius = (radius * (1.0 + rng.next_signed() * delta)).clamp(MIN_NODE_RADIUS, MAX_NODE_RADIUS);
                }
                if rng.chance(mut_rate) {
                    for s in &mut stretch {
                        *s = (*s * (1.0 + rng.next_signed() * delta)).clamp(0.35, 2.75);
                    }
                }
                if rng.chance(mut_rate * 0.5) {
                    roll = (roll + rng.next_signed() * delta * 0.35).clamp(-std::f32::consts::PI, std::f32::consts::PI);
                }

                nodes.push(SpineNode { position: pos, radius, stretch, roll_rad: roll });
            }

            let mut smooth_k = lerp(*k_a, *k_b, rng.next_f32());
            if rng.chance(mut_rate) {
                smooth_k += rng.next_signed() * delta * 0.15;
            }
            BodyCore::SdfSpine { nodes, smooth_k: smooth_k.clamp(MIN_SMOOTH_K, MAX_SMOOTH_K) }
        }
        (
            BodyCore::RiggedBase { base_id: base_a, slots: slots_a, bone_scales: scales_a },
            BodyCore::RiggedBase { base_id: base_b, slots: slots_b, bone_scales: scales_b },
        ) => {
            let base_id = if rng.chance(0.5) { base_a.clone() } else { base_b.clone() };
            let mut slots = BTreeMap::new();
            for key in slots_a.keys().chain(slots_b.keys()) {
                let chosen = match (slots_a.get(key), slots_b.get(key)) {
                    (Some(va), Some(vb)) => {
                        if rng.chance(0.5) {
                            va.clone()
                        } else {
                            vb.clone()
                        }
                    }
                    (Some(v), None) | (None, Some(v)) => v.clone(),
                    (None, None) => continue,
                };
                slots.insert(key.clone(), chosen);
            }

            let mut bone_scales = BTreeMap::new();
            for key in scales_a.keys().chain(scales_b.keys()) {
                let sa = scales_a.get(key).copied().unwrap_or([1.0; 3]);
                let sb = scales_b.get(key).copied().unwrap_or([1.0; 3]);
                let mut blended = lerp3(sa, sb, rng.next_f32());
                if rng.chance(mut_rate) {
                    for axis in &mut blended {
                        *axis = (*axis * (1.0 + rng.next_signed() * delta)).clamp(0.35, 2.5);
                    }
                }
                bone_scales.insert(key.clone(), blended);
            }

            BodyCore::RiggedBase { base_id, slots, bone_scales }
        }
        // Hybrid cross (SdfSpine x RiggedBase): inherit dominant core with slight mutation.
        (sdf @ BodyCore::SdfSpine { .. }, rigged @ BodyCore::RiggedBase { .. })
        | (rigged @ BodyCore::RiggedBase { .. }, sdf @ BodyCore::SdfSpine { .. }) => {
            if rng.chance(0.5) {
                breed_core(sdf, sdf, rng, mut_rate, delta)
            } else {
                breed_core(rigged, rigged, rng, mut_rate, delta)
            }
        }
    }
}

/// Resample a spine curve uniformly by arc length to `target_count` nodes.
pub fn resample_spine(nodes: &[SpineNode], target_count: usize) -> Vec<SpineNode> {
    let count = target_count.max(2);
    if nodes.is_empty() {
        return vec![SpineNode::new([0.0, 0.4, 0.2], 0.2), SpineNode::new([0.0, 0.6, -0.2], 0.2)];
    }
    if nodes.len() == 1 {
        return vec![nodes[0]; count];
    }

    let mut cum = Vec::with_capacity(nodes.len());
    let mut total = 0.0f32;
    cum.push(0.0);
    for w in nodes.windows(2) {
        total += distance(w[0].position, w[1].position).max(1.0e-4);
        cum.push(total);
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let target_d = (i as f32 / (count - 1) as f32) * total;
        let mut seg = 0usize;
        while seg + 1 < nodes.len() - 1 && cum[seg + 1] < target_d {
            seg += 1;
        }
        let seg_len = (cum[seg + 1] - cum[seg]).max(1.0e-5);
        let t = ((target_d - cum[seg]) / seg_len).clamp(0.0, 1.0);
        let a = nodes[seg];
        let b = nodes[seg + 1];
        out.push(SpineNode {
            position: lerp3(a.position, b.position, t),
            radius: lerp(a.radius, b.radius, t),
            stretch: lerp3(a.stretch, b.stretch, t),
            roll_rad: lerp(a.roll_rad, b.roll_rad, t),
        });
    }
    out
}

fn breed_attachments(
    a: &[ModularAttachment],
    b: &[ModularAttachment],
    max_segment: Option<u8>,
    rng: &mut SplitMix64,
    mut_rate: f32,
    delta: f32,
) -> Vec<ModularAttachment> {
    // Group parent attachments by (role, symmetry) for Mendelian pairing.
    let mut buckets_a: BTreeMap<(PartRole, SymmetryMode), Vec<&ModularAttachment>> = BTreeMap::new();
    let mut buckets_b: BTreeMap<(PartRole, SymmetryMode), Vec<&ModularAttachment>> = BTreeMap::new();
    for att in a {
        buckets_a.entry((att.role, att.symmetry)).or_default().push(att);
    }
    for att in b {
        buckets_b.entry((att.role, att.symmetry)).or_default().push(att);
    }

    let mut keys: Vec<(PartRole, SymmetryMode)> = buckets_a.keys().chain(buckets_b.keys()).copied().collect();
    keys.sort();
    keys.dedup();

    let mut result = Vec::new();
    let mut next_id = 1u32;
    let mut old_ids = BTreeMap::new();
    let mut origins = Vec::new();

    for key in keys {
        let list_a = buckets_a.get(&key).map_or(&[][..], |v| v.as_slice());
        let list_b = buckets_b.get(&key).map_or(&[][..], |v| v.as_slice());
        let pair_count = list_a.len().max(list_b.len());

        for idx in 0..pair_count {
            if result.len() >= MAX_ATTACHMENTS {
                break;
            }
            let pa = list_a.get(idx);
            let pb = list_b.get(idx);
            let side = match (pa, pb) {
                (Some(_), Some(_)) => u8::from(!rng.chance(0.5)),
                (None, _) => 1,
                _ => 0,
            };
            let chosen = match (pa, pb) {
                (Some(pa), Some(pb)) => Some(blend_attachment(pa, pb, max_segment, rng, mut_rate, delta, side == 0)),
                (Some(p), None) | (None, Some(p)) => {
                    if rng.chance(0.55) {
                        Some(mutate_attachment(p, max_segment, rng, mut_rate, delta))
                    } else {
                        None
                    }
                }
                (None, None) => None,
            };
            if let Some(mut att) = chosen {
                // The source side matters when both parents use the same IDs.
                if let Some(a) = pa {
                    old_ids.insert((0, a.id), next_id);
                }
                if let Some(b) = pb {
                    old_ids.insert((1, b.id), next_id);
                }
                origins.push(side);
                att.id = next_id;
                next_id += 1;
                result.push(att);
            }
        }
    }

    let inherited_chains = result
        .iter()
        .filter_map(|a| a.limb_chain.as_ref().map(|c| (a.id, c.segments.len())))
        .collect::<BTreeMap<_, _>>();
    let inherited_parts =
        result.iter().filter(|a| a.limb_chain.is_none()).map(|a| a.id).collect::<std::collections::BTreeSet<_>>();
    for (part, side) in result.iter_mut().zip(origins) {
        match &mut part.anchor {
            AttachmentAnchor::LimbJoint { parent_attachment_id, segment_index, radial_dir, .. } => {
                if let Some((id, len)) = old_ids
                    .get(&(side, *parent_attachment_id))
                    .and_then(|id| inherited_chains.get(id).map(|n| (*id, *n)))
                {
                    *parent_attachment_id = id;
                    *segment_index = (*segment_index).min((len - 1) as u8);
                } else {
                    // This parent limb was not inherited. Keep the ornament on the torso.
                    part.anchor = AttachmentAnchor::SdfSurface {
                        spine_segment: max_segment.unwrap_or(0) / 2,
                        t: 0.5,
                        radial_dir: normalize_or(*radial_dir, [1., 0., 0.]),
                        embed_depth: 0.03,
                    };
                }
            }
            AttachmentAnchor::PartSurface { parent_attachment_id, local_normal, .. } => {
                if let Some(&id) = old_ids
                    .get(&(side, *parent_attachment_id))
                    .filter(|id| inherited_parts.contains(id) && **id != part.id)
                {
                    *parent_attachment_id = id;
                } else {
                    part.anchor = AttachmentAnchor::SdfSurface {
                        spine_segment: max_segment.unwrap_or(0) / 2,
                        t: 0.5,
                        radial_dir: normalize_or(*local_normal, [0., 0., 1.]),
                        embed_depth: 0.03,
                    };
                }
            }
            _ => {}
        }
    }
    result
}

fn blend_attachment(
    a: &ModularAttachment,
    b: &ModularAttachment,
    max_segment: Option<u8>,
    rng: &mut SplitMix64,
    mut_rate: f32,
    delta: f32,
    pick_a: bool,
) -> ModularAttachment {
    let mut out = if pick_a { a.clone() } else { b.clone() };
    let w = rng.next_f32();
    if a.part_id == b.part_id && a.design.frame == b.design.frame {
        out.scale = lerp3(a.scale, b.scale, w);
        out.rotation_xyz = lerp3(a.rotation_xyz, b.rotation_xyz, w);
    }

    if let (Some(ca), Some(cb)) = (&a.limb_chain, &b.limb_chain) {
        let orig_effector = out.limb_chain.as_ref().map(|c| c.end_effector);
        let chain = blend_limb_chain(ca, cb, rng, mut_rate, delta);
        if out.design.joint_directions.len() != chain.segments.len() {
            out.design.joint_directions.clear();
        }
        if a.part_id != b.part_id || orig_effector != Some(chain.end_effector) {
            out.design.tip_profile = None;
            out.design.tip_transform = None;
        }
        out.limb_chain = Some(chain);
    }

    mutate_attachment(&out, max_segment, rng, mut_rate, delta)
}

fn mutate_attachment(
    base: &ModularAttachment,
    max_segment: Option<u8>,
    rng: &mut SplitMix64,
    mut_rate: f32,
    delta: f32,
) -> ModularAttachment {
    let mut att = base.clone();
    if rng.chance(mut_rate) {
        for s in &mut att.scale {
            *s = (*s * (1.0 + rng.next_signed() * delta)).clamp(MIN_SCALE, MAX_SCALE);
        }
    }
    if rng.chance(mut_rate) {
        for r in &mut att.rotation_xyz {
            *r = (*r + rng.next_signed() * delta * 0.45).clamp(-std::f32::consts::PI, std::f32::consts::PI);
        }
    }

    match &mut att.anchor {
        AttachmentAnchor::SdfSurface { spine_segment, t, radial_dir, embed_depth } => {
            if let Some(max_seg) = max_segment {
                *spine_segment = (*spine_segment).min(max_seg);
            }
            if rng.chance(mut_rate) {
                *t = (*t + rng.next_signed() * delta * 0.25).clamp(0.0, 1.0);
                radial_dir[0] += rng.next_signed() * delta * 0.2;
                radial_dir[1] += rng.next_signed() * delta * 0.2;
                radial_dir[2] += rng.next_signed() * delta * 0.2;
            }
            if att.symmetry == SymmetryMode::Centerline {
                radial_dir[0] = 0.0;
            }
            *radial_dir = normalize_or(*radial_dir, [0.0, 1.0, 0.0]);
            *embed_depth = embed_depth.clamp(-0.2, 0.2);
        }
        AttachmentAnchor::Cage { .. } => {}
        AttachmentAnchor::BoneSocket { local_offset, .. } => {
            if rng.chance(mut_rate) {
                for c in local_offset.iter_mut() {
                    *c = (*c + rng.next_signed() * delta * 0.05).clamp(-MAX_COORD_EXTENT, MAX_COORD_EXTENT);
                }
            }
        }
        AttachmentAnchor::LimbJoint { .. } | AttachmentAnchor::PartSurface { .. } => {} // Reassigned after all parents have been selected.
    }

    if let Some(chain) = &mut att.limb_chain {
        for seg in &mut chain.segments {
            if rng.chance(mut_rate) {
                seg.length = (seg.length * (1.0 + rng.next_signed() * delta)).clamp(0.06, 1.45);
                seg.start_radius = (seg.start_radius * (1.0 + rng.next_signed() * delta)).clamp(0.018, 0.38);
                seg.end_radius = (seg.end_radius * (1.0 + rng.next_signed() * delta)).clamp(0.014, 0.38);
            }
        }
        chain.pole_dir = normalize_or(chain.pole_dir, [0.0, 0.0, -1.0]);
    }

    att
}

fn blend_limb_chain(a: &LimbChain, b: &LimbChain, rng: &mut SplitMix64, mut_rate: f32, delta: f32) -> LimbChain {
    let pick_a = rng.chance(0.5);
    let count = if pick_a { a.segments.len() } else { b.segments.len() };
    let mut segments = Vec::with_capacity(count);
    for i in 0..count {
        let sa = a.segments[i.min(a.segments.len() - 1)];
        let sb = b.segments[i.min(b.segments.len() - 1)];
        let w = rng.next_f32();
        let mut length = lerp(sa.length, sb.length, w);
        let mut start_r = lerp(sa.start_radius, sb.start_radius, w);
        let mut end_r = lerp(sa.end_radius, sb.end_radius, w);
        if rng.chance(mut_rate) {
            length *= 1.0 + rng.next_signed() * delta;
            start_r *= 1.0 + rng.next_signed() * delta;
            end_r *= 1.0 + rng.next_signed() * delta;
        }
        segments.push(LimbSegment {
            length: length.clamp(0.06, 1.45),
            start_radius: start_r.clamp(0.018, 0.38),
            end_radius: end_r.clamp(0.014, 0.38),
        });
    }
    LimbChain {
        segments,
        pole_dir: normalize_or(lerp3(a.pole_dir, b.pole_dir, rng.next_f32()), a.pole_dir),
        end_effector: if pick_a { a.end_effector } else { b.end_effector },
    }
}

fn breed_coat(
    a: CoatAppearance,
    b: CoatAppearance,
    rng: &mut SplitMix64,
    mut_rate: f32,
    delta: f32,
    disc_rate: f32,
) -> CoatAppearance {
    let blend_rgb = |ca: [u8; 3], cb: [u8; 3], rng: &mut SplitMix64| -> [u8; 3] {
        let w = rng.next_f32();
        let mut out = [0u8; 3];
        for i in 0..3 {
            let mut v = lerp(f32::from(ca[i]), f32::from(cb[i]), w);
            if rng.chance(mut_rate) {
                v += rng.next_signed() * delta * 90.0;
            }
            out[i] = v.round().clamp(0.0, 255.0) as u8;
        }
        out
    };

    let surface = if rng.chance(disc_rate) {
        SurfaceTexture::ALL[(rng.next_u64() as usize) % SurfaceTexture::ALL.len()]
    } else if rng.chance(0.5) {
        a.surface
    } else {
        b.surface
    };

    let pattern = if rng.chance(disc_rate) {
        CoatPattern::ALL[(rng.next_u64() as usize) % CoatPattern::ALL.len()]
    } else if rng.chance(0.5) {
        a.pattern
    } else {
        b.pattern
    };

    let mut density = lerp(a.marking_density, b.marking_density, rng.next_f32());
    if rng.chance(mut_rate) {
        density += rng.next_signed() * delta;
    }

    let mut fluff = lerp(a.fur_fluff, b.fur_fluff, rng.next_f32());
    if rng.chance(mut_rate) {
        fluff += rng.next_signed() * delta;
    }

    let mut belly_patch = lerp(a.belly_patch, b.belly_patch, rng.next_f32());
    if rng.chance(mut_rate) {
        belly_patch += rng.next_signed() * delta;
    }

    CoatAppearance {
        primary_rgb: blend_rgb(a.primary_rgb, b.primary_rgb, rng),
        secondary_rgb: blend_rgb(a.secondary_rgb, b.secondary_rgb, rng),
        accent_rgb: blend_rgb(a.accent_rgb, b.accent_rgb, rng),
        iris_rgb: blend_rgb(a.iris_rgb, b.iris_rgb, rng),
        surface,
        pattern,
        marking_density: density.clamp(0.0, 1.0),
        fur_fluff: fluff.clamp(0.0, 1.0),
        belly_patch: belly_patch.clamp(0.0, 1.0),
    }
}

fn breed_name(a: &str, b: &str, rng: &mut SplitMix64) -> String {
    let first = a.split_whitespace().next().unwrap_or("Kin");
    let second = b.split_whitespace().last().unwrap_or("Child");
    let combined = if rng.chance(0.5) {
        format!("{first} {second}")
    } else {
        let first_b = b.split_whitespace().next().unwrap_or("Kin");
        let second_a = a.split_whitespace().last().unwrap_or("Child");
        format!("{first_b} {second_a}")
    };
    let mut name = combined;
    while name.len() > 64 {
        name.pop();
    }
    name.trim_end().to_owned()
}

#[test]
fn breeding_keeps_mounted_ornaments_and_valid_utf8_names() {
    let mut p = CreatureBlueprint::preset_biped();
    p.name = "🐺".repeat(16);
    let mut a = p.attachments[0].clone();
    a.id = p.next_attachment_id();
    a.anchor = AttachmentAnchor::LimbJoint {
        parent_attachment_id: 4,
        segment_index: 1,
        t: 0.6,
        radial_dir: [1., 0., 0.],
        parent_mirrored: false,
    };
    p.attachments.push(a);
    p.validate().unwrap();
    for seed in 0..40 {
        let result = crossover_and_mutate(&p, &p, seed, BreedingConfig::default());
        result.validate().unwrap();
        assert!(result.attachments.iter().any(|a| matches!(a.anchor, AttachmentAnchor::LimbJoint { .. })));
    }
}
