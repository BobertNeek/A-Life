//! Recover the wood and folded leaf sprays from the island tree exports once.
//! All joints and vertices stay in glTF local space. Growth is a pure function
//! of the saved age, including when a player comes back midway through a tree.
use super::ease;
use bevy::{mesh::VertexAttributeValues::Float32x3, prelude::*};
use std::ops::Range;

#[cfg(test)]
mod tests;

#[derive(Default)]
pub(super) struct Form {
    rest: Vec<Vec3>,
    joints: Vec<Vec3>,
    limbs: Vec<Limb>,
    buds: Vec<Bud>,
    // Reused scratch for all ages of this species in the same frame.
    live: Vec<Vec3>,
    pub(super) positions: Vec<[f32; 3]>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    Trunk,
    Branch,
    Root,
    Stalk,
}

struct Limb {
    part: Part,
    vertices: usize,
    sides: usize,
    rings: Range<usize>,
    thickness: f32,
    parent: Link,
    start: f32,
    end: f32,
}

#[derive(Clone, Copy, Default)]
struct Link {
    joint: usize,
    along: f32,
}

impl Link {
    fn at(self, path: &[Vec3]) -> Vec3 {
        path[self.joint].lerp(path[self.joint + 1], self.along)
    }
}

struct Bud {
    vertices: Range<usize>,
    parent: Link,
    center: Vec3,
    opening: Range<f32>,
    fruit: bool,
}

fn between(path: &[Vec3], u: f32) -> Vec3 {
    let slot = u * (path.len() - 1) as f32;
    let i = (slot as usize).min(path.len() - 2);
    path[i].lerp(path[i + 1], slot - i as f32)
}

impl Form {
    pub(super) fn new(parts: &[(&str, &Mesh)]) -> Option<Self> {
        let mut form = Self::default();
        for &(name, mesh) in parts {
            let Float32x3(points) = mesh.try_attribute(Mesh::ATTRIBUTE_POSITION).ok()? else { return None };
            let offset = form.rest.len();
            form.rest.extend(points.iter().copied().map(Vec3::from_array));
            let indices: Vec<_> = mesh.try_indices().ok()?.iter().collect();
            let (mut faces, rem) = indices.as_chunks::<3>();
            if !rem.is_empty() {
                return None;
            }
            // The exporter emits each tube, seven-vertex leaf fan and fruit
            // as a contiguous island of triangles with no shared vertices.
            let mut start = 0;
            while let Some(&[a, b, c]) = faces.first() {
                if a != start || b != a + 1 {
                    return None;
                }
                let stride = c.checked_sub(b)?;
                let mut end = start;
                let n = faces
                    .iter()
                    .take_while(|&&[x, y, z]| {
                        if end > start && x.min(y).min(z) >= end {
                            return false;
                        }
                        end = end.max(x.max(y).max(z) + 1);
                        true
                    })
                    .count();
                if end > points.len() || n < 2 || faces[1] != [a, c, a + stride] {
                    return None;
                }
                form.island(offset + start..offset + end, stride, name.starts_with("Fruit_"))?;
                start = end;
                faces = &faces[n..];
            }
            if start != points.len() {
                return None;
            }
        }
        form.connect()?;
        form.live.resize(form.joints.len(), Vec3::ZERO);
        form.positions.resize(form.rest.len(), [0.; 3]);
        Some(form)
    }

    fn island(&mut self, vertices: Range<usize>, sides: usize, fruit: bool) -> Option<()> {
        let pts = &self.rest[vertices.clone()];
        if fruit || (sides == 2 && pts.len() == 7) {
            // Attach the middle fold (UV 0.5, 0.5), away from the spray's
            // transparent margins.
            let center = if fruit { pts.iter().copied().sum::<Vec3>() / pts.len() as f32 } else { pts[3] };
            self.buds.push(Bud { vertices, parent: Link::default(), center, opening: 0.0..0.0, fruit });
            return Some(());
        }
        if sides < 4 || pts.len() < 2 * sides || !pts.len().is_multiple_of(sides) {
            return None;
        }
        let from = self.joints.len();
        for ring in pts.chunks_exact(sides) {
            // Skip the duplicated first vertex on the UV seam.
            self.joints.push(ring[..sides - 1].iter().copied().sum::<Vec3>() / (sides - 1) as f32);
        }
        let base = self.joints[from];
        let tip = *self.joints.last()?;
        let thickness = pts[0].distance(base);
        let part = if base.y.abs() < 0.05 && tip.y > 1. {
            Part::Trunk
        } else if tip.y < 0.1 {
            Part::Root
        } else if thickness < 0.04 && tip.y < base.y && sides == 6 {
            Part::Stalk
        } else {
            Part::Branch
        };
        self.limbs.push(Limb {
            part,
            vertices: vertices.start,
            sides,
            rings: from..self.joints.len(),
            thickness,
            parent: Link::default(),
            start: 0.,
            end: 0.,
        });
        Some(())
    }

    fn connect(&mut self) -> Option<()> {
        self.limbs.sort_by(|a, b| {
            a.part.cmp(&b.part).then_with(|| {
                if a.part == Part::Trunk {
                    self.joints[b.rings.end - 1].y.total_cmp(&self.joints[a.rings.end - 1].y)
                } else {
                    b.thickness.total_cmp(&a.thickness)
                }
            })
        });
        if self.limbs.first()?.part != Part::Trunk || self.buds.is_empty() {
            return None;
        }
        // First the leaders, then successively finer branches. By attaching
        // to a *segment* rather than the closest knot, forks stay seated as
        // the parent's tip passes them.
        for i in 0..self.limbs.len() {
            let (older, rest) = self.limbs.split_at_mut(i);
            let branch = &mut rest[0];
            let delay = (i as f32 * 0.618_034).fract();
            if branch.part == Part::Trunk {
                branch.start = if i == 0 { 0.11 } else { 0.16 + delay * 0.06 };
                branch.end = 0.9;
                continue;
            }
            let base = self.joints[branch.rings.start];
            let (link, ready, _) = nearest(&self.joints, older, base, |b| {
                b.part == Part::Trunk
                    || (branch.part != Part::Root && b.part == Part::Branch && b.thickness > branch.thickness * 1.25)
            })?;
            branch.parent = link;
            (branch.start, branch.end) = match branch.part {
                Part::Root => (0.26 + 0.14 * delay, 0.92),
                Part::Stalk => (0.73 + 0.06 * delay, 0.88),
                _ => {
                    let start = (ready + 0.035 * delay).min(0.63);
                    (start, (start + 0.29).min(0.86))
                }
            };
        }
        for (i, bud) in self.buds.iter_mut().enumerate() {
            let (link, ready, limb) = nearest(&self.joints, &self.limbs, bud.center, |b| {
                if bud.fruit {
                    b.part == Part::Stalk
                } else {
                    matches!(b.part, Part::Branch | Part::Trunk)
                }
            })?;
            bud.parent = link;
            let delay = (i as f32 * 0.618_034).fract();
            let (start, duration) = if bud.fruit {
                (0.81 + 0.065 * delay, 0.17)
            } else if limb.part == Part::Branch && delay < 0.125 {
                // A small first flush travels with the extending tip. The
                // branch sets the wave and individual sprays open in turn.
                let phase = (limb.rings.start as f32 * 0.618_034).fract();
                ((limb.start + 0.05).max(0.30) + 0.055 * phase + 0.30 * delay, 0.095)
            } else {
                // Reserve the full stagger before the last opening. Capping
                // after adding the delay made late twigs all leaf out at once.
                let stagger = 0.24;
                let wave = (ready.max(0.295) + 0.022).min(0.855 - stagger);
                (wave + stagger * delay, 0.17)
            };
            bud.opening = start..(start + duration).min(1.);
        }
        Some(())
    }

    pub(super) fn grow(&mut self, t: f32) -> [Vec3; 4] {
        let trunk = &self.limbs[0];
        let height = self.joints[trunk.rings.end - 1].y;
        let reach = 0.65 + 3. * t.min(0.11) + (height - 0.98) * ease(t, 0.11, 0.91);
        let span = ease(t, 0.11, 0.91);
        let girth = 0.085 + 0.915 * ease(t, 0.19, 0.96);
        for limb in &self.limbs {
            let path = &self.joints[limb.rings.clone()];
            let extension = ease(t, limb.start, limb.end);
            let parent = limb.parent.at(&self.live);
            let start = path[0] - limb.parent.at(&self.joints);
            let width = girth * ease(t, limb.start, limb.start + 0.08);
            let last = (path.len() - 1) as f32;
            for (i, (&p, joint)) in path.iter().zip(&mut self.live[limb.rings.clone()]).enumerate() {
                let u = i as f32 / last;
                let radius = if limb.part == Part::Trunk {
                    let fork = if limb.rings.start == trunk.rings.start { 1. } else { ease(t, limb.start, 0.52) };
                    *joint = p * Vec3::new(span, reach / height * fork, span);
                    width
                } else {
                    let tip = between(path, u.min(extension));
                    let stride = if limb.part == Part::Root { extension } else { 0.27 + 0.73 * span };
                    *joint = parent + stride * (tip - path[0] + start * extension);
                    width * ease(extension * last, i as f32 - 0.85, i as f32)
                };
                let at = limb.vertices + i * limb.sides;
                for j in at..at + limb.sides {
                    self.positions[j] = (*joint + (self.rest[j] - p) * radius).to_array();
                }
            }
        }
        // Pin the fold to live wood through the seed-leaf handoff. Once
        // sprays overlap, ease them out to their original canopy offsets.
        let spread = span * ease(t, 0.56, 0.75);
        for bud in &self.buds {
            let anchor = bud.parent.at(&self.live);
            let open = ease(t, bud.opening.start, bud.opening.end);
            let range = bud.vertices.clone();
            if open == 0. {
                self.positions[range].fill(anchor.to_array());
                continue;
            }
            let offset = if bud.fruit { open } else { spread * open };
            let center = anchor + (bud.center - bud.parent.at(&self.joints)) * offset;
            let size = if bud.fruit { open } else { open * (0.42 + 0.58 * span) };
            for j in range {
                let d = self.rest[j] - bud.center;
                self.positions[j] = (center + d * size).to_array();
            }
        }
        let leader = &self.live[trunk.rings.clone()];
        [0., 0.34, 0.68, 1.].map(|u| between(leader, u))
    }
}

// The live path ends at the moving tip until it reaches the authored link.
fn nearest<'a>(
    joints: &[Vec3],
    limbs: &'a [Limb],
    base: Vec3,
    include: impl Fn(&Limb) -> bool,
) -> Option<(Link, f32, &'a Limb)> {
    let mut min = f32::INFINITY;
    let mut result = None;
    for b in limbs.iter().filter(|b| include(b)) {
        for j in b.rings.start..b.rings.end - 1 {
            let line = joints[j + 1] - joints[j];
            let along = ((base - joints[j]).dot(line) / line.length_squared().max(1e-8)).clamp(0., 1.);
            let link = Link { joint: j, along };
            let d = link.at(joints).distance_squared(base);
            if d < min {
                let u = ((j - b.rings.start) as f32 + along) / (b.rings.len() - 1) as f32;
                let ready = if b.part == Part::Trunk {
                    b.start + 0.04 + 0.20 * u
                } else {
                    b.start + (b.end - b.start) * (0.16 + 0.84 * u)
                };
                min = d;
                result = Some((link, ready, b));
            }
        }
    }
    result
}
