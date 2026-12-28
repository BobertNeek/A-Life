//! A support point at rest need not be on the foot taking the next step.
//! Keep exact contact with the weighted skin. The runtime reuses fitted
//! positions and rejects whole blocks whose joints cannot reach the floor.
use super::*;

const BLOCK: usize = 64;

struct Block {
    indices: std::ops::Range<usize>,
    lo: V,
    hi: V,
    joints: Vec<u16>,
}

/// Fitted rest positions for one mesh, skin and set of spine nodes.
/// Rebuild alongside the mesh when any of those change. Nothing is saved
/// to the family file or added to the simulation genome.
pub struct GroundSurface {
    fitted: Vec<V>,
    skin: Arc<Vec<Weights>>,
    joints: usize,
    order: Vec<u32>,
    blocks: Vec<Block>,
    paws: Option<[Vec<usize>; 2]>,
    walk_fit: WalkFit,
}

/// Resting sole heights before and after the spine deforms a four-legged skin.
/// A hand, imported clip or model without four distinct paws uses the default.
#[derive(Clone, Copy, Default)]
pub struct WalkFit(pub(super) Option<[[f32; 2]; 4]>);

struct Height {
    axis: V,
    offset: f32,
}

impl Height {
    fn at(&self, p: V) -> f32 {
        dot(self.axis, p) + self.offset
    }

    fn lower_bound(&self, block: &Block) -> f32 {
        let corner = std::array::from_fn(|i| if self.axis[i] < 0. { block.hi[i] } else { block.lo[i] });
        self.at(corner)
    }
}

fn heights(up: V, palette: &[Transform]) -> Vec<Height> {
    palette
        .iter()
        .map(|pose| {
            let [x, y, z, w] = pose.rotation;
            Height { axis: quat_rotate([-x, -y, -z, w], up), offset: dot(pose.translation, up) }
        })
        .collect()
}

fn height(rows: &[Height], at: V, weights: &Weights) -> f32 {
    if weights.weights == [1., 0., 0., 0.] {
        return rows[weights.joints[0] as usize].at(at);
    }
    weights.iter().map(|(j, w)| rows[j as usize].at(at) * w).sum()
}

impl GroundSurface {
    pub fn new(rig: &Rig, source: &SourceMesh, nodes: &[SpineNode]) -> Self {
        let fitted: Vec<_> = source.vertices.iter().map(|&p| source.fitted_position(p, nodes)).collect();
        // A surface-net weld can interleave the crown and toes in the
        // vertex buffer. Keep each joint's slices local so a raised foot
        // cannot expand the bounds of its neighbour. The player's indices
        // stay unchanged.
        let mut groups = vec![Vec::new(); rig.bones.len()];
        let used = source.surface_vertices();
        for (i, w) in rig.skin.iter().enumerate().take(fitted.len()) {
            if !used[i] {
                continue;
            }
            if let Some((j, _)) = w.dominant() {
                groups[j as usize].push(i as u32);
            }
        }
        let mut order = Vec::with_capacity(fitted.len());
        let mut blocks = Vec::new();
        for mut group in groups {
            group.sort_unstable_by(|&a, &b| fitted[a as usize][1].total_cmp(&fitted[b as usize][1]));
            for indices in group.chunks(BLOCK) {
                let mut lo = [f32::INFINITY; 3];
                let mut hi = [f32::NEG_INFINITY; 3];
                for &idx in indices {
                    let p = fitted[idx as usize];
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                let mut joints = Vec::new();
                let mut seen = [false; MAX_BONES];
                for (j, _) in indices.iter().flat_map(|&idx| rig.skin[idx as usize].iter()) {
                    if let Some(slot) = seen.get_mut(j as usize) {
                        if !std::mem::replace(slot, true) {
                            joints.push(j);
                        }
                    }
                }
                let start = order.len();
                order.extend_from_slice(indices);
                blocks.push(Block { indices: start..order.len(), lo, hi, joints });
            }
        }
        blocks.sort_by(|a, b| a.lo[1].total_cmp(&b.lo[1]));
        let paws = rig.paw_vertices(&used);
        let walk_fit = rig.soles(source, nodes, paws.as_ref(), |i| fitted[i][1]);
        Self { fitted, skin: rig.skin.clone(), joints: rig.bones.len(), order, blocks, paws, walk_fit }
    }

    pub fn walk_fit(&self) -> WalkFit {
        self.walk_fit
    }

    /// Lowest point of this posed skin projected along a unit up vector in
    /// model space. Hosts can account for a second tilt after posing the body.
    pub fn projected_minimum(&self, up: V, palette: &[Transform]) -> Option<f32> {
        if palette.len() != self.joints || !all_finite(up) {
            return None;
        }
        let rows = heights(up, palette);
        let mut low = f32::INFINITY;
        for block in &self.blocks {
            // The height of a skinned point is a convex combination of
            // heights. Include the weight normalization tolerance (1e-5).
            if low.is_finite()
                && block.joints.iter().all(|&j| {
                    let bound = rows[j as usize].lower_bound(block);
                    bound - 0.00002 * (1. + bound.abs()) > low
                })
            {
                continue;
            }
            for &idx in &self.order[block.indices.clone()] {
                let i = idx as usize;
                low = low.min(height(&rows, self.fitted[i], &self.skin[i]));
            }
        }
        low.is_finite().then_some(low)
    }
}

impl Rig {
    /// Prepare once per fitted skin. A GroundSurface already caches this.
    pub fn walk_fit(&self, source: &SourceMesh, nodes: &[SpineNode]) -> WalkFit {
        if !self.procedural || self.feet.len() != 4 || self.walk_cycle().is_none() || nodes == source.rest {
            return WalkFit::default();
        }
        let paws = self.paw_vertices(&source.surface_vertices());
        self.soles(source, nodes, paws.as_ref(), |i| source.fitted_position(source.vertices[i], nodes)[1])
    }

    fn soles(
        &self,
        source: &SourceMesh,
        nodes: &[SpineNode],
        paws: Option<&[Vec<usize>; 2]>,
        fitted_y: impl Fn(usize) -> f32,
    ) -> WalkFit {
        let Some(paws) = paws.filter(|_| nodes != source.rest && self.walk_cycle().is_some()) else {
            return WalkFit::default();
        };
        let mut soles = [[f32::INFINITY; 2]; 4];
        for &i in paws.iter().flatten() {
            let Some((j, _)) = self.skin[i].dominant() else { continue };
            let Some(k) = self.feet.iter().position(|&foot| foot == j) else { continue };
            soles[k][0] = soles[k][0].min(source.vertices[i][1]);
            soles[k][1] = soles[k][1].min(fitted_y(i));
        }
        WalkFit(soles.iter().flatten().all(|v| v.is_finite()).then_some(soles))
    }

    // Use only captured legs, never an arbitrary low point such as a tail,
    // a hand, or a creator's custom joint with a similar name.
    fn paw_vertices(&self, used: &[bool]) -> Option<[Vec<usize>; 2]> {
        if !self.procedural || self.feet.len() != 4 {
            return None;
        }
        let mut ends: [u16; 4] = self.feet.as_slice().try_into().ok()?;
        let z = |i: u16| self.bones[i as usize].position[2];
        ends.sort_by(|&a, &b| z(a).total_cmp(&z(b)));
        let span = z(ends[3]) - z(ends[0]);
        if span <= 1e-5 || z(ends[2]) - z(ends[1]) < span * 0.5 {
            return None;
        }
        let mut points: [Vec<usize>; 2] = Default::default();
        let mut found = [false; 4];
        for (i, w) in self.skin.iter().enumerate() {
            if !used[i] {
                continue;
            }
            let (j, _) = w.dominant()?;
            if let Some(k) = ends.iter().position(|&f| f == j) {
                found[k] = true;
                points[k / 2].push(i);
            }
        }
        found.into_iter().all(|f| f).then_some(points)
    }

    /// Fitting the same skin to an older or pregnant spine can lift an
    /// entire pair of paws. Pitch about the body until the current front
    /// and rear stance paws meet the same plane. Both swing paws stay free.
    pub(crate) fn balance_stance(
        &self,
        source: &SourceMesh,
        nodes: &[SpineNode],
        activity: AnimationActivity,
        time: f32,
        posed: Option<(&GroundSurface, &[Transform])>,
        rotation: &mut V,
    ) {
        if !matches!(activity, AnimationActivity::Idle | AnimationActivity::Moving)
            || !self.procedural
            || self.feet.len() != 4
        {
            return;
        }
        let prepared = posed
            .filter(|(surface, palette)| surface.fitted.len() == self.skin.len() && palette.len() == self.bones.len());
        let scratch;
        let paws = if let Some((surface, _)) = prepared {
            &surface.paws
        } else {
            scratch = self.paw_vertices(&source.surface_vertices());
            &scratch
        };
        let Some(paws) = paws else { return };
        // A manually keyed wave or grip can intentionally lift a foot.
        // Use the neutral stance for those and apply the actual pose later.
        let sampled;
        let moving = activity == AnimationActivity::Moving;
        let palette: &[Transform] = if !moving {
            &[]
        } else if let Some((_, p)) = prepared {
            p
        } else {
            let fit = self.soles(source, nodes, Some(paws), |i| source.fitted_position(source.vertices[i], nodes)[1]);
            sampled = self.fitted_palette(&self.rest(source, nodes), activity, time, 0., 0., fit);
            &sampled
        };
        let mut turn = *rotation;
        // Re-evaluate after tilting. A different toe may be supporting the pad.
        for _ in 0..3 {
            let q = quat_from_euler_xyz(turn);
            let [x, y, z, w] = q;
            let up = quat_rotate([-x, -y, -z, w], [0., 1., 0.]);
            let rows = heights(up, palette);
            let mut pair = [[0., f32::INFINITY, 0.]; 2];
            for (indices, foot) in paws.iter().zip(&mut pair) {
                let mut low = f32::INFINITY;
                for &i in indices {
                    let p = match prepared {
                        Some((s, _)) => s.fitted[i],
                        None => source.fitted_position(source.vertices[i], nodes),
                    };
                    let y = if rows.is_empty() { dot(p, up) } else { height(&rows, p, &self.skin[i]) };
                    if y >= low {
                        continue;
                    }
                    low = y;
                    let world = if palette.is_empty() {
                        p
                    } else {
                        self.skin[i].iter().fold([0.; 3], |v, (j, w)| add(v, scale(palette[j as usize].point(p), w)))
                    };
                    *foot = quat_rotate(q, world);
                }
            }
            let d = sub(pair[1], pair[0]);
            if d[2] <= 1e-5 {
                return;
            }
            let angle = d[1].atan2(d[2]);
            if !angle.is_finite() || (turn[0] + angle - rotation[0]).abs() > 0.35 {
                // Leave a deliberate rear-up or a nearly vertical model alone.
                return;
            }
            turn[0] += angle;
            if angle.abs() < 1e-6 {
                break;
            }
        }
        rotation[0] = turn[0];
    }

    pub(crate) fn support(
        &self,
        source: &SourceMesh,
        nodes: &[SpineNode],
        up: V,
        activity: AnimationActivity,
        time: f32,
        posed: Option<(&GroundSurface, &[Transform])>,
    ) -> f32 {
        if let Some(low) = posed
            .filter(|(s, _)| s.fitted.len() == self.skin.len() && Arc::ptr_eq(&s.skin, &self.skin))
            .and_then(|(s, palette)| s.projected_minimum(up, palette))
        {
            return low;
        }
        let moving = matches!(
            activity,
            AnimationActivity::Moving | AnimationActivity::Signaling | AnimationActivity::Interacting
        );
        let rows = if moving {
            let grip = if activity == AnimationActivity::Interacting { 0.8 } else { 0. };
            let fit = self.walk_fit(source, nodes);
            heights(up, &self.fitted_palette(&self.rest(source, nodes), activity, time, grip, 0., fit))
        } else {
            vec![]
        };
        let unchanged = nodes == source.rest;
        let used = source.surface_vertices();
        source
            .vertices
            .iter()
            .zip(self.skin.iter())
            .zip(used)
            .filter(|(_, visible)| *visible)
            .map(|((&p, w), _)| {
                let q = if unchanged { p } else { source.fitted_position(p, nodes) };
                if rows.is_empty() {
                    dot(q, up)
                } else {
                    height(&rows, q, w)
                }
            })
            .fold(f32::INFINITY, f32::min)
    }
}
