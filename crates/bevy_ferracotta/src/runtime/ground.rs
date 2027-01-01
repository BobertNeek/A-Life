//! Optional downward ground probes. The game owns all terrain and physics.
//! A probe is used only for local visual IK, never for locomotion decisions.
use super::*;

#[derive(Debug, Clone, Copy)]
pub struct GroundHit {
    pub height: f32,
    pub normal: Vec3,
}

/// Supply an immutable sampler in *world* coordinates. A miss leaves that
/// limb on its authored trajectory. Replacing the sampler also refreshes a
/// paused actor. Keep callbacks cheap and free of side effects.
#[derive(Component, Clone)]
pub struct CreatureGround(Arc<dyn Fn(Vec3) -> Option<GroundHit> + Send + Sync>);

impl CreatureGround {
    pub fn new(probe: impl Fn(Vec3) -> Option<GroundHit> + Send + Sync + 'static) -> Self {
        Self(Arc::new(probe))
    }

    /// Downward rays against a small static triangle soup. Large landscapes
    /// should use their own spatial index through `new`.
    pub fn triangles(tris: Vec<[Vec3; 3]>) -> Self {
        Self::new(move |p| {
            let mut best = None;
            for &[a, b, c] in &tris {
                let mut normal = (b - a).cross(c - a).normalize_or_zero();
                if normal.y.abs() < 1.0e-5_f32 {
                    continue;
                }
                let y = a.y - (p.xz() - a.xz()).dot(normal.xz()) / normal.y;
                if y > p.y || best.is_some_and(|h: GroundHit| h.height >= y) {
                    continue;
                }
                let point = Vec3::new(p.x, y, p.z);
                if [(a, b), (b, c), (c, a)].iter().any(|&(i, j)| (j - i).cross(point - i).dot(normal) < -1.0e-5_f32) {
                    continue;
                }
                if normal.y < 0. {
                    normal = -normal;
                }
                best = Some(GroundHit { height: y, normal });
            }
            best
        })
    }

    pub fn probe(&self, origin: Vec3) -> Option<GroundHit> {
        (self.0)(origin).filter(|hit| hit.height.is_finite() && hit.normal.is_finite() && hit.normal.y > 0.01)
    }
}

// Hold the contact point in world space during stance, releasing smoothly on
// toe-off. Large corrections indicate a cut, teleport or a new stride.
fn anchor(previous: Option<Vec3>, tip: Vec3, lift: f32, scale: f32) -> Option<Vec3> {
    if lift > 0.06 * scale {
        return None;
    }
    let Some(at) = previous.filter(|p| p.distance(tip) < 0.18 * scale) else {
        return (lift <= 0.022 * scale).then_some(tip);
    };
    Some(at.lerp(tip, ((lift / scale - 0.022) / 0.038).clamp(0., 1.)))
}

#[test]
fn stance_locks_only_until_lift_or_discontinuity() {
    let p = Some(Vec3::ZERO);
    assert_eq!(anchor(p, Vec3::X * 0.04, 0., 1.), p);
    assert_eq!(anchor(p, Vec3::X * 0.04, 0.09, 1.), None);
    assert_eq!(anchor(p, Vec3::X, 0., 1.), Some(Vec3::X));
}

pub(super) fn plant(
    bp: &CreatureBlueprint,
    pose: &mut SolvedCreaturePose,
    driver: &CreatureAnimationDriver,
    owner: &GlobalTransform,
    ground: &CreatureGround,
    stance: &mut HashMap<PartKey, Vec3>,
) -> HashMap<PartKey, Quat> {
    let model = owner.affine() * visual_transform(driver, pose).compute_affine();
    let mut feet = HashMap::new();
    if model.matrix3.determinant().abs() < 1.0e-8_f32 || driver.activity == AnimationActivity::Sleeping {
        stance.clear();
        return feet;
    }
    let inv = model.inverse();
    let up = model.transform_vector3(Vec3::Y).length();
    for limb in &mut pose.limbs {
        if limb.role != PartRole::LocomotionLimb {
            continue;
        }
        let Some(att) = bp.attachments.iter().find(|a| a.id == limb.attachment_id) else { continue };
        let Some(chain) = &att.limb_chain else { continue };
        let Some(tip) = limb.joints.last() else { continue };
        let world = model.transform_point3(Vec3::from_array(*tip));
        let key = PartKey::Part(limb.attachment_id, limb.mirrored);
        let scale = att.scale.iter().sum::<f32>() / 3.;
        let lengths: Vec<_> = chain.segments.iter().map(|s| (s.length * scale).max(0.03)).collect();
        let radius = chain.segments.last().map_or(0., |s| s.end_radius * scale);
        let lift = if driver.activity == AnimationActivity::Moving {
            (tip[1] + pose.root_y_offset - radius - driver.ground_y).max(0.) * up
        } else {
            0.
        };
        let prior = stance.remove(&key);
        let lock = if driver.activity == AnimationActivity::Moving && !driver.paused {
            anchor(prior, world, lift, up)
        } else {
            None
        };
        let world = lock.unwrap_or(world);
        let Some(hit) = ground.probe(world + Vec3::Y * up * 0.58) else { continue };
        if let Some(at) = lock {
            stance.insert(key, at);
        }
        let y = hit.height + radius * up + lift;
        let target = inv.transform_point3(Vec3::new(world.x, y, world.z));
        let mut pole = chain.pole_dir;
        if limb.mirrored {
            pole[0] *= -1.;
        }
        limb.joints = ferracotta_core::solve_leg_chain(
            &att.part_id,
            limb.joints[0],
            &lengths,
            target.to_array(),
            pole,
            limb.mirrored,
            8,
        );
        let local = (model.matrix3.transpose() * hit.normal).normalize_or(Vec3::Y);
        feet.insert(
            PartKey::Part(att.id, limb.mirrored),
            Quat::from_rotation_arc(Vec3::Y, local) * driver.foot_rotation,
        );
    }
    feet
}

#[test]
fn feet_hit_a_ramp_independently_and_a_miss_is_safe() {
    let ramp =
        CreatureGround::triangles(vec![[Vec3::new(-2., -0.4, -2.), Vec3::new(2., 0.4, -2.), Vec3::new(0., 0., 2.)]]);
    assert!(ramp.probe(Vec3::new(3., 1., 0.)).is_none());
    let bp = CreatureBlueprint::preset_biped();
    let driver = CreatureAnimationDriver::default();
    let mut pose = solve_creature_pose(&bp, driver.activity, 0., 0., 0.);
    let feet = plant(&bp, &mut pose, &driver, &GlobalTransform::IDENTITY, &ramp, &mut HashMap::new());
    assert_eq!(feet.len(), 2);
    for (&key, &rot) in &feet {
        let PartKey::Part(id, mirrored) = key else { unreachable!() };
        assert!((rot * Vec3::Y).x < -0.1);
        let p =
            pose.limbs.iter().find(|l| l.attachment_id == id && l.mirrored == mirrored).unwrap().joints.last().unwrap();
        let leg = bp.attachments.iter().find(|a| a.id == id).unwrap();
        let paw = leg.limb_chain.as_ref().unwrap().segments.last().unwrap();
        let bottom = p[1] + pose.root_y_offset - paw.end_radius;
        assert!((bottom - p[0] * 0.2).abs() < 0.005, "foot at {p:?}, bottom {bottom}");
    }
}

#[test]
fn ground_plant_preserves_insect_arthropod_arch_on_uneven_terrain() {
    use ferracotta_core::SymmetryMode;
    let ramp =
        CreatureGround::triangles(vec![[Vec3::new(-2., -0.4, -2.), Vec3::new(2., 0.4, -2.), Vec3::new(0., 0., 2.)]]);
    let catalog = ferracotta_core::PartCatalog::starter_library();
    let mut bp = CreatureBlueprint::preset_blank();
    let desc = catalog.get("leg-insect").unwrap();
    let leg_id = ferracotta_core::topology::place(
        &mut bp,
        desc,
        None,
        ferracotta_core::AttachmentAnchor::SdfSurface {
            spine_segment: 1,
            t: 0.4,
            radial_dir: [1., -0.2, 0.],
            embed_depth: desc.default_embed_depth,
        },
        SymmetryMode::BilateralX,
    )
    .unwrap();
    let driver = CreatureAnimationDriver::default();
    let mut pose = solve_creature_pose(&bp, driver.activity, 0., 0., 0.);
    let feet = plant(&bp, &mut pose, &driver, &GlobalTransform::IDENTITY, &ramp, &mut HashMap::new());
    assert_eq!(feet.len(), 2);
    let right = pose.limbs.iter().find(|l| l.attachment_id == leg_id && !l.mirrored).unwrap();
    assert_eq!(right.joints.len(), 4);
    assert!(right.joints[1][0] > right.joints[0][0] + 0.08, "arthropod knee lost outward arch: {:?}", right.joints);
    assert!(right.joints[2][0] > right.joints[0][0] + 0.05, "arthropod ankle kinked inward: {:?}", right.joints);
    let tip = right.joints.last().unwrap();
    let r = desc.default_limb_chain.as_ref().unwrap().segments.last().unwrap().end_radius;
    let bottom = tip[1] + pose.root_y_offset - r;
    assert!((bottom - tip[0] * 0.2).abs() < 0.005, "insect foot bottom {bottom} off ramp {}", tip[0] * 0.2);
}
