use super::*;
use bevy::{
    camera::visibility::NoAutoAabb,
    ecs::system::SystemParam,
    mesh::skinning::SkinnedMeshInverseBindposes,
    render::{batching::NoAutomaticBatching, view::NoIndirectDrawing},
};
use ferracotta_core::{CoatAppearance, EndEffectorKind, SurfaceTexture};

#[derive(Clone, PartialEq)]
pub(super) enum Finish {
    Coat(Handle<CreatureSurfaceMaterial>),
    Hard(Handle<StandardMaterial>),
}

type Finishes = [ferracotta_core::FinishSettings; 12];
type ShellKey = (SurfaceTexture, u32, bool, [u32; 32], [u8; 3], ferracotta_core::FinishSettings);

#[derive(Resource, Default)]
pub(super) struct Materials {
    surface: HashMap<(SurfaceTexture, u32, Finishes), Handle<CreatureSurfaceMaterial>>,
    shell: HashMap<ShellKey, Option<Handle<CreatureFurShellMaterial>>>,
}

#[derive(SystemParam)]
pub(super) struct Baker<'w, 's> {
    finishes: Local<'s, Finishes>,
    commands: Commands<'w, 's>,
    library: Res<'w, CreatureTextureLibrary>,
    registry: Res<'w, CreaturePartRegistry>,
    server: Res<'w, AssetServer>,
    cache: ResMut<'w, CreatureMeshCache>,
    meshes: ResMut<'w, Assets<Mesh>>,
    palettes: ResMut<'w, Materials>,
    binds: ResMut<'w, skin::Bindings>,
    bind_assets: ResMut<'w, Assets<SkinnedMeshInverseBindposes>>,
    surfaces: ResMut<'w, Assets<CreatureSurfaceMaterial>>,
    furs: ResMut<'w, Assets<CreatureFurShellMaterial>>,
}

impl Baker<'_, '_> {
    fn surface(&mut self, c: &CoatAppearance) -> Finish {
        let key = (c.surface, c.fur_fluff.to_bits(), *self.finishes);
        if self.palettes.surface.len() >= 128 {
            self.palettes.surface.clear();
        }
        let mat =
            self.palettes.surface.entry(key).or_insert_with(|| {
                crate::textures::styled_surface(c, &self.finishes, &self.library, &mut self.surfaces)
            });
        Finish::Coat(mat.clone())
    }
    fn shell_material(
        &mut self,
        c: &CoatAppearance,
        clear: [Vec4; 8],
        instanced: bool,
    ) -> Option<Handle<CreatureFurShellMaterial>> {
        let finish = self.finishes[c.surface as usize];
        let key = (
            c.surface,
            c.fur_fluff.to_bits(),
            instanced,
            std::array::from_fn(|i| clear[i / 4][i % 4].to_bits()),
            c.accent_rgb,
            finish,
        );
        if self.palettes.shell.len() >= 128 {
            self.palettes.shell.clear();
        }
        self.palettes
            .shell
            .entry(key)
            .or_insert_with(|| {
                let handle = create_fur_shell_material(c, clear, &self.library, &mut self.furs)?;
                let mat = &mut self.furs.get_mut(&handle)?.extension;
                mat.fur_params.x *= 1. + finish.depth as f32 * 0.12;
                mat.fur_params.y *= 2f32.powf(-finish.size as f32 / 4.);
                mat.fur_style.z *= 1. + finish.gloss as f32 * 0.1;
                if instanced {
                    mat.fur_params.w = -(FUR_SHELL_LAYERS as f32);
                }
                Some(handle)
            })
            .clone()
    }

    fn finish(&mut self, att: &ferracotta_core::ModularAttachment, c: &CoatAppearance) -> (Finish, bool) {
        let id = att.part_id.as_str();
        let lib = &*self.library;
        let surface_override = att.design.surface.is_some();
        let can_grow = att.limb_chain.is_some() && !matches!(id, "tail-fin" | "arm-flipper")
            || matches!(
                id,
                "mouth-snout"
                    | "mouth-kit"
                    | "mouth-whisker"
                    | "tuft-forelock"
                    | "tuft-bib"
                    | "ear-brush"
                    | "ear-pointed"
                    | "ear-floppy"
                    | "ear-round"
                    | "ear-bear"
                    | "ear-fennec"
                    | "ear-tuft"
                    | "wing-feathered"
            )
            || att.design.source.is_some();
        if matches!(id, "shell-kiln" | "glow-bulb") {
            return (self.surface(c), false);
        }
        let mat = if att.role == PartRole::VisionOrgan {
            &lib.eye_gloss_material
        } else if surface_override {
            return (self.surface(c), true);
        } else if id.starts_with("slime-") {
            &lib.slime_gloss_material
        } else if id.starts_with("horn-")
            || id.starts_with("shell-")
            || id.starts_with("armor-")
            || matches!(
                id,
                "arm-pincer"
                    | "leg-insect"
                    | "tail-club"
                    | "mouth-beak"
                    | "mouth-mandibles"
                    | "crest-dorsal"
                    | "foot-hoof"
                    | "foot-talon"
            )
        {
            &lib.keratin_material
        } else if matches!(id, "mouth-grazer" | "mouth-fangs") {
            return (self.surface(c), false);
        } else if matches!(id, "nose-button" | "nose-pig") {
            &lib.wet_nose_material
        } else {
            return (self.surface(c), can_grow);
        };
        (Finish::Hard(mat.clone()), false)
    }

    fn piece(
        &mut self,
        root: Entity,
        old: &mut HashMap<PartKey, Piece>,
        key: PartKey,
        scene: bool,
        skin: bool,
    ) -> Piece {
        if let Some(piece) = old.remove(&key) {
            if piece.scene == scene && piece.skin.is_some() == skin {
                return piece;
            }
            self.commands.entity(piece.entity).despawn();
        }
        let mut e = self.commands.spawn((Transform::default(), Visibility::default(), ChildOf(root)));
        match key {
            PartKey::Body => {
                e.insert(CreatureBodyMesh);
            }
            PartKey::Region(attachment_id) => {
                e.insert(CreatureAttachmentMesh { attachment_id, mirrored: false });
            }
            PartKey::Part(attachment_id, mirrored) | PartKey::Jaw(attachment_id, mirrored) => {
                e.insert(CreatureAttachmentMesh { attachment_id, mirrored });
                if matches!(key, PartKey::Jaw(..)) {
                    e.insert(CreatureJawMesh);
                }
            }
        }
        Piece {
            entity: e.id(),
            mesh: None,
            skin: None,
            shells: Vec::new(),
            rest: Transform::default(),
            follow: None,
            style: None,
            mounted: false,
            scene,
        }
    }

    fn bind(&mut self, piece: &mut Piece, points: Vec<Vec3>, tip: Option<EndEffectorKind>) {
        piece.skin = Some(skin::Skin::bind(
            piece.skin.take(),
            piece.entity,
            points,
            tip,
            &mut self.commands,
            &mut self.binds,
            &mut self.bind_assets,
        ));
    }

    fn install(
        &mut self,
        piece: &mut Piece,
        mesh: Handle<Mesh>,
        style: Finish,
        shell: Option<Handle<CreatureFurShellMaterial>>,
        layers: u32,
        instanced: bool,
    ) {
        let mut entity = self.commands.entity(piece.entity);
        if piece.mesh.as_ref() != Some(&mesh) {
            entity.insert(Mesh3d(mesh.clone()));
            piece.mesh = Some(mesh.clone());
        }
        if piece.style.as_ref() != Some(&style) {
            match &style {
                Finish::Coat(mat) => {
                    entity.remove::<MeshMaterial3d<StandardMaterial>>().insert(MeshMaterial3d(mat.clone()));
                }
                Finish::Hard(mat) => {
                    entity.remove::<MeshMaterial3d<CreatureSurfaceMaterial>>().insert(MeshMaterial3d(mat.clone()));
                }
            }
            piece.style = Some(style);
        }

        let n = if shell.is_none() || layers == 0 {
            0
        } else if instanced {
            1
        } else {
            layers as usize
        };
        while piece.shells.len() > n {
            self.commands.entity(piece.shells.pop().unwrap()).despawn();
        }
        let Some(mat) = shell else { return };
        for i in 0..n {
            // Direct draws pack the layer count above bit 16 and the 1-based
            // index below it, so the shader spaces any tier evenly at
            // (i + 1) / layers instead of truncating against 20.
            let tag = if instanced { layers } else { (layers << 16) | (i + 1) as u32 };
            let mut layer = if let Some(&e) = piece.shells.get(i) {
                self.commands.entity(e)
            } else {
                let layer = self.commands.spawn((NotShadowCaster, Transform::default(), ChildOf(piece.entity)));
                piece.shells.push(layer.id());
                layer
            };
            layer.insert((MeshTag::new(tag), Mesh3d(mesh.clone()), MeshMaterial3d(mat.clone())));
            if let Some(skin) = &piece.skin {
                // The shell is a child of the visible surface. It uses the same joint palette.
                layer.insert((skin.bones.clone(), NoAutoAabb, skin.bounds));
            }
            if instanced {
                layer.insert((shells::Layers(layers), NoAutomaticBatching));
            } else {
                layer.remove::<(shells::Layers, NoAutomaticBatching)>();
            }
        }
    }
}

fn clearance(bp: &CreatureBlueprint, sdf: &SpineSdf, pose: &SolvedCreaturePose) -> [Vec4; 8] {
    let mut spheres = [Vec4::ZERO; 8];
    let mut next = spheres.iter_mut();
    for role in [PartRole::Mouth, PartRole::ChemicalSensor, PartRole::VisionOrgan] {
        for att in bp.attachments.iter().filter(|a| a.role == role) {
            let (r, lo, hi) = match role {
                PartRole::VisionOrgan if att.part_id == "eye-dewdrop" => (0.102, 0.035, 0.198),
                PartRole::VisionOrgan if att.part_id == "eye-compound" => (0.068, 0.032, 0.13),
                PartRole::Mouth if att.part_id == "mouth-underbite" => (0.125, 0.044, 0.24),
                PartRole::Mouth if matches!(att.part_id.as_str(), "mouth-kit" | "mouth-whisker" | "mouth-skipper") => {
                    (0.114, 0.044, 0.212)
                }
                PartRole::Mouth if matches!(att.part_id.as_str(), "mouth-fangs" | "mouth-grazer") => {
                    (0.095, 0.044, 0.18)
                }
                PartRole::Mouth => (0.075, 0.044, 0.15),
                PartRole::ChemicalSensor if matches!(att.part_id.as_str(), "nose-pig" | "nose-trunk") => {
                    (0.068, 0.030, 0.13)
                }
                PartRole::ChemicalSensor => (0.044, 0.026, 0.085),
                _ => (0.052, 0.028, 0.105),
            };
            let radius = (r * att.scale.iter().sum::<f32>() / 3.).clamp(lo, hi);
            for pt in resolve_attachment_points(bp, sdf, pose, att) {
                let Some(s) = next.next() else { return spheres };
                *s = Vec3::from_array(pt.position).extend(radius);
            }
        }
    }
    spheres
}

type View<'a> = (&'a Camera, &'a GlobalTransform, Has<NoIndirectDrawing>, Has<StudioCamera>);

type RigInput<'a> = (
    Entity,
    &'a mut CreatureBlueprintComponent,
    &'a GlobalTransform,
    Option<&'a RenderTier>,
    Option<&'a mut CreatureVisualRig>,
    Option<Ref<'a, PlacementPreview>>,
    Has<CreatureBuildError>,
);

pub(super) fn sync_creature_blueprints(
    mut bake: Baker,
    config: Res<CreatureRuntimeConfig>,
    cameras: Query<View, With<Camera3d>>,
    mut query: Query<RigInput>,
) {
    bake.cache.finish_jobs(&mut bake.meshes);
    let active = || cameras.iter().filter(|(camera, ..)| camera.is_active);
    let instanced = active().next().is_some() && active().all(|(_, _, direct, _)| direct);
    for (owner, mut component, world, quality, mut previous, preview, rejected) in &mut query {
        if rejected && !component.is_changed() && !component.dirty {
            continue;
        }
        let mut tier = quality.copied().unwrap_or_default();
        if tier == RenderTier::Auto {
            let distance = active()
                .filter(|(_, _, _, preview)| !preview)
                .map(|(_, view, _, _)| view.translation().distance(world.translation()))
                .reduce(f32::min)
                .unwrap_or(1.);
            tier = RenderTier::choose(distance, previous.as_ref().map(|r| r.tier));
        }
        let settings = tier.config(config.mesh_config);
        let same = previous.as_ref().is_some_and(|r| {
            r.config == settings && r.tier == tier && r.instanced == instanced && r.previewing == preview.is_some()
        });
        if same
            && !component.is_changed()
            && !component.dirty
            && !bake.registry.is_changed()
            && !preview.as_ref().is_some_and(|p| p.is_changed())
        {
            continue;
        }
        let base = &component.blueprint;
        let bp = preview.as_ref().map_or(base, |p| p.0.as_ref());
        if let Err(error) = bp.validate() {
            error!("Ignored invalid creature {owner}: {error}");
            component.bypass_change_detection().dirty = false;
            bake.commands.entity(owner).insert(CreatureBuildError(error));
            continue;
        }
        if rejected {
            bake.commands.entity(owner).remove::<CreatureBuildError>();
        }
        let digest = bp.visual_digest();
        if same && previous.as_ref().is_some_and(|r| r.last_digest == digest) && !bake.registry.is_changed() {
            component.bypass_change_detection().dirty = false;
            continue;
        }
        // A moving socket should not start a torso bake on every pointer
        // event. Preview the attachment against the current torso and fuse
        // its shoulder or hip on commit, even for an identical final pose.
        let sdf = SpineSdf::from_blueprint(base);
        let defer = previous.is_some() && matches!(tier, RenderTier::Studio | RenderTier::Interactive);
        let cache = &mut *bake.cache;
        let mut regions = HashMap::new();
        let body = if base.design.regions.is_empty() {
            // Weight painting uses a temporary false-colour preview. The
            // source card is never recoloured and never saved with this overlay.
            cache.body(if bp.design.rig.is_some() { bp } else { base }, &sdf, settings, &mut bake.meshes, defer)
        } else if let Some(mut pieces) =
            cache.fitted(base, if preview.is_some() { base.visual_digest() } else { digest }, &mut bake.meshes, defer)
        {
            let Some(body) = pieces.remove(&None) else {
                component.bypass_change_detection().dirty = false;
                bake.commands.entity(owner).insert(CreatureBuildError(ferracotta_core::BlueprintError::InvalidSource));
                continue;
            };
            regions = pieces;
            Some(body)
        } else {
            None
        };
        let Some(body) = body else {
            component.bypass_change_detection().dirty = true;
            continue;
        };
        let root = previous.as_ref().map(|r| r.root).unwrap_or_else(|| {
            bake.commands
                .spawn((Name::new("CreatureVisualRoot"), Transform::default(), Visibility::default(), ChildOf(owner)))
                .id()
        });
        let mut old = previous.as_mut().map(|rig| std::mem::take(&mut rig.parts)).unwrap_or_default();
        let mut parts = HashMap::with_capacity(bp.attachments.len() * 2 + 1);
        let mut piece = bake.piece(root, &mut old, PartKey::Body, false, true);
        let body_entity = piece.entity;
        let spine: Vec<_> = sdf.nodes().iter().map(|n| Vec3::from_array(n.position)).collect();
        let pose = solve_creature_pose(bp, AnimationActivity::Idle, 0.0, 0.0, 0.0);
        let palette = if let Some((rig, src)) = bp.design.rig.as_deref().zip(bp.design.source.as_deref()) {
            rig.rest(src, sdf.nodes()).into_iter().map(Vec3::from_array).collect()
        } else {
            let mut points = spine.clone();
            points.extend(pose.limbs.iter().map(|l| Vec3::from_array(l.joints[0])));
            points
        };
        bake.bind(&mut piece, palette, None);
        if let Some(skin) = &mut piece.skin {
            if let Some((rig, src)) = bp.design.rig.as_deref().zip(bp.design.source.as_deref()) {
                skin.ground = Some(Arc::new(ferracotta_core::rig::GroundSurface::new(rig, src, sdf.nodes())));
            }
            skin.sockets = pose
                .limbs
                .iter()
                .map(|l| (Vec3::from_array(l.joints[1]) - Vec3::from_array(l.joints[0])).normalize_or(Vec3::NEG_Y))
                .collect();
        }
        *bake.finishes = bp.design.style.finishes;
        let finish = bake.surface(&bp.coat);
        let painted_coat = |mut loft: CoatAppearance, target: Option<u32>| {
            if !crate::mesh_convert::lofted(loft.surface) {
                let patch = bp
                    .design
                    .style
                    .order
                    .iter()
                    .rev()
                    .map(|&i| i as usize)
                    .filter(|&i| !bp.design.style.hidden[i])
                    .flat_map(|i| bp.design.layer(i).iter().rev())
                    .filter(|s| s.target.map(|(id, _)| id) == target)
                    .find_map(|s| match s.kind {
                        ferracotta_core::BrushKind::Material(m, _) if crate::mesh_convert::lofted(m) => Some(m),
                        _ => None,
                    });
                if let Some(m) = patch {
                    loft.surface = m;
                    loft.fur_fluff = loft.fur_fluff.max(0.52);
                }
            }
            loft
        };
        let loft = painted_coat(bp.coat, None);
        let fur =
            if tier.layers() > 0 { bake.shell_material(&loft, clearance(bp, &sdf, &pose), instanced) } else { None };
        bake.install(&mut piece, body, finish, fur, tier.layers(), instanced);
        let shared = piece.skin.as_ref().filter(|_| !regions.is_empty()).cloned();
        parts.insert(PartKey::Body, piece);

        for att in &bp.attachments {
            let id = &att.part_id;
            let coat = att.coat(&bp.coat);
            let (finish, grows) = bake.finish(att, &coat);
            if bp.design.region(att).is_some() {
                if let (Some(mesh), Some(skin)) = (regions.remove(&Some(att.id)), shared.as_ref()) {
                    let key = PartKey::Region(att.id);
                    let mut piece = bake.piece(root, &mut old, key, false, true);
                    // Only the torso owns the joints. This gives both sides
                    // of each cut identical deformation, including fur.
                    piece.skin = Some(skin.clone());
                    bake.commands.entity(piece.entity).insert((skin.bones.clone(), NoAutoAabb, skin.bounds));
                    let fur = if grows && tier.layers() > 0 {
                        bake.shell_material(&coat, clearance(bp, &sdf, &pose), instanced)
                    } else {
                        None
                    };
                    bake.install(&mut piece, mesh, finish, fur, tier.layers(), instanced);
                    parts.insert(key, piece);
                }
                continue;
            }
            let furry = grows && tier.layers() > 0;
            let fur = if furry && att.design.source.is_none() {
                bake.shell_material(&coat, [Vec4::ZERO; 8], instanced)
            } else {
                None
            };
            if let Some(chain) = &att.limb_chain {
                let scale = att.scale.iter().sum::<f32>() / 3.;
                for limb in pose.limbs.iter().filter(|l| l.attachment_id == att.id) {
                    let mesh = bake.cache.limb(att, chain, &limb.joints, limb.mirrored, &coat, &mut bake.meshes);
                    let key = PartKey::Part(att.id, limb.mirrored);
                    let mut piece = bake.piece(root, &mut old, key, false, true);
                    bake.bind(
                        &mut piece,
                        limb.joints.iter().copied().map(Vec3::from_array).collect(),
                        Some(chain.end_effector),
                    );
                    if let Some(skin) = &mut piece.skin {
                        skin.radius = chain.segments.last().map_or(0., |s| s.end_radius * scale);
                        if let Some(tip) = att.design.tip_transform {
                            skin.radius *= tip.scale;
                            skin.tip_rotation = Quat::from_array(tip.rotation(limb.mirrored));
                        }
                        skin.flat_foot = att.role == PartRole::LocomotionLimb
                            && matches!(
                                chain.end_effector,
                                EndEffectorKind::Paw
                                    | EndEffectorKind::Hoof
                                    | EndEffectorKind::Talon
                                    | EndEffectorKind::Webbed
                                    | EndEffectorKind::Pad
                                    | EndEffectorKind::Flipper
                            );
                    }
                    bake.install(&mut piece, mesh, finish.clone(), fur.clone(), tier.layers() / 2, instanced);
                    parts.insert(key, piece);
                }
                continue;
            }
            let mounted = bp.is_limb_mounted(att);
            let points: Vec<_> = resolve_attachment_points(bp, &sdf, &pose, att)
                .into_iter()
                .map(|p| (p.position, p.normal, p.mirrored))
                .collect();
            let external = bake.registry.catalog.get(id).and_then(|d| d.external_asset.clone());
            for (position, normal, mirrored) in points {
                let key = PartKey::Part(att.id, mirrored);
                let mut piece = bake.piece(root, &mut old, key, external.is_some(), false);
                piece.rest = attachment_transform(att, position, normal, mirrored);
                piece.mounted = mounted;
                piece.follow = (!mounted).then(|| {
                    let root_p = resolve_attachment_root_position(bp, &sdf, &pose, att, mirrored).unwrap_or(position);
                    sdf.sample(root_p)
                });
                if let Some(path) = &external {
                    bake.commands
                        .entity(piece.entity)
                        .insert(WorldAssetRoot(bake.server.load(GltfAssetLabel::Scene(0).from_asset(path.clone()))));
                } else {
                    let mesh = bake.cache.accessory(id, att.role, mirrored, &coat, Some((att, bp)), &mut bake.meshes);
                    let changed = piece.mesh.as_ref() != Some(&mesh);
                    let fur = if furry && att.design.source.is_some() {
                        let mut surface = painted_coat(coat, Some(att.id));
                        let mut clear = [Vec4::ZERO; 8];
                        if crate::mesh_convert::lofted(surface.surface) {
                            // The shader samples bind-local vertices. Project the eye and
                            // muzzle cutouts into each sculpt's own attachment frame.
                            let inverse = piece.rest.compute_affine().inverse();
                            clear = clearance(bp, &sdf, &pose).map(|sphere| {
                                inverse
                                    .transform_point3(sphere.truncate())
                                    .extend(sphere.w / piece.rest.scale.min_element())
                            });
                            if att.design.palette.is_some() {
                                surface.fur_fluff *= 0.56;
                            }
                        }
                        bake.shell_material(&surface, clear, instanced)
                    } else {
                        fur.clone()
                    };
                    bake.install(&mut piece, mesh.clone(), finish.clone(), fur, tier.layers() / 2, instanced);
                    if att.role == PartRole::Mouth && att.design.source.is_none() {
                        if let Some(mesh) = bake.cache.jaw(att, mirrored, &coat, &mut bake.meshes) {
                            let key = PartKey::Jaw(att.id, mirrored);
                            let mut jaw = bake.piece(root, &mut old, key, false, false);
                            jaw.rest = piece.rest;
                            jaw.follow = piece.follow;
                            jaw.mounted = mounted;
                            bake.install(&mut jaw, mesh, finish.clone(), None, 0, instanced);
                            parts.insert(key, jaw);
                        }
                    }
                    if changed {
                        let mut entity = bake.commands.entity(piece.entity);
                        let imported = att.role == PartRole::VisionOrgan && att.design.source.is_some();
                        if imported
                            || matches!(
                                id.as_str(),
                                "eye-round" | "eye-slit" | "eye-wide" | "eye-cyclops" | "eye-ember" | "eye-dewdrop"
                            )
                        {
                            entity.insert(Eyelids { owner, open: mesh, imported, step: 0 });
                        } else {
                            entity.remove::<Eyelids>();
                        }
                    }
                }
                parts.insert(key, piece);
            }
        }
        for part in old.values() {
            bake.commands.entity(part.entity).despawn();
        }
        let rig = CreatureVisualRig {
            root,
            body_entity,
            tier,
            parts,
            spine,
            config: settings,
            instanced,
            previewing: preview.is_some(),
            last_digest: digest,
            last_driver: None,
            last_eye_override: None,
            had_ground: false,
            stance: Default::default(),
            since_pose: 0.,
            sleep: 0.,
            last_pose: None,
        };
        bake.commands.entity(owner).insert(rig);
        component.bypass_change_detection().dirty = false;
    }
}
