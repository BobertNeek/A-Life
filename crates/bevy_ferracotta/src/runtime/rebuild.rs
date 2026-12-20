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

type ShellKey = (SurfaceTexture, u32, bool, [u32; 32]);

#[derive(Resource, Default)]
pub(super) struct Materials {
    surface: HashMap<(SurfaceTexture, u32), Handle<CreatureSurfaceMaterial>>,
    shell: HashMap<ShellKey, Option<Handle<CreatureFurShellMaterial>>>,
}

#[derive(SystemParam)]
pub(super) struct Baker<'w, 's> {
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
        let key = (c.surface, c.fur_fluff.to_bits());
        if self.palettes.surface.len() >= 128 {
            self.palettes.surface.clear();
        }
        let mat = self
            .palettes
            .surface
            .entry(key)
            .or_insert_with(|| create_surface_material(c, &self.library, &mut self.surfaces));
        Finish::Coat(mat.clone())
    }
    fn shell_material(
        &mut self,
        c: &CoatAppearance,
        clear: [Vec4; 8],
        instanced: bool,
    ) -> Option<Handle<CreatureFurShellMaterial>> {
        let key = (c.surface, c.fur_fluff.to_bits(), instanced, std::array::from_fn(|i| clear[i / 4][i % 4].to_bits()));
        if self.palettes.shell.len() >= 128 {
            self.palettes.shell.clear();
        }
        self.palettes
            .shell
            .entry(key)
            .or_insert_with(|| {
                let handle = create_fur_shell_material(c, clear, &self.library, &mut self.furs)?;
                if instanced {
                    self.furs.get_mut(&handle)?.extension.fur_params.w = -(FUR_SHELL_LAYERS as f32);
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
                    | "ear-pointed"
                    | "ear-floppy"
                    | "ear-round"
                    | "ear-fennec"
                    | "ear-tuft"
                    | "wing-feathered"
            )
            || att.design.source.is_some();
        if id == "shell-kiln" {
            return (self.surface(c), false);
        }
        let mat = if att.role == PartRole::VisionOrgan {
            &lib.eye_gloss_material
        } else if surface_override {
            return (self.surface(c), true);
        } else if id.starts_with("slime-") {
            &lib.slime_gloss_material
        } else if id == "glow-bulb" {
            &lib.glow_bulb_material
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
        } else if matches!(id, "mouth-grazer" | "mouth-fangs" | "nose-button" | "nose-pig") {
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
            let tag = if instanced { layers } else { (i + 1) as u32 * FUR_SHELL_LAYERS / layers };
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

fn clearance(bp: &CreatureBlueprint, sdf: &SpineSdf) -> [Vec4; 8] {
    let mut spheres = [Vec4::ZERO; 8];
    let mut next = spheres.iter_mut();
    for role in [PartRole::Mouth, PartRole::ChemicalSensor, PartRole::VisionOrgan] {
        for att in bp.attachments.iter().filter(|a| a.role == role) {
            let (r, lo, hi) = match role {
                PartRole::Mouth => (0.075, 0.044, 0.15),
                PartRole::ChemicalSensor => (0.044, 0.026, 0.085),
                _ => (0.052, 0.028, 0.105),
            };
            let radius = (r * att.scale.iter().sum::<f32>() / 3.).clamp(lo, hi);
            for pt in sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale) {
                let Some(s) = next.next() else { return spheres };
                *s = Vec3::from_array(pt.position).extend(radius);
            }
        }
    }
    spheres
}

type RigInput<'a> = (
    Entity,
    &'a mut CreatureBlueprintComponent,
    &'a GlobalTransform,
    Option<&'a RenderTier>,
    Option<&'a mut CreatureVisualRig>,
    Has<CreatureBuildError>,
);

pub(super) fn sync_creature_blueprints(
    mut bake: Baker,
    config: Res<CreatureRuntimeConfig>,
    cameras: Query<(&Camera, &GlobalTransform, Has<NoIndirectDrawing>), With<Camera3d>>,
    mut query: Query<RigInput>,
) {
    bake.cache.finish_jobs(&mut bake.meshes);
    let active = || cameras.iter().filter(|(camera, _, _)| camera.is_active);
    let instanced = active().next().is_some() && active().all(|(_, _, direct)| direct);
    for (owner, mut component, world, quality, mut previous, rejected) in &mut query {
        if rejected && !component.is_changed() && !component.dirty {
            continue;
        }
        let mut tier = quality.copied().unwrap_or_default();
        if tier == RenderTier::Auto {
            let distance = active()
                .map(|(_, view, _)| view.translation().distance(world.translation()))
                .reduce(f32::min)
                .unwrap_or(1.);
            tier = RenderTier::choose(distance, previous.as_ref().map(|r| r.tier));
        }
        let settings = tier.config(config.mesh_config);
        let same =
            previous.as_ref().is_some_and(|r| r.config == settings && r.tier == tier && r.instanced == instanced);
        if same && !component.is_changed() && !component.dirty && !bake.registry.is_changed() {
            continue;
        }
        let bp = &component.blueprint;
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
        let sdf = SpineSdf::from_blueprint(bp);
        let defer = previous.is_some() && matches!(tier, RenderTier::Studio | RenderTier::Interactive);
        let cache = &mut *bake.cache;
        let mut regions = HashMap::new();
        let body = if bp.design.regions.is_empty() {
            cache.body(bp, &sdf, settings, &mut bake.meshes, defer)
        } else if let Some(mut pieces) = cache.fitted(bp, digest, &mut bake.meshes, defer) {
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
        let mut palette = spine.clone();
        palette.extend(pose.limbs.iter().map(|l| Vec3::from_array(l.joints[0])));
        bake.bind(&mut piece, palette, None);
        if let Some(skin) = &mut piece.skin {
            skin.sockets = pose
                .limbs
                .iter()
                .map(|l| (Vec3::from_array(l.joints[1]) - Vec3::from_array(l.joints[0])).normalize_or(Vec3::NEG_Y))
                .collect();
        }
        let finish = bake.surface(&bp.coat);
        let fur = if tier.layers() > 0 { bake.shell_material(&bp.coat, clearance(bp, &sdf), instanced) } else { None };
        bake.install(&mut piece, body, finish, fur, tier.layers(), instanced);
        let shared = piece.skin.as_ref().filter(|_| !regions.is_empty()).cloned();
        parts.insert(PartKey::Body, piece);

        for att in &bp.attachments {
            let id = &att.part_id;
            let coat = att.coat(&bp.coat);
            let (finish, grows) = bake.finish(att, &coat);
            let fur =
                if grows && tier.layers() > 0 { bake.shell_material(&coat, [Vec4::ZERO; 8], instanced) } else { None };
            if bp.design.region(att).is_some() {
                if let (Some(mesh), Some(skin)) = (regions.remove(&Some(att.id)), shared.as_ref()) {
                    let key = PartKey::Region(att.id);
                    let mut piece = bake.piece(root, &mut old, key, false, true);
                    // Only the torso owns the joints. This gives both sides
                    // of each cut identical deformation, including fur.
                    piece.skin = Some(skin.clone());
                    bake.commands.entity(piece.entity).insert((skin.bones.clone(), NoAutoAabb, skin.bounds));
                    let fur = if tier.layers() > 0 {
                        bake.shell_material(&coat, clearance(bp, &sdf), instanced)
                    } else {
                        None
                    };
                    bake.install(&mut piece, mesh, finish, fur, tier.layers(), instanced);
                    parts.insert(key, piece);
                }
                continue;
            }
            if let Some(chain) = &att.limb_chain {
                let scale = att.scale.iter().sum::<f32>() / 3.;
                for limb in pose.limbs.iter().filter(|l| l.attachment_id == att.id) {
                    let mesh = bake.cache.limb(id, chain, &limb.joints, scale, &coat, &mut bake.meshes);
                    let key = PartKey::Part(att.id, limb.mirrored);
                    let mut piece = bake.piece(root, &mut old, key, false, true);
                    bake.bind(
                        &mut piece,
                        limb.joints.iter().copied().map(Vec3::from_array).collect(),
                        Some(chain.end_effector),
                    );
                    if let Some(skin) = &mut piece.skin {
                        skin.radius = chain.segments.last().map_or(0., |s| s.end_radius * scale);
                    }
                    bake.install(&mut piece, mesh, finish.clone(), fur.clone(), tier.layers() / 2, instanced);
                    parts.insert(key, piece);
                }
                continue;
            }
            let mounted = matches!(att.anchor, AttachmentAnchor::LimbJoint { .. });
            let points: Vec<_> = if mounted {
                resolve_limb_joint_points(bp, &pose, &att.anchor, att.symmetry)
                    .into_iter()
                    .map(|p| (p.position, p.normal, p.mirrored))
                    .collect()
            } else {
                sdf.resolve_anchor_scaled(&att.anchor, att.symmetry, att.scale)
                    .into_iter()
                    .map(|p| (p.position, p.normal, p.mirrored))
                    .collect()
            };
            let external = bake.registry.catalog.get(id).and_then(|d| d.external_asset.clone());
            for (position, normal, mirrored) in points {
                let key = PartKey::Part(att.id, mirrored);
                let mut piece = bake.piece(root, &mut old, key, external.is_some(), false);
                piece.rest = attachment_transform(position, normal, mirrored, att.rotation_xyz, att.scale);
                piece.mounted = mounted;
                piece.follow = (!mounted).then(|| sdf.sample(position));
                if let Some(path) = &external {
                    bake.commands
                        .entity(piece.entity)
                        .insert(WorldAssetRoot(bake.server.load(GltfAssetLabel::Scene(0).from_asset(path.clone()))));
                } else {
                    let mesh = bake.cache.accessory(id, att.role, mirrored, &coat, &att.design, &mut bake.meshes);
                    let changed = piece.mesh.as_ref() != Some(&mesh);
                    bake.install(&mut piece, mesh.clone(), finish.clone(), fur.clone(), tier.layers() / 2, instanced);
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
                        if matches!(id.as_str(), "eye-round" | "eye-slit" | "eye-wide" | "eye-cyclops" | "eye-ember") {
                            entity.insert(Eyelids { owner, open: mesh, step: 0 });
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
            last_digest: digest,
            last_driver: None,
            since_pose: 0.,
            last_pose: None,
        };
        bake.commands.entity(owner).insert(rig);
        component.bypass_change_detection().dirty = false;
    }
}
