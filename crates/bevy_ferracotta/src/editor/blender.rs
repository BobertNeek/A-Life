//! Optional native importer. Only a user-initiated conversion needs Blender.
//! The result can be opened, reshaped, painted and animated without it.
use super::*;
use ferracotta_core::{blueprint::MAX_ATTACHMENTS, PartBlueprint, PartRole, SourceMesh, MAX_SOURCE_VERTICES};
use std::{
    env, fs,
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const WORKER: &str = include_str!("extract_blender.py");
mod draft;
mod segment;
pub use draft::ImportDraft;
type Labels = (Vec<String>, Vec<u32>);
type Object = (String, SourceMesh, Labels);

/// Override discovery with an absolute BLENDER_BIN path.
pub fn executable() -> Option<PathBuf> {
    if let Some(p) = env::var_os("BLENDER_BIN").map(PathBuf::from) {
        return p.is_file().then_some(p);
    }
    if let Some(paths) = env::var_os("PATH") {
        let name = if cfg!(windows) { "blender.exe" } else { "blender" };
        if let Some(path) =
            env::split_paths(&paths).filter(|p| p.is_absolute()).map(|p| p.join(name)).find(|p| p.is_file())
        {
            return Some(path);
        }
    }
    if cfg!(target_os = "macos") {
        let p = PathBuf::from("/Applications/Blender.app/Contents/MacOS/Blender");
        if p.is_file() {
            return Some(p);
        }
    }
    if cfg!(windows) {
        let mut folders = Vec::new();
        for (key, sub) in [
            ("LOCALAPPDATA", "Programs/Blender"),
            ("LOCALAPPDATA", "Programs/Blender Foundation"),
            ("ProgramFiles", "Blender Foundation"),
            ("ProgramFiles(x86)", "Steam/steamapps/common/Blender"),
        ] {
            if let Some(path) = env::var_os(key) {
                folders.push(PathBuf::from(path).join(sub))
            }
        }
        for _ in 0..3 {
            let mut next = vec![];
            for folder in folders {
                let path = folder.join("blender.exe");
                if path.is_file() {
                    return Some(path);
                }
                if let Ok(entries) = fs::read_dir(folder) {
                    next.extend(
                        entries.flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_dir())).map(|e| e.path()).filter(
                            |p| p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains("blender")),
                        ),
                    );
                }
            }
            next.sort_by(|a, b| b.cmp(a));
            folders = next;
        }
    }
    None
}

pub(super) struct Temp(pub(super) PathBuf);
impl Temp {
    pub(super) fn new() -> Result<Self, String> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos();
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = env::temp_dir().join(format!("ferracotta-{}-{id}-{seq}", std::process::id()));
        fs::create_dir(&path).map_err(|e| e.to_string())?;
        Ok(Self(path))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(exe: &Path, dir: &Path, script: &str, args: &[&Path]) -> Result<(), String> {
    let file = dir.join("extract.py");
    let trace = dir.join("blender.log");
    fs::write(&file, script).map_err(|e| e.to_string())?;
    let out = fs::File::create(&trace).map_err(|e| e.to_string())?;
    let mut cmd = Command::new(exe);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    cmd.current_dir(dir)
        .args([
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--threads",
            "2",
            "--python-exit-code",
            "1",
            "--python",
        ])
        .arg(&file)
        .arg("--")
        .args(args)
        .stdin(Stdio::null())
        .stdout(out.try_clone().map_err(|e| e.to_string())?)
        .stderr(out);
    let mut child = cmd.spawn().map_err(|e| format!("Could not start Blender • {e}"))?;
    let op = if script == WORKER { "conversion" } else { "export" };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(code)) if code.success() => return Ok(()),
            Ok(Some(_)) => return Err(log_error(&fs::read(&trace).unwrap_or_default())),
            Ok(None) if start.elapsed() < Duration::from_secs(180) => std::thread::sleep(Duration::from_millis(50)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("Blender {op} timed out"));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(wait_error(op, &e));
            }
        }
    }
}

fn wait_error(op: &str, e: &std::io::Error) -> String {
    format!("Lost track of the Blender {op} • {e}")
}

/// A Windows codepage can put non-UTF-8 bytes in the log. Keep the
/// readable lines instead of discarding the real error.
fn log_error(bytes: &[u8]) -> String {
    let log = String::from_utf8_lossy(bytes);
    let message = log
        .lines()
        .rev()
        .find(|l| l.contains("Error:") || l.contains("Exception:"))
        .unwrap_or("Check the Blender file and visible objects");
    message.chars().take(220).collect()
}

/// Run Blender in the background with automatic script execution disabled.
/// Use trusted files. This is a converter, not a sandbox for arbitrary models.
pub fn convert(path: &Path) -> Result<CreatureBlueprint, String> {
    let draft = ImportDraft::read(path, ferracotta_core::ImportMode::Creature)?;
    let Imported::Creature(bp) = draft.resolve(draft.plan())? else { unreachable!() };
    Ok(*bp)
}

/// Treat the complete visible model as a single socketed accessory.
/// This conversion is independent of the Studio's local library.
pub fn convert_part(path: &Path) -> Result<PartBlueprint, String> {
    let draft = ImportDraft::read(path, ferracotta_core::ImportMode::Part)?;
    let Imported::Part(item) = draft.resolve(draft.plan())? else { unreachable!() };
    Ok(*item)
}

fn combine(title: &str, objects: Vec<Object>) -> Result<PartBlueprint, String> {
    let mut all = objects.into_iter();
    let (_, mut single, _) = all.next().ok_or("No mesh objects to convert")?;
    check_mesh(&single)?;
    for (_, mesh, _) in all {
        check_mesh(&mesh)?;
        append_mesh(&mut single, mesh)?;
    }
    PartBlueprint::from_mesh(title, single).map_err(|e| e.to_string())
}

fn check_mesh(m: &SourceMesh) -> Result<(), String> {
    if m.vertices.len() > MAX_SOURCE_VERTICES {
        return Err("Vertex limit exceeded".into());
    }
    if m.vertices.iter().flatten().any(|f| !f.is_finite())
        || m.triangles.iter().flatten().any(|&i| i as usize >= m.vertices.len())
        || !(m.colors.is_empty() || m.colors.len() == m.vertices.len())
    {
        return Err("Invalid mesh data from Blender".into());
    }
    Ok(())
}

fn append_mesh(to: &mut SourceMesh, from: SourceMesh) -> Result<(), String> {
    let total = to.vertices.len().checked_add(from.vertices.len()).ok_or("Vertex limit exceeded")?;
    if total > MAX_SOURCE_VERTICES {
        return Err("Vertex limit exceeded".into());
    }
    let base = u32::try_from(to.vertices.len()).map_err(|_| "Vertex limit exceeded")?;
    let mut triangles = Vec::with_capacity(from.triangles.len());
    for t in &from.triangles {
        let mut out = [0; 3];
        for (o, &v) in out.iter_mut().zip(t) {
            if v as usize >= from.vertices.len() {
                return Err("Invalid mesh data from Blender".into());
            }
            *o = v.checked_add(base).ok_or("Vertex limit exceeded")?;
        }
        triangles.push(out);
    }
    // Keep one color per vertex, even when only one mesh carries colors.
    if to.colors.len() != to.vertices.len() {
        to.colors.resize(to.vertices.len(), [255; 3]);
    }
    let mut colors = from.colors;
    colors.resize(from.vertices.len(), [255; 3]);
    to.vertices.extend(from.vertices);
    to.colors.extend(colors);
    to.triangles.extend(triangles);
    Ok(())
}

/// A fully validated proposal. Saving to the library is an explicit step.
#[derive(Clone)]
pub enum Imported {
    Creature(Box<CreatureBlueprint>),
    Part(Box<PartBlueprint>),
}

fn extract(path: &Path) -> Result<(String, Vec<Object>), String> {
    let exe = executable().ok_or("Install Blender or set BLENDER_BIN to its executable")?;
    let temp = Temp::new()?;
    let output = temp.0.join("part.json");
    let input = std::path::absolute(path).map_err(|e| e.to_string())?;
    if !input.is_file() {
        return Err("Model file not found".into());
    }
    run(&exe, &temp.0, WORKER, &[&input, &output, Path::new(&MAX_SOURCE_VERTICES.to_string())])?;
    if fs::metadata(&output).map_err(|e| e.to_string())?.len() > 64 * 1024 * 1024 {
        return Err("Conversion output too large".into());
    }
    let objects: Vec<Object> =
        serde_json::from_slice(&fs::read(output).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let title = path.file_stem().unwrap_or_default().to_string_lossy();
    Ok((title.into_owned(), objects))
}

/// Save the active form as a native Blender project. The generated GLB is
/// private to the worker, and the destination is replaced only after success.
pub fn export_blend(bp: &CreatureBlueprint, path: &Path) -> Result<(), String> {
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("blend")) {
        return Err("Choose a .blend filename".into());
    }
    let exe = executable().ok_or("Install Blender or use the GLB export")?;
    let temp = Temp::new()?;
    let glb = temp.0.join("export.glb");
    let blend = temp.0.join("export.blend");
    fs::write(&glb, ferracotta_core::export_glb(bp)?).map_err(|e| e.to_string())?;
    run(&exe, &temp.0, include_str!("export_blender.py"), &[&glb, &blend])?;
    files::persist(path, &fs::read(&blend).map_err(|e| e.to_string())?)
}

fn bounds(points: impl Iterator<Item = [f32; 3]>) -> (Vec3, Vec3) {
    points.map(Vec3::from_array).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)))
}

fn fit_spine(m: &SourceMesh) -> Vec<SpineNode> {
    let (a, b) = bounds(m.vertices.iter().copied());
    let size = b - a;
    let axis = if size.z > size.y * 1.06 { 2 } else { 1 };
    let cross = if axis == 1 { 2 } else { 1 };
    let mut spine = Vec::with_capacity(7);
    for slice in 0..7 {
        let t = 0.06 + 0.88 * slice as f32 / 6.;
        let t = if axis == 2 { 1. - t } else { t };
        let position = a.lerp(b, t)[axis];
        let mut lo = Vec3::INFINITY;
        let mut hi = Vec3::NEG_INFINITY;
        // Intersect triangle edges, so even a low-poly cube has meaningful
        // intermediate cross sections with no vertices inside the slab.
        for tri in &m.triangles {
            let [x, y, z] = tri.map(|i| Vec3::from_array(m.vertices[i as usize]));
            for (u, v) in [(x, y), (y, z), (z, x)] {
                let d = v[axis] - u[axis];
                if d.abs() < 1.0e-8 {
                    continue;
                }
                let alpha = (position - u[axis]) / d;
                if (0.0..=1.0).contains(&alpha) {
                    let hit = u.lerp(v, alpha);
                    lo = lo.min(hit);
                    hi = hi.max(hit);
                }
            }
        }
        if !lo.is_finite() {
            lo = a;
            hi = b;
        }
        let mut center = (lo + hi) * 0.5;
        center[axis] = position;
        let radii = (hi - lo) * 0.5;
        let radius = ((radii.x + radii[cross]) * 0.5).clamp(0.042, 0.81);
        let mut stretch = (radii / radius).clamp(Vec3::splat(0.4), Vec3::splat(2.5));
        stretch[axis] = ((size[axis] * 0.14) / radius).clamp(0.42, 1.32);
        spine.push(SpineNode::new(center.to_array(), radius).with_stretch(stretch.to_array()));
    }
    spine
}

// A studio ground plane can be thousands of times larger than the model.
// Restrict the heuristic to a single unrigged floor quad below a character.
// Part imports always include all visible geometry, even a lone plane.
fn exclude_studio_floor(objects: &mut Vec<Object>) {
    // A scene can carry several ground quads (Floor + Ground). Remove each,
    // always keeping at least one object.
    while objects.len() >= 2 && remove_studio_floor(objects) {}
}

fn remove_studio_floor(objects: &mut Vec<Object>) -> bool {
    let Some(i) = objects.iter().enumerate().position(|(i, (name, m, (_, tags)))| {
        let name = name.to_ascii_lowercase();
        let word = name.split(|c: char| !c.is_ascii_alphanumeric()).any(|s| matches!(s, "ground" | "floor" | "plane"));
        if !(word && m.triangles.len() == 2 && m.vertices.len() == 4 && tags.is_empty()) {
            return false;
        }
        let (a, b) = bounds(m.vertices.iter().copied());
        let (lo, hi) = bounds(
            objects.iter().enumerate().filter(|(j, _)| *j != i).flat_map(|(_, (_, m, _))| m.vertices.iter().copied()),
        );
        let extent = (hi - lo).max_element();
        extent > 1e-6
            && (b.y - a.y) < 1e-5 * extent
            && b.y <= lo.y + extent * 0.04
            && (b.x - a.x).min(b.z - a.z) > extent * 8.
            && a.x < lo.x
            && a.z < lo.z
            && b.x > hi.x
            && b.z > hi.z
    }) else {
        return false;
    };
    objects.remove(i);
    true
}

fn score(obj: &Object) -> (bool, f32) {
    let name = obj.0.to_ascii_lowercase();
    let (a, b) = bounds(obj.1.vertices.iter().copied());
    let d = b - a;
    let torso = name.split(|c: char| !c.is_ascii_alphanumeric()).any(|s| matches!(s, "body" | "torso" | "trunk"));
    (torso || ["body", "torso", "trunk"].iter().any(|key| name.starts_with(key)), d.x * d.y + d.y * d.z + d.z * d.x)
}

fn fit(title: &str, mut objects: Vec<Object>) -> Result<CreatureBlueprint, String> {
    if objects.is_empty() {
        return Err("No mesh objects to fit".into());
    }
    if objects.iter().map(|o| o.1.vertices.len()).sum::<usize>() > MAX_SOURCE_VERTICES {
        return Err("Vertex limit exceeded".into());
    }
    for (_, m, (names, labels)) in &objects {
        if m.vertices.len() < 3
            || m.triangles.is_empty()
            || m.vertices.iter().flatten().any(|f| !f.is_finite())
            || m.triangles.iter().flatten().any(|&i| i as usize >= m.vertices.len())
            || m.colors.len() != m.vertices.len()
            || (!labels.is_empty() && labels.len() != m.triangles.len())
            || labels.iter().any(|&id| id as usize >= names.len())
        {
            return Err("Invalid mesh data from Blender".into());
        }
    }
    if objects.len() == 1 {
        objects = segment::loose(objects.remove(0));
    }
    objects.sort_by(|a, b| score(b).partial_cmp(&score(a)).unwrap_or(std::cmp::Ordering::Equal));
    let (lo, hi) = bounds(objects.iter().flat_map(|o| o.1.vertices.iter().copied()));
    let extent = (hi - lo).max_element();
    if extent < 1.0e-6 || !extent.is_finite() {
        return Err("No measurable object size".into());
    }
    // The Blender bridge already converts the coordinate system. A wide
    // silhouette can be spread wings or a T-pose, never a reliable facing.
    let shift = Vec3::new((lo.x + hi.x) * 0.5, lo.y, (lo.z + hi.z) * 0.5);
    for (_, mesh, _) in &mut objects {
        for p in &mut mesh.vertices {
            let v = (Vec3::from_array(*p) - shift) * (1.40 / extent);
            *p = v.to_array();
        }
    }
    let (_, mut body, mut labels) = objects.remove(0);
    let guess = objects.is_empty();
    // Preserve every face on complicated multi-object scenes. Small excess
    // objects share the torso's cage instead of disappearing on import.
    while objects.len() > MAX_ATTACHMENTS {
        let (_, object, _) = objects.pop().unwrap();
        if !labels.1.is_empty() {
            labels.1.resize(body.triangles.len() + object.triangles.len(), 0);
        }
        append_mesh(&mut body, object)?;
    }
    let regions = segment::group(&mut body, labels, guess, MAX_ATTACHMENTS - objects.len());
    assemble(title, body, objects, regions)
}

fn assemble(
    title: &str,
    mut body: SourceMesh,
    objects: Vec<Object>,
    regions: Vec<ferracotta_core::SurfaceRegion>,
) -> Result<CreatureBlueprint, String> {
    let nodes = fit_spine(&body);
    body.fit_contacts();
    body.rest = nodes.clone();
    let sdf = SpineSdf::new(nodes.clone(), 0.04);
    let mut attachments = Vec::new();
    for (i, (label, mut src, _)) in objects.into_iter().enumerate() {
        let (lo, hi) = bounds(src.vertices.iter().copied());
        let center = (lo + hi) * 0.5;
        for p in &mut src.vertices {
            *p = (Vec3::from_array(*p) - center).to_array();
        }
        src.fit_contacts();
        let slug: String =
            label.to_ascii_lowercase().chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-').take(42).collect();
        let slug = if slug.is_empty() { "part".into() } else { slug };
        attachments.push(ModularAttachment {
            id: 1 + i as u32,
            part_id: format!("model-{}-{}", i, slug),
            role: PartRole::ArmorOrOrnament,
            design: ferracotta_core::PartDesign { source: Some(Arc::new(src)), ..default() },
            anchor: sdf.cage_anchor(center.to_array(), [0., 0., 1.]),
            symmetry: SymmetryMode::Single,
            scale: [1.; 3],
            rotation_xyz: [0.; 3],
            limb_chain: None,
        });
    }
    for region in &regions {
        attachments.push(ModularAttachment {
            id: attachments.len() as u32 + 1,
            part_id: region.part_id.clone(),
            role: PartRole::ArmorOrOrnament,
            design: default(),
            anchor: sdf.cage_anchor(region.pivot, [0., 0., 1.]),
            symmetry: SymmetryMode::Single,
            scale: [1.; 3],
            rotation_xyz: [0.; 3],
            limb_chain: None,
        });
    }
    let mut name = title.trim().to_string();
    while name.len() > 64 {
        name.pop();
    }
    if name.is_empty() {
        name = "New creature".into();
    }
    let bp = CreatureBlueprint {
        schema_version: ferracotta_core::CREATURE_BLUEPRINT_SCHEMA_VERSION,
        core: BodyCore::SdfSpine { nodes, smooth_k: 0.04 },
        attachments,
        design: ferracotta_core::BodyDesign { source: Some(Arc::new(body)), regions, ..default() },
        coat: CoatAppearance {
            primary_rgb: [255; 3],
            surface: SurfaceTexture::SmoothSkin,
            pattern: CoatPattern::Solid,
            belly_patch: 0.,
            ..default()
        },
        name,
        variants: None,
    };
    bp.validate().map_err(|e| e.to_string())?;
    Ok(bp)
}

#[test]
fn wide_models_keep_their_wings_across_the_mirror_plane() {
    let mesh = SourceMesh {
        vertices: vec![[-4., 0., 0.], [4., 0., 0.], [0., 1., -1.], [0., 0., 1.]],
        triangles: vec![[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2]],
        colors: vec![[255; 3]; 4],
        rest: vec![],
        contacts: vec![],
    };
    let bp = fit("Glider", vec![("Body".into(), mesh, default())]).unwrap();
    let v = &bp.design.source.as_ref().unwrap().vertices;
    assert!(v[0][0] < -0.69 && v[1][0] > 0.69);
    assert!(v[2][2] < 0.0 && v[3][2] > 0.0);
}

#[test]
fn floor_exclusion_only_applies_to_an_oversized_named_ground_quad() {
    let quad = |name: &str, r: f32, y: f32| -> Object {
        (
            name.into(),
            SourceMesh {
                vertices: vec![[-r, y, -r], [r, y, -r], [r, y, r], [-r, y, r]],
                triangles: vec![[0, 1, 2], [0, 2, 3]],
                colors: vec![[255; 3]; 4],
                rest: vec![],
                contacts: vec![],
            },
            default(),
        )
    };
    let mut body = quad("Creature | Body", 1., 0.);
    body.1.vertices[0][1] = 2.;
    for (name, size, height, keep) in [
        ("Studio_floor", 800., 0., false),
        ("Plane", 30., -0.01, false),
        ("Cape", 800., 0., true),
        ("Floor", 3., 0., true),
        ("Ground", 200., 1., true),
    ] {
        let mut source = vec![quad(name, size, height), body.clone()];
        exclude_studio_floor(&mut source);
        assert_eq!(source.len(), if keep { 2 } else { 1 }, "{name}");
    }
    let mut single = vec![quad("Plane", 400., 0.)];
    exclude_studio_floor(&mut single);
    assert_eq!(single.len(), 1);
}

#[test]
#[ignore = "requires an installed Blender"]
fn masked_hair_tapers_without_shrinking_an_opaque_mesh() {
    let dir = Temp::new().unwrap();
    let path = dir.0.join("ribbon.blend");
    run(
        &executable().unwrap(),
        &dir.0,
        r#"
import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True)
im=bpy.data.images.new("Cutout",width=16,height=16,alpha=True)
im.pixels=[c for y in range(16) for x in range(16)
           for c in (1.,0.35,0.1,float(6<=x<=9))]
im.pack()
for i in range(2):
    bpy.ops.mesh.primitive_plane_add(size=2.,location=(4*i,0.,0.))
    plane=bpy.context.active_object
    plane.name=("Tuft","Plain")[i]
    material=bpy.data.materials.new("Hair cards")
    if not material.node_tree:
        material.use_nodes=True
    nodes=material.node_tree.nodes
    shader=next(n for n in nodes if n.type=="BSDF_PRINCIPLED")
    image=nodes.new("ShaderNodeTexImage")
    image.image=im
    material.node_tree.links.new(image.outputs["Color"],shader.inputs["Base Color"])
    if i==0:
        material.node_tree.links.new(image.outputs["Alpha"],shader.inputs["Alpha"])
    plane.data.materials.append(material)
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"#,
        &[&path],
    )
    .unwrap();
    let (_, objects) = extract(&path).unwrap();
    assert_eq!(objects.len(), 2);
    for (name, mesh, _) in objects {
        let (lo, hi) = bounds(mesh.vertices.iter().copied());
        assert_eq!(mesh.triangles.len(), 2);
        assert!((hi.z - lo.z - 2.).abs() < 0.001);
        if name == "Tuft" {
            assert!((0.37..0.65).contains(&(hi.x - lo.x)));
        } else {
            assert!((hi.x - lo.x - 2.).abs() < 0.001);
        }
    }
}

#[test]
#[ignore = "requires an installed Blender"]
fn real_blend_uses_evaluated_mesh_preserves_source_and_round_trips() {
    let dir = Temp::new().unwrap();
    let path = dir.0.join("sample.blend");
    run(
        &executable().expect("BLENDER_BIN"),
        &dir.0,
        r#"
import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=10,location=(0,0,1))
body=bpy.context.active_object
body.name="Body"
body.scale=(0.5,0.4,1)
sub=body.modifiers.new(name="Refine",type="SUBSURF")
sub.levels=1
bpy.ops.mesh.primitive_cube_add(location=(0.1,-0.45,1.5),scale=(-0.15,0.1,0.12))
part=bpy.context.active_object
part.name="Muzzle"
mat=bpy.data.materials.new("Pigment")
# Deliberately leave the viewport color neutral. Read the rendered material.
if not mat.node_tree:
    mat.use_nodes=True
next(n for n in mat.node_tree.nodes if n.type=="BSDF_PRINCIPLED").inputs["Base Color"].default_value=(0.9,0.12,0.04,1.)
part.data.materials.append(mat)
bpy.ops.mesh.primitive_plane_add(size=200)
bpy.context.active_object.name="Studio_Ground"
bpy.ops.mesh.primitive_cube_add(location=(20,0,15))
bpy.context.active_object.hide_render=True
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"#,
        &[&path],
    )
    .unwrap();
    let original = fs::read(&path).unwrap();
    let mut bp = convert(&path).unwrap();
    assert_eq!(original, fs::read(&path).unwrap());
    assert_eq!(bp.attachments.len(), 1);
    let part = bp.attachments[0].design.source.as_ref().unwrap();
    assert_eq!(part.triangles.len(), 12);
    assert!(part.colors[0][0] > 210 && part.colors[0][2] < 100);
    let mesh = bp.design.source.as_ref().unwrap();
    assert!(mesh.vertices.len() > 400);
    let neutral = ferracotta_core::bake_body_mesh(&bp, default());
    assert!(neutral.positions.iter().zip(&mesh.vertices).all(|(a, b)| math::distance(*a, *b) < 0.00001));
    let before = SpineSdf::from_blueprint(&bp).resolve_anchor(&bp.attachments[0].anchor, SymmetryMode::Single)[0];
    assert!(before.position[2] < -0.1 && before.position[0] < 0.);
    let BodyCore::SdfSpine { nodes, .. } = &mut bp.core else { unreachable!() };
    for n in nodes {
        n.position[0] += 0.083;
        n.stretch[2] *= 1.1;
    }
    bp.attachments[0].design.morph = [0.3, 0.1, -0.1];
    bp.attachments[0].rotation_xyz[2] = 0.31;
    let after = SpineSdf::from_blueprint(&bp).resolve_anchor(&bp.attachments[0].anchor, SymmetryMode::Single)[0];
    assert!((after.position[0] - before.position[0] - 0.083).abs() < 0.0001);
    let sculpted = ferracotta_core::bake_body_mesh(&bp, default());
    assert_ne!(neutral.positions, sculpted.positions);
    assert_eq!(neutral.indices, sculpted.indices);
    bp.auto_generate_variants();
    let card = encode_card(&bp).unwrap();
    assert_eq!(decode_card(&card).unwrap(), bp);
}

#[test]
#[ignore = "Requires Blender"]
fn export_reopens_in_blender_and_moves_the_weighted_mesh() {
    let exe = executable().unwrap();
    let tmp = Temp::new().unwrap();
    let output = tmp.0.join("rigged.blend");
    export_blend(&CreatureBlueprint::preset_biped(), &output).unwrap();
    run(
        &exe,
        &tmp.0,
        r#"
import bpy,sys
bpy.ops.wm.open_mainfile(filepath=sys.argv[-1],load_ui=False,use_scripts=False)
rig,=[o for o in bpy.context.scene.objects if o.type=='ARMATURE']
parts=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.visible_get()]
assert len(parts)>=10, len(parts)
assert all(o.find_armature()==rig and o.data.color_attributes for o in parts)
assert all(any(g.weight>0 for g in v.groups) for o in parts for v in o.data.vertices)
assert any('Walk' in a.name for a in bpy.data.actions)
assert any('Greet' in a.name for a in bpy.data.actions)
arm=next(o for o in parts if 'arm-' in o.name)
joint=next(b for b in rig.pose.bones if 'arm-' in b.name and b.name.endswith('joint.0') and b.name.startswith(arm.name))
def sample():
    bpy.context.view_layer.update()
    return [v.co.copy() for v in arm.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices]
before=sample()
joint.rotation_mode='XYZ'
joint.rotation_euler.x+=0.56
after=sample()
assert max((a-b).length for a,b in zip(before,after))>0.03
"#,
        &[&output],
    )
    .unwrap();
    let again = convert(&output).unwrap();
    // Opening our animated GLB should also leave both feet at rest, even
    // when the Blender glTF importer activates the first walk keyframe.
    let glb = tmp.0.join("walking.glb");
    fs::write(&glb, ferracotta_core::export_glb(&CreatureBlueprint::preset_biped()).unwrap()).unwrap();
    let imported = convert(&glb).unwrap();
    let feet = |bp: &CreatureBlueprint| {
        let sdf = SpineSdf::from_blueprint(bp);
        let mut heights = bp
            .attachments
            .iter()
            .filter(|part| part.part_id.contains("leg-"))
            .map(|part| {
                let center = sdf.resolve_anchor(&part.anchor, part.symmetry)[0].position;
                let mesh = part.design.source.as_ref().unwrap();
                center[1] + bounds(mesh.vertices.iter().copied()).0.y
            })
            .collect::<Vec<_>>();
        heights.sort_by(f32::total_cmp);
        heights
    };
    let native = feet(&again);
    let interchange = feet(&imported);
    assert_eq!(native.len(), 2);
    assert_eq!(interchange.len(), 2);
    assert!((interchange[1] - interchange[0]).abs() < 0.005, "Feet differ in height by more than 5 mm");
    assert!((native[0] - interchange[0]).abs() < 0.005);
    assert!(again.design.source.is_some());
    assert!(!again.attachments.is_empty());
    let pose = solve_creature_pose(&again, AnimationActivity::Idle, 0., 0., 0.);
    let sdf = SpineSdf::from_blueprint(&again);
    let mut eyes = None;
    let mut tail = None;
    let mut floor = f32::INFINITY;
    for part in &again.attachments {
        let pt = sdf.resolve_anchor(&part.anchor, part.symmetry)[0];
        if part.part_id.contains("eye-") {
            eyes = Some(pt.position[2]);
        }
        if part.part_id.contains("tail-") {
            tail = Some(pt.position[2]);
        }
        let sample = sdf.sample(pt.position);
        let mut center = pt.position;
        for (j, w) in sample.joint_indices.into_iter().zip(sample.joint_weights) {
            let i = j as usize;
            center[1] += w * (pose.spine_positions[i][1] - sdf.nodes()[i].position[1]);
        }
        let source = part.design.source.as_ref().unwrap();
        for v in &source.vertices {
            floor = floor.min(center[1] + v[1] + pose.root_y_offset);
        }
    }
    assert!(eyes.unwrap() < tail.unwrap() - 0.1, "Face points away from the front view");
    assert!(floor.abs() < 0.005, "Feet are off the floor by {floor}");
    again.validate().unwrap();
}

#[test]
fn non_ascii_names_and_plane_prop_before_studio_floor() {
    let cube = |c: [f32; 3], r: f32| SourceMesh {
        vertices: vec![
            [c[0] - r, c[1] - r, c[2] - r],
            [c[0] + r, c[1] - r, c[2] - r],
            [c[0] + r, c[1] + r, c[2] - r],
            [c[0] - r, c[1] + r, c[2] - r],
            [c[0] - r, c[1] - r, c[2] + r],
            [c[0] + r, c[1] - r, c[2] + r],
            [c[0] + r, c[1] + r, c[2] + r],
            [c[0] - r, c[1] + r, c[2] + r],
        ],
        triangles: vec![
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 5, 1],
            [0, 4, 5],
            [2, 7, 3],
            [2, 6, 7],
            [1, 6, 2],
            [1, 5, 6],
            [0, 3, 7],
            [0, 7, 4],
        ],
        colors: vec![[200, 180, 160]; 8],
        rest: vec![],
        contacts: vec![],
    };
    let quad = |y: f32, half: f32| SourceMesh {
        vertices: vec![[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        colors: vec![[180, 180, 180]; 4],
        rest: vec![],
        contacts: vec![],
    };

    // 1. A small "Plane" prop listed BEFORE a giant "Studio_Floor" must not stop floor exclusion.
    let mut objs: Vec<Object> = vec![
        ("Plane".into(), quad(0.5, 0.2), (vec![], vec![])),
        ("Body".into(), cube([0., 0.6, 0.], 0.4), (vec![], vec![])),
        ("Studio_Floor".into(), quad(0.0, 50.0), (vec![], vec![])),
    ];
    exclude_studio_floor(&mut objs);
    assert_eq!(objs.len(), 2);
    assert!(objs.iter().any(|(n, _, _)| n == "Plane"));
    assert!(!objs.iter().any(|(n, _, _)| n == "Studio_Floor"));

    // 2. Non-ASCII Blender object names ("耳") fall back to valid labels instead of failing validation.
    let non_ascii_objs: Vec<Object> = vec![
        ("体".into(), cube([0., 0.5, 0.], 0.45), (vec![], vec![])),
        ("耳".into(), cube([0.35, 0.9, -0.1], 0.14), (vec![], vec![])),
    ];
    let draft = ImportDraft::from_objects("狐", non_ascii_objs, ferracotta_core::ImportMode::Creature).unwrap();
    draft.plan().check(draft.plan()).expect("non-ASCII draft plan should validate");
    let resolved = draft.resolve(draft.plan()).expect("non-ASCII draft should resolve");
    assert!(matches!(resolved, Imported::Creature(_)));
}

#[test]
fn log_errors_survive_non_utf8_bytes_and_wait_failures_name_the_operation() {
    let mut log = b"Read blend: \xE9t\xE9\n".to_vec();
    log.extend_from_slice(b"ValueError: The model has non-finite coordinates \xFF\n");
    let message = log_error(&log);
    assert!(message.starts_with("ValueError: The model has non-finite coordinates"), "{message}");
    assert_eq!(log_error(b"\xFF\xFE"), "Check the Blender file and visible objects");
    let e = std::io::Error::other("handle closed");
    let text = wait_error("export", &e);
    assert!(text.contains("export") && text.contains("handle closed") && !text.contains("timed out"));
}

#[test]
fn append_mesh_keeps_color_parity_and_rejects_bad_indices_and_budget() {
    let tri = |colors: Vec<[u8; 3]>| SourceMesh {
        vertices: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        triangles: vec![[0, 1, 2]],
        colors,
        rest: vec![],
        contacts: vec![],
    };
    let mut to = tri(vec![[10; 3]; 3]);
    append_mesh(&mut to, tri(vec![])).unwrap();
    assert_eq!(to.vertices.len(), 6);
    assert_eq!(to.colors.len(), 6);
    assert_eq!(to.triangles[1], [3, 4, 5]);
    let mut bad = tri(vec![[0; 3]; 3]);
    bad.triangles[0] = [0, 1, 3];
    assert!(append_mesh(&mut to, bad.clone()).is_err());
    assert!(check_mesh(&bad).is_err());
    assert_eq!(to.vertices.len(), 6, "a rejected mesh must not be partially appended");
    let mut nan = tri(vec![]);
    nan.vertices[0][1] = f32::NAN;
    assert!(check_mesh(&nan).is_err());
    let mut huge = tri(vec![]);
    huge.vertices = vec![[0.; 3]; MAX_SOURCE_VERTICES];
    assert!(append_mesh(&mut to, huge).is_err());
    let objects: Vec<Object> = vec![("A".into(), tri(vec![]), default()), ("B".into(), bad, default())];
    assert!(combine("Broken", objects).is_err());
}

#[test]
fn floor_exclusion_removes_every_stacked_ground_quad() {
    let quad = |name: &str, r: f32, y: f32| -> Object {
        (
            name.into(),
            SourceMesh {
                vertices: vec![[-r, y, -r], [r, y, -r], [r, y, r], [-r, y, r]],
                triangles: vec![[0, 1, 2], [0, 2, 3]],
                colors: vec![[255; 3]; 4],
                rest: vec![],
                contacts: vec![],
            },
            default(),
        )
    };
    let mut body = quad("Body", 1., 0.);
    body.1.vertices[0][1] = 2.;
    let mut source = vec![quad("Floor", 400., 0.), quad("Ground", 4000., -0.01), body];
    exclude_studio_floor(&mut source);
    assert_eq!(source.len(), 1);
    assert_eq!(source[0].0, "Body");
}
