//! The import dialog and CLI both edit this non-destructive proposal.
//! Preparing or cancelling a proposal has no library or document side effects.
use super::*;
use ferracotta_core::{ImportMode, ImportPlan, PartCategory, PartTag};
use std::collections::HashMap;

#[derive(Clone)]
pub struct ImportDraft {
    file: String,
    pub(crate) mesh: Arc<SourceMesh>,
    plan: ImportPlan,
    original: Imported,
    originals: Vec<PartBlueprint>,
}

impl ImportDraft {
    pub fn read(path: &Path, mode: ImportMode) -> Result<Self, String> {
        let (title, mut objects) = extract(path)?;
        if mode == ImportMode::Creature {
            exclude_studio_floor(&mut objects);
        }
        let mut draft = Self::from_objects(&title, objects, mode)?;
        draft.file = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        Ok(draft)
    }

    /// Offer the same review to a game that supplies its own indexed triangle mesh.
    /// Positions are in Ferracotta coordinates (+Y up, -Z forward).
    pub fn from_mesh(name: &str, mut mesh: SourceMesh, mode: ImportMode) -> Result<Self, String> {
        if mesh.vertices.len() > MAX_SOURCE_VERTICES {
            return Err("Vertex limit exceeded".into());
        }
        mesh.contacts.clear();
        mesh.rest.clear();
        if mesh.colors.is_empty() {
            mesh.colors.resize(mesh.vertices.len(), [255; 3]);
        }
        Self::from_objects(name, vec![(name.into(), mesh, default())], mode)
    }

    pub(super) fn from_objects(title: &str, objects: Vec<Object>, mode: ImportMode) -> Result<Self, String> {
        let single = mode == ImportMode::Part;
        let keep_ungrouped = objects.len() > MAX_ATTACHMENTS + 1 || (single && objects.len() > 1);
        let mut originals = vec![];
        if keep_ungrouped {
            for (name, src, _) in &objects {
                originals.push(PartBlueprint::from_mesh(name, src.clone()).map_err(|e| e.to_string())?);
            }
        }
        let file = title.to_owned();
        if single {
            let item = combine(title, objects)?;
            let mesh = item.part.design.source.clone().ok_or("No mesh data")?;
            let plan = ImportPlan::new(mode, &mesh, vec![PartTag::guess(&item.name)], vec![0; mesh.triangles.len()]);
            return Ok(Self { file, mesh, plan, original: Imported::Part(Box::new(item)), originals });
        }
        let joined = if objects.len() == 1 { Some(combine(title, objects.clone())?) } else { None };
        let bp = fit(title, objects)?;
        if let Some(full) = joined.filter(|_| !bp.attachments.is_empty()) {
            originals.push(full);
        }
        let mut mesh = (**bp.design.source.as_ref().ok_or("No body")?).clone();
        mesh.rest.clear();
        mesh.contacts.clear();
        let mut groups = vec![PartTag::new("Body", PartCategory::Body)];
        let mut assignments = vec![0; mesh.triangles.len()];
        let sdf = SpineSdf::from_blueprint_spine_only(&bp);
        for a in &bp.attachments {
            let label = a.part_id.splitn(3, '-').nth(2).unwrap_or("Part");
            let label = readable(label);
            let label = if label.is_empty() { "Part".into() } else { label };
            let slot = groups.len() as u8;
            groups.push(PartTag::guess(&label));
            if let Some(region) = bp.design.region(a) {
                let start = region.first as usize;
                assignments[start..start + region.count as usize].fill(slot);
            } else if let Some(source) = &a.design.source {
                let mut piece = (**source).clone();
                let center = sdf.resolve_anchor(&a.anchor, SymmetryMode::Single)[0].position;
                for v in &mut piece.vertices {
                    *v = math::add(*v, center);
                }
                append_mesh(&mut mesh, piece)?;
                assignments.resize(mesh.triangles.len(), slot);
            }
        }
        let plan = ImportPlan::new(mode, &mesh, groups, assignments);
        Ok(Self { file, mesh: Arc::new(mesh), plan, original: Imported::Creature(Box::new(bp)), originals })
    }

    pub fn filename(&self) -> &str {
        &self.file
    }
    pub fn plan(&self) -> &ImportPlan {
        &self.plan
    }
    pub fn mesh(&self) -> &SourceMesh {
        &self.mesh
    }

    /// Resolve the reviewed face assignments and tags. This can run without a window.
    pub fn resolve(&self, plan: &ImportPlan) -> Result<Imported, String> {
        plan.check(&self.plan)?;
        match &self.original {
            Imported::Part(original) => {
                let mut item = original.clone();
                item.set_tag(plan.groups[0].clone()).map_err(|e| e.to_string())?;
                Ok(Imported::Part(item))
            }
            Imported::Creature(original) => {
                let (mut bp, order) = if plan.assignments == self.plan.assignments {
                    ((**original).clone(), (1..plan.groups.len()).collect())
                } else {
                    self.rebuild(&original.name, plan)?
                };
                bp.design.tag = Some(plan.groups[0].clone());
                for (a, idx) in bp.attachments.iter_mut().zip(order) {
                    let tag = plan.groups[idx].clone();
                    a.role = tag.category.role();
                    a.design.tag = Some(tag);
                }
                bp.validate().map_err(|e| e.to_string())?;
                Ok(Imported::Creature(Box::new(bp)))
            }
        }
    }

    pub(crate) fn keep_sources(&self, base: &Path, reviewed: &ImportPlan) -> Result<(), String> {
        // Moving a boundary or merging pieces must not discard the original
        // reusable shapes. Keep matching reviewed labels on duplicate keys.
        if reviewed.assignments != self.plan.assignments {
            if let Imported::Creature(original) = self.resolve(&self.plan)? {
                library::collect(base, &original)?;
            }
        }
        for item in &self.originals {
            library::store(base, item)?;
        }
        Ok(())
    }
    // Keep disconnected objects rigid. Selections sharing any vertex
    // stay in one skin, even when an artist moves the cut across a UV seam.
    fn rebuild(&self, name: &str, plan: &ImportPlan) -> Result<(CreatureBlueprint, Vec<usize>), String> {
        let n = plan.groups.len();
        let ids = segment::points(&self.mesh);
        let mut owner = vec![usize::MAX; ids.len()];
        let mut joined = vec![false; n];
        joined[0] = true;
        for (tri, &index) in self.mesh.triangles.iter().zip(&plan.assignments) {
            let g = index as usize;
            for &i in tri {
                let slot = &mut owner[ids[i as usize]];
                if *slot != usize::MAX && *slot != g {
                    joined[*slot] = true;
                    joined[g] = true;
                }
                *slot = g;
            }
        }
        let mut pieces = (0..n)
            .map(|_| SourceMesh { vertices: vec![], triangles: vec![], colors: vec![], rest: vec![], contacts: vec![] })
            .collect::<Vec<_>>();
        let mut tags = vec![];
        let mut verts = HashMap::new();
        for (&tri, &id) in self.mesh.triangles.iter().zip(&plan.assignments) {
            let g = if joined[id as usize] {
                tags.push(id as u32);
                0
            } else {
                id as usize
            };
            let m = &mut pieces[g];
            let tri = tri.map(|i| {
                *verts.entry(i).or_insert_with(|| {
                    let v = m.vertices.len() as u32;
                    m.vertices.push(self.mesh.vertices[i as usize]);
                    m.colors.push(self.mesh.colors[i as usize]);
                    v
                })
            });
            m.triangles.push(tri);
        }
        let labels = plan.groups.iter().map(|tag| tag.label.clone()).collect::<Vec<_>>();
        let mut it = pieces.into_iter().enumerate();
        let (_, mut body) = it.next().unwrap();
        let mut objects = Vec::new();
        let mut order = vec![];
        for (i, m) in it {
            if !m.triangles.is_empty() {
                order.push(i);
                objects.push((labels[i].clone(), m, default()));
            }
        }
        let regions = segment::partition(&mut body, &labels, tags, MAX_ATTACHMENTS - objects.len());
        order.extend(regions.iter().map(|r| r.0));
        if let Some(index) = (1..n).find(|i| !order.contains(i)) {
            return Err(format!("Paint a wider area for {} so there is room to flex at the join", labels[index]));
        }
        let bp = assemble(name, body, objects, regions.into_iter().map(|r| r.1).collect())?;
        Ok((bp, order))
    }
}

fn readable(slug: &str) -> String {
    let mut s = slug.replace(['-', '_'], " ");
    if let Some(idx) = s.find(|c: char| c.is_ascii_digit()).filter(|&i| i > 0) {
        if let Ok(n) = s[idx..].parse::<u16>() {
            s = format!("{} {}", s[..idx].trim(), n.saturating_add(1));
        }
    }
    for side in ["left", "right"] {
        if s.starts_with(side) && s.len() > side.len() && !s[side.len()..].starts_with(' ') {
            s.insert(side.len(), ' ');
        }
    }
    if let Some(first) = s.get_mut(..1) {
        first.make_ascii_uppercase();
    }
    s
}

#[test]
fn merging_a_piece_in_review_preserves_the_reusable_original() {
    // The shelf normalizes scale, so use two genuinely different shapes.
    let object = |name: &str, x: f32, s: f32, height: f32| {
        (
            name.to_string(),
            SourceMesh {
                vertices: vec![[x - s, 0., 0.], [x + s, 0., 0.], [x, height, -s], [x, 0., s]],
                triangles: vec![[0, 1, 2], [1, 0, 3], [0, 2, 3], [1, 3, 2]],
                colors: vec![[255; 3]; 4],
                contacts: vec![],
                rest: vec![],
            },
            default(),
        )
    };
    let draft = ImportDraft::from_objects(
        "Bear",
        vec![object("Body", 0., 1., 1.), object("Ear", 1.1, 0.14, 0.38)],
        ImportMode::Creature,
    )
    .unwrap();
    assert_eq!(draft.plan.groups.len(), 2);
    let mut plan = draft.plan.clone();
    plan.remove(1);
    let dir = Temp::new().unwrap();
    let lib = crate::PartLibrary::new(&dir.0);
    let Imported::Creature(approved) = lib.commit_import(&draft, &plan).unwrap() else { panic!() };
    assert!(approved.attachments.is_empty());
    let mut categories = Vec::new();
    lib.visit(|item| categories.push(item.unwrap().category())).unwrap();
    assert_eq!(categories.len(), 3, "merged body plus the original torso and ear");
    assert!(categories.contains(&PartCategory::Ears));
    assert!(categories.contains(&PartCategory::Body));
    for sub in ["Parts", "Sculptiary"] {
        let child = dir.0.join(sub);
        for entry in fs::read_dir(&child).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(child).unwrap();
    }
}
