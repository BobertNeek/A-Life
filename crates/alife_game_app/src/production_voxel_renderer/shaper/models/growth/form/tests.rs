use super::super::tests::model;
use super::*;
use std::collections::BTreeMap;

#[test]
fn branch_sprays_open_in_attached_clusters_as_the_seed_leaves_recede() {
    for &kind in &alife_world::FLORA[..9] {
        let parts = model(kind);
        let sources: Vec<_> = parts.iter().map(|(name, mesh)| (name.as_str(), mesh)).collect();
        let mut form = Form::new(&sources).unwrap();
        let canopy = parts.iter().position(|(name, _)| name.starts_with("Canopy_")).unwrap();
        let start: usize = parts[..canopy].iter().map(|(_, m)| m.count_vertices()).sum();
        let vertices = start..start + parts[canopy].1.count_vertices();
        let triangles: Vec<_> = parts[canopy].1.indices().unwrap().iter().map(|i| start + i).collect();
        let area = |point: &dyn Fn(usize) -> Vec3| {
            triangles
                .as_chunks::<3>()
                .0
                .iter()
                .map(|&[a, b, c]| (point(b) - point(a)).cross(point(c) - point(a)).length() * 0.5)
                .sum::<f32>()
        };
        let full = area(&|i| form.rest[i]);
        let mut previous = (0, 0.);
        for age in [0.41, 0.45, 0.56] {
            form.grow(age);
            let point = |i: usize| Vec3::from_array(form.positions[i]);
            let coverage = area(&point) / full;
            let mut clusters = BTreeMap::<usize, usize>::new();
            for bud in form.buds.iter().filter(|b| vertices.contains(&b.vertices.start)) {
                let i = bud.vertices.start;
                let width = point(i).distance(point(i + 1));
                if width < 0.35 * form.rest[i].distance(form.rest[i + 1]) {
                    continue;
                }
                // Reconstruct the attachment from the posed wood mesh, including
                // rings that currently coincide at an extending branch tip.
                let link = bud.parent;
                let limb = form.limbs.iter().find(|l| l.rings.contains(&link.joint)).unwrap();
                let ring = |j: usize| {
                    let base = limb.vertices + (j - limb.rings.start) * limb.sides;
                    (base..base + limb.sides - 1).map(point).sum::<Vec3>() / (limb.sides - 1) as f32
                };
                let anchor = ring(link.joint).lerp(ring(link.joint + 1), link.along);
                assert!(point(i + 3).distance(anchor) < 1e-4, "{kind} loose spray at {age}");
                if limb.part == Part::Branch {
                    *clusters.entry(limb.rings.start).or_default() += 1;
                }
            }
            let sprays = clusters.values().sum::<usize>();
            assert!(sprays > previous.0 && coverage > previous.1, "{kind} at {age}: {sprays}, {coverage}");
            if age == 0.45 {
                assert!(sprays >= 10 && clusters.values().filter(|&&n| n >= 2).count() >= 3, "{kind} {clusters:?}");
                assert!((0.002..0.06).contains(&coverage), "{kind} canopy area {coverage}");
                if kind == "hearth_oak" {
                    assert!(sprays >= 35 && coverage >= 0.009, "bare oak at {age}: {sprays}, {coverage}");
                }
            }
            previous = (sprays, coverage);
        }
    }
}

#[test]
fn late_canopy_sprays_open_in_stages() {
    for &kind in &alife_world::FLORA[..9] {
        let parts = model(kind);
        let sources: Vec<_> = parts.iter().map(|(name, mesh)| (name.as_str(), mesh)).collect();
        let mut form = Form::new(&sources).unwrap();
        let sprays: Vec<_> = form.buds.iter().filter(|b| !b.fruit).map(|b| b.vertices.start).collect();
        assert!(!sprays.is_empty(), "{kind}");

        // At held Grow speed, five points of growth take 80 ms. Count sprays
        // reaching the same 35% width as in the seed-leaf handoff check.
        let mut previous = None;
        for step in 12..=20 {
            let age = step as f32 / 20.;
            form.grow(age);
            let point = |i: usize| Vec3::from_array(form.positions[i]);
            let open = sprays
                .iter()
                .filter(|&&i| point(i).distance(point(i + 1)) >= 0.35 * form.rest[i].distance(form.rest[i + 1]))
                .count();
            if let Some(before) = previous {
                assert!(open <= before + sprays.len() / 3, "{kind} at {age}: {before} -> {open} of {}", sprays.len());
            }
            previous = Some(open);
        }
    }
}
