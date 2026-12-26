//! Exercise an actual Studio asset through the island without a game window.
use super::*;
use crate::sanctuary::Building;
use ferracotta_core::rig::{apply, inheritance, Change, Inheritance, Mask, Primitive};

fn tint(bp: &mut CreatureBlueprint, joint: &str, degrees: f32, rgb: [u8; 3]) {
    apply(bp, &Change::Flex { bone: joint.into(), degrees: [0., 0., degrees] }).unwrap();
    apply(
        bp,
        &Change::Finish {
            mask: Mask::Bone(joint.into()),
            vertex: None,
            radius: None,
            surface: None,
            rgb: Some(rgb),
            strength: 1.,
        },
    )
    .unwrap();
    bp.auto_generate_variants();
}

#[test]
#[ignore = "Use QUALIA_RIG_STUDY, QUALIA_RIG_JOINT and an empty QUALIA_RIG_OUTPUT for a local Studio family."]
fn studio_family_in_the_kiln_and_nursery() {
    let input = std::env::var_os("QUALIA_RIG_STUDY").unwrap();
    let joint = std::env::var("QUALIA_RIG_JOINT").unwrap();
    let output = std::path::PathBuf::from(std::env::var_os("QUALIA_RIG_OUTPUT").unwrap());
    std::fs::create_dir_all(&output).unwrap();
    assert!(output.read_dir().unwrap().next().is_none(), "use a fresh family directory");
    let write = |label: &str, bp: &CreatureBlueprint| {
        let path = output.join(format!("{label}.json"));
        std::fs::write(path, serde_json::to_vec(bp).unwrap()).unwrap();
    };
    let mut form = CreatureBlueprint::from_json(&std::fs::read_to_string(input).unwrap()).unwrap();
    let mut world = island_game(20261226, 4).world;
    let genome = world.organism_registry.get(OrganismId(1)).unwrap().genome().clone();
    let habitat = world.habitats.membership(OrganismId(1)).unwrap().habitat_id;
    let mut at = world.building_position(Building::Kiln);
    at.x += 0.9;
    let first = world.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
    let ready = world.save_state();
    let child = OrganismId(world.next_organism_id);
    let awaken = |card: &CreatureBlueprint| {
        let mut island = HeadlessWorld::from_save_state(&ready).unwrap();
        assert!(island.reserve_clay_ball(Some(first)));
        island.accept_clay_form(first, card.clone()).unwrap();
        assert!(island.fire_clay_ball(first).unwrap());
        assert!(island.reserve_clay_ball(None));
        island.hatch_island_eggs().unwrap();
        let state = serde_json::to_vec(&island.save_state()).unwrap();
        let mut loaded = HeadlessWorld::from_save_state(&serde_json::from_slice(&state).unwrap()).unwrap();
        assert_eq!(loaded.organism_registry.get(child).unwrap().genome(), &genome);
        assert!(loaded.dressing_mut().clay_forms[&child.raw()].as_ref() == card);
        loaded
    };
    // First verify the exact Studio save, including changes made in one age
    // only. The breeding experiment below deliberately regenerates all ages.
    drop(awaken(&form));
    println!("The original Studio family survived firing, awakening and reload unchanged");
    tint(&mut form, &joint, -25., [61, 154, 143]);
    world = awaken(&form);
    write("awakened", &form);

    let mut mate = form.clone();
    tint(&mut mate, &joint, 35., [222, 128, 37]);
    let parent = mate.design.rig.as_ref().unwrap();
    let count = parent.bones.len();
    let index = parent.bones.iter().position(|b| b.name == joint).unwrap();
    let mut tip = parent.bones[index].position;
    tip[1] += 0.075;
    for label in ["matching", "extra"] {
        if label == "extra" {
            apply(
                &mut mate,
                &Change::Add {
                    name: "Bud".into(),
                    parent: joint.clone(),
                    position: tip,
                    radius: 0.,
                    grow: false,
                    weld: false,
                },
            )
            .unwrap();
            apply(
                &mut mate,
                &Change::Shape {
                    shape: Primitive::Ball,
                    bone: "Bud".into(),
                    replace: false,
                    center: tip,
                    size: 0.082,
                    scale: [1.; 3],
                    rotation: [0.; 3],
                },
            )
            .unwrap();
            apply(
                &mut mate,
                &Change::Finish {
                    mask: Mask::Bone("Bud".into()),
                    vertex: None,
                    radius: None,
                    surface: Some(ferracotta_core::SurfaceTexture::Metal),
                    rgb: Some([226, 147, 59]),
                    strength: 1.,
                },
            )
            .unwrap();
            mate.auto_generate_variants();
            assert!(matches!(inheritance(&form, &mate), Some(Inheritance::Shared { .. })));
        } else {
            assert_eq!(inheritance(&form, &mate), Some(Inheritance::Compatible));
        }
        write(&format!("{label}-mate"), &mate);
        world.dressing_mut().clay_forms.insert(2, Arc::new(mate.clone()));
        let next = world.lay_island_egg(at, habitat, genome.clone(), None, 0.).unwrap();
        world.inherit_clay_form(next, child, OrganismId(2));
        let state = serde_json::to_vec(&world.save_state()).unwrap();
        world = HeadlessWorld::from_save_state(&serde_json::from_slice(&state).unwrap()).unwrap();
        let egg = &world.dressing_mut().eggs[&next.raw()];
        assert_eq!(egg.genome, genome);
        let inherited = egg.form.as_deref().unwrap();
        inherited.validate().unwrap();
        let n = inherited.design.rig.as_ref().unwrap().bones.len();
        assert!(n == count || label == "extra" && n == count + 1);
        let variants = inherited.variants.as_ref().unwrap();
        for stage in [inherited, &*variants.baby, &*variants.male, &*variants.pregnant, &*variants.elder] {
            let rig = stage.design.rig.as_ref().unwrap();
            assert_eq!(rig.bones.len(), n);
            assert_eq!(rig.bones[index].name, joint);
            let bend = rig.bones[index].flex[2];
            assert!(bend > -25. && bend < 35.);
            let donor = if n > count { &mate } else { &form };
            assert_eq!(rig.animations, donor.design.rig.as_ref().unwrap().animations);
            let source = stage.design.source.as_ref().unwrap();
            assert!(source.colors.iter().zip(rig.skin.iter()).any(|(c, w)| w
                .dominant()
                .is_some_and(|(j, _)| j as usize == index)
                && c[0] > 61
                && c[0] < 222));
            if n > count {
                assert_eq!(rig.bones[count].name, "Bud");
                assert!(rig.surfaces.iter().zip(rig.skin.iter()).any(|(s, w)| *s
                    == Some(ferracotta_core::SurfaceTexture::Metal)
                    && w.influence(count as u16) > 0.9));
            }
        }
        println!(
            "{label} offspring kept {n} joints, {} bend {:.2} degrees",
            joint,
            inherited.design.rig.as_ref().unwrap().bones[index].flex[2]
        );
        write(&format!("{label}-offspring"), inherited);
        if label == "extra" {
            // Keep the egg and seed fixed. Reversing the parent order exercises
            // the other whole surface, without searching for a favourable seed.
            world.inherit_clay_form(next, OrganismId(2), child);
            let reversed = &world.dressing_mut().eggs[&next.raw()];
            assert_eq!(reversed.genome, genome);
            let alternative = reversed.form.as_deref().unwrap();
            alternative.validate().unwrap();
            for age in ferracotta_core::CreatureFormId::ALL {
                let stage = alternative.generate_form(age);
                let rig = stage.design.rig.as_ref().unwrap();
                assert_eq!(rig.bones.len() + n, count * 2 + 1);
                assert_eq!(rig.bones[index].name, joint);
                let bend = rig.bones[index].flex[2];
                assert!(bend > -25. && bend < 35.);
            }
            write("extra-reversed", alternative);
        }
    }
}
