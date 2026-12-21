use ferracotta_core::{
    mesher::{bake_fixed_part, bake_jaw},
    solve_creature_pose, AnimationActivity, CoatAppearance, CreatureBlueprint, PartCatalog, PartRole,
};

#[test]
fn whisker_smile_has_its_own_cheeks_and_moving_chin() {
    let coat = CoatAppearance::default();
    let cheeks = bake_fixed_part("mouth-whisker", PartRole::Mouth, &coat);
    let chin = bake_jaw("mouth-whisker", &coat).unwrap();
    let kit = bake_fixed_part("mouth-kit", PartRole::Mouth, &coat);
    // The slimmer locks leave the corners of the smile visible.
    assert_ne!(cheeks.positions, kit.positions);
    assert!(cheeks.bounds_min[0] < -0.35 && cheeks.bounds_max[0] > 0.35);
    assert!(chin.bounds_min[1] < bake_jaw("mouth-kit", &coat).unwrap().bounds_min[1]);
}

#[test]
fn relaxed_paws_rest_outside_the_shoulders_and_can_still_wave() {
    let mut bp = CreatureBlueprint::preset_biped();
    let arm = bp.attachments.iter_mut().find(|a| a.role == PartRole::ManipulatorLimb).unwrap();
    let id = arm.id;
    let parts = PartCatalog::starter_library();
    let relaxed = parts.get("arm-relaxed").unwrap();
    arm.part_id.clone_from(&relaxed.id);
    arm.limb_chain.clone_from(&relaxed.default_limb_chain);
    bp.validate().unwrap();
    for time in [0.0, 0.8, 1.6, 2.4] {
        let pose = solve_creature_pose(&bp, AnimationActivity::Idle, time, 0., 0.);
        let mut arms = pose.limbs.iter().filter(|l| l.attachment_id == id);
        let a = arms.next().unwrap();
        let b = arms.next().unwrap();
        assert_ne!(a.mirrored, b.mirrored);
        for limb in [a, b] {
            let end = limb.joints.last().unwrap();
            assert!(end[0].abs() > limb.joints[0][0].abs());
            assert!(end[1] < limb.joints[0][1]);
        }
    }
    let wave = solve_creature_pose(&bp, AnimationActivity::Signaling, 0.25, 0., 0.);
    let hand = wave.limbs.iter().find(|l| l.attachment_id == id && !l.mirrored).unwrap();
    assert!(hand.joints.last().unwrap()[1] > hand.joints[0][1]);
}
