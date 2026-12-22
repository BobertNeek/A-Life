//! The game holds the ball. Studio owns an isolated, disposable copy.
use super::*;
use bevy_ferracotta::{StudioOutcome, StudioSession, StudioTemplate};

#[derive(Resource, Default)]
pub(in crate::production_voxel_renderer) struct Kiln {
    pub(in crate::production_voxel_renderer) request: Option<WorldEntityId>,
    editing: Option<(WorldEntityId, bool)>,
}

pub(super) fn install(app: &mut App) {
    let mut template = StudioTemplate::default();
    template.rules.initial_form = Some(Form::Baby);
    template.rules.alternate_accept =
        Some(("Fire now".into(), "Save and awaken this creature immediately if there is room on the island".into()));
    template.install(app).expect("embedded Ferracotta Studio");
    app.init_resource::<Kiln>()
        .init_resource::<Move>()
        .add_systems(Update, cancel_move.before(ProductionVoxelPresentationSet::Input))
        .add_systems(
            Update,
            place
                .in_set(ProductionVoxelPresentationSet::Input)
                .after(god_hand::input)
                .run_if(menu::world_input_allowed)
                .run_if(care_dock::world_input_allowed),
        )
        .configure_sets(Update, ProductionVoxelPresentationSet::Input.run_if(|s: Res<StudioSession>| !s.is_open()))
        .add_systems(Update, (finish, seed).chain().before(ProductionVoxelPresentationSet::Input))
        .add_systems(
            Update,
            open.after(ProductionVoxelPresentationSet::Input).before(ProductionVoxelPresentationSet::LiveGpuTick),
        );
}

fn seed(library: Res<Wardrobe>, runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>) {
    let Some(mut r) = runtime else { return };
    if r.runtime.world().island_dressing_state().is_some_and(|s| s.clay_forms.is_empty()) {
        r.runtime.seed_clay_forms(&library.0.iter().map(|family| family.adult.clone()).collect::<Vec<_>>());
    }
}

fn open(
    mut kiln: ResMut<Kiln>,
    mut studio: ResMut<StudioSession>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    library: Res<Wardrobe>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
) {
    let (Some(id), Some(mut runtime), Some(mut schedule), Some(mut ux)) = (kiln.request.take(), runtime, schedule, ux)
    else {
        return;
    };
    if !runtime.runtime.reserve_clay_ball(Some(id)) {
        return;
    }
    let egg = &runtime.runtime.world().island_dressing_state().unwrap().eggs[&id.raw()];
    let bp = egg.form.as_ref().unwrap_or(&library.0[0].adult);
    if let Err(e) = studio.edit((**bp).clone()) {
        ux.last_error = Some(e);
        runtime.runtime.reserve_clay_ball(None);
        return;
    }
    let pause = settings.is_none_or(|s| s.applied.gameplay.pause_in_studio);
    kiln.begin(id, pause, &mut schedule);
    ux.settings.paused = schedule.is_paused();
}

impl Kiln {
    fn begin(&mut self, id: WorldEntityId, pause: bool, schedule: &mut ProductionGpuBrainTickScheduleResource) {
        self.editing = Some((id, pause && !schedule.is_paused()));
        if pause {
            schedule.pause_for_menu();
        }
    }

    fn end(&mut self, schedule: &mut ProductionGpuBrainTickScheduleResource) {
        if self.editing.take().is_some_and(|(_, resume)| resume) && schedule.is_paused() {
            schedule.toggle_playback();
        }
    }
}

fn finish(
    mut commands: Commands,
    time: Res<Time>,
    mut action: ResMut<Move>,
    mut kiln: ResMut<Kiln>,
    mut studio: ResMut<StudioSession>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
) {
    let (Some((id, _)), Some(mut runtime), Some(mut schedule), Some(mut ux)) = (kiln.editing, runtime, schedule, ux)
    else {
        return;
    };
    let Some(outcome) = studio.take_result() else { return };
    if runtime.runtime.world().island_dressing_state().is_some_and(|s| s.editing_ball == Some(id)) {
        let fire = matches!(&outcome, StudioOutcome::AcceptedAlternate(_));
        let mut fired = false;
        if let StudioOutcome::Accepted(form) | StudioOutcome::AcceptedAlternate(form) = outcome {
            match runtime.runtime.accept_clay_form(id, *form) {
                Err(e) => ux.last_error = Some(e.to_string()),
                Ok(()) if fire => match runtime.runtime.fire_clay_ball(id) {
                    Ok(true) => fired = true,
                    Ok(false) => show_prompt(
                        &mut commands,
                        &mut action,
                        time.elapsed_secs_f64(),
                        "Design saved. The island is at its awakening limit.".into(),
                    ),
                    Err(e) => ux.last_error = Some(e.to_string()),
                },
                Ok(()) => {}
            }
        }
        runtime.runtime.reserve_clay_ball(None);
        kiln.end(&mut schedule);
        if fired && schedule.is_paused() {
            schedule.queue_step();
        }
    } else {
        kiln.end(&mut schedule);
    }
    ux.settings.paused = schedule.is_paused();
}

#[derive(Resource, Default)]
struct Move {
    selected: Option<alife_world::sanctuary::Building>,
    prompt: Option<Entity>,
    until: f64,
}

fn cancel_move(
    mut commands: Commands,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    time: Res<Time>,
    studio: Res<StudioSession>,
    mut action: ResMut<Move>,
) {
    if action.prompt.is_none() {
        return;
    }
    let expired = time.elapsed_secs_f64() > action.until;
    if expired || studio.is_open() || (action.selected.is_some() && keys.clear_just_pressed(KeyCode::Escape)) {
        if let Some(e) = action.prompt.take() {
            commands.entity(e).try_despawn();
        }
        action.selected = None;
    }
}

fn place(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut action: ResMut<Move>,
    hand: Option<Res<god_hand::HandInteraction>>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
) {
    use alife_world::sanctuary::Building;
    let now = time.elapsed_secs_f64();
    if !keys.just_pressed(KeyCode::F9) {
        return;
    }
    let (Some(hand), Some(mut runtime)) = (hand, runtime) else { return };
    let Some(point) = hand.ground.filter(|p| p.is_finite()) else { return };
    let world = runtime.runtime.world();
    if world.island_dressing_state().is_none() || hand.held.is_some() {
        return;
    }
    let message = if let Some(b) = action.selected {
        if runtime.runtime.move_building(b, point.x, point.z).is_ok() {
            if let Some(frame) = frame.as_mut() {
                frame.refresh_world_objects(runtime.runtime.world())
            }
            action.selected = None;
            format!("{b:?} moved")
        } else {
            format!("{b:?} needs clear, level ground  •  F9 to retry")
        }
    } else {
        let nearest = Building::ALL
            .into_iter()
            .filter_map(|b| {
                let p = world.building_position(b);
                let dist = point.xz().distance(Vec2::new(p.x, p.z));
                (dist < b.radius() + 0.8).then_some((b, dist))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((b, _)) = nearest {
            action.selected = Some(b);
            format!("Move {b:?}   •   Point at open ground and press F9   •   Esc to cancel")
        } else {
            "Point at a building and press F9 to move it".to_owned()
        }
    };
    show_prompt(&mut commands, &mut action, now, message);
}

fn show_prompt(commands: &mut Commands, action: &mut Move, now: f64, message: String) {
    action.until = now + if action.selected.is_some() { 60. } else { 3. };
    if let Some(e) = action.prompt.take() {
        commands.entity(e).try_despawn()
    }
    action.prompt = Some(
        commands
            .spawn((
                Text::new(message),
                TextColor(Color::srgb(1., 0.92, 0.77)),
                TextFont { font_size: bevy::text::FontSize::Px(18.), ..default() },
                BackgroundColor(Color::srgba(0.14, 0.07, 0.05, 0.94)),
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Percent(12.),
                    left: Val::Percent(30.),
                    padding: UiRect::axes(Val::Px(18.), Val::Px(10.)),
                    ..default()
                },
                GlobalZIndex(500),
                bevy::picking::Pickable::IGNORE,
                Fvr04ProductionRuntimeSceneRoot,
            ))
            .id(),
    );
}

#[test]
fn studio_only_resumes_a_world_it_paused() {
    for paused in [false, true] {
        for preference in [false, true] {
            let mut schedule = ProductionGpuBrainTickScheduleResource::new(0);
            if paused {
                schedule.pause_for_menu();
            }
            let mut kiln = Kiln::default();
            kiln.begin(WorldEntityId(7), preference, &mut schedule);
            assert_eq!(schedule.is_paused(), paused || preference);
            kiln.end(&mut schedule);
            assert_eq!(schedule.is_paused(), paused);
            assert!(kiln.editing.is_none());
        }
    }
}
