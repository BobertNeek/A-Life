//! A map of the player's planted beds.
use super::*;
use alife_world::orchard::{OrchardGesture, OrchardStage};
mod chart;

#[cfg(feature = "gpu-runtime")]
pub(super) use chart::overview;

#[derive(Default, Resource)]
pub(super) struct Survey {
    plots: Vec<(VoxelTileCoord, OrchardStage)>,
    index: usize,
    next_ready: Option<(usize, OrchardGesture)>,
    soil: Option<VoxelTileCoord>,
    #[cfg(feature = "gpu-runtime")]
    arrival: Option<Destination>,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy)]
enum Destination {
    Bed(VoxelTileCoord),
    Soil(VoxelTileCoord),
}
#[cfg(feature = "gpu-runtime")]
impl Destination {
    fn resolve(self, world: &alife_world::HeadlessWorld) -> Option<VoxelTileCoord> {
        let tile = match self {
            Self::Bed(t) | Self::Soil(t) => t,
        };
        let g = world.orchard_gesture(tile)?;
        (matches!(self, Self::Soil(_)) == (g == alife_world::orchard::OrchardGesture::Sow)).then_some(tile)
    }
}

impl Survey {
    fn selected(&self) -> Option<(VoxelTileCoord, OrchardStage)> {
        self.plots.get(self.index).copied()
    }
    // Use the same physical landing check as the garden tool. A ripe crop can
    // still need a loose object moved out of the way before it can be picked.
    fn caption(&self, live: Option<&alife_world::HeadlessWorld>) -> String {
        let Some(world) = live else { return "Garden unavailable".into() };
        let Some((tile, stage)) = self.selected() else {
            return if self.soil.is_some() { "No beds yet. Choose Find Soil." } else { "No planted beds" }.into();
        };
        let step = match (stage, world.orchard_gesture(tile)) {
            (OrchardStage::Ripe, Some(OrchardGesture::Pick)) => "Ready to pick",
            (OrchardStage::Ripe, Some(OrchardGesture::Watch)) => "Ripe. Clear space nearby.",
            (_, Some(OrchardGesture::Water)) => "Ready to water",
            (OrchardStage::Seed, _) => "Seeds planted",
            (OrchardStage::Bud | OrchardStage::Bloom, Some(OrchardGesture::Watch)) => "Watered and growing",
            _ => "Check the bed",
        };
        format!("Bed {} of {}  ·  {step}", self.index + 1, self.plots.len())
    }
    pub(super) fn available(&self, action: Action) -> bool {
        match action {
            Action::PreviousBed | Action::NextBed => self.plots.len() > 1,
            Action::NextReadyBed => self.next_ready.is_some(),
            Action::VisitBed => self.selected().is_some(),
            Action::FindSoil => self.soil.is_some(),
            _ => true,
        }
    }
    // Inspect other beds once around the ordinary Next Bed order. A ripe bed
    // without a landing spot returns Watch, just as it does in the caption.
    fn find_ready(&self, world: &alife_world::HeadlessWorld) -> Option<(usize, OrchardGesture)> {
        (1..self.plots.len()).find_map(|offset| {
            let i = (self.index + offset) % self.plots.len();
            match world.orchard_gesture(self.plots[i].0)? {
                g @ (OrchardGesture::Water | OrchardGesture::Pick) => Some((i, g)),
                _ => None,
            }
        })
    }
    fn read(&mut self, world: &alife_world::HeadlessWorld, preferred: Option<VoxelTileCoord>, action: Action) {
        self.plots = world.ecology().orchard_beds.iter().map(|b| (b.tile, b.stage(world.tick()))).collect();
        self.index = preferred.and_then(|t| self.plots.iter().position(|(tile, _)| *tile == t)).unwrap_or(0);
        if !self.plots.is_empty() {
            self.index = match action {
                Action::NextBed => (self.index + 1) % self.plots.len(),
                Action::PreviousBed => (self.index + self.plots.len() - 1) % self.plots.len(),
                _ => self.index,
            };
        }
        // Only a survey interaction reads the world. Recheck before stepping,
        // then cache the following destination for the button and AccessKit.
        self.next_ready = self.find_ready(world);
        if action == Action::NextReadyBed {
            if let Some((index, _)) = self.next_ready {
                self.index = index;
                self.next_ready = self.find_ready(world);
            }
        }
    }
}

#[derive(Resource)]
pub(super) struct Specimens([Handle<Image>; 4]);
impl Specimens {
    pub(super) fn load(world: &mut World) -> Self {
        Self(
            [
                include_bytes!("../../../../../assets/ui/garden_survey/seed.png").as_slice(),
                include_bytes!("../../../../../assets/ui/garden_survey/bud.png").as_slice(),
                include_bytes!("../../../../../assets/ui/garden_survey/bloom.png").as_slice(),
                include_bytes!("../../../../../assets/ui/garden_survey/ripe.png").as_slice(),
            ]
            .map(|png| care_dock::decode_png(world, png)),
        )
    }
    fn get(&self, stage: OrchardStage) -> Handle<Image> {
        self.0[match stage {
            OrchardStage::Seed => 0,
            OrchardStage::Bud => 1,
            OrchardStage::Bloom => 2,
            OrchardStage::Ripe => 3,
        }]
        .clone()
    }
}

#[derive(Component)]
pub(super) struct Relief;
#[derive(Component)]
struct BedCaption;
#[derive(Component)]
struct MapImage;
#[derive(Component)]
struct Specimen;
#[derive(Component)]
pub(super) struct ReadyPreview;

pub(super) fn mount(parent: &mut ChildSpawner, seed: &Handle<Image>) {
    parent.spawn((
        BedCaption,
        paper::text("", 15.0),
        TextLayout::justify(Justify::Center),
        Node { width: Val::Percent(100.), ..default() },
    ));
    parent
        .spawn((
            Relief,
            accessible(Role::Image, "Orchard survey"),
            Node {
                width: Val::Percent(100.0),
                aspect_ratio: Some(16.0 / 9.0),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceAround,
                border: UiRect::all(Val::Px(3.0)),
                ..default()
            },
            BackgroundColor(paper::WELL),
            BorderColor::all(paper::WALNUT),
            bevy::picking::Pickable::IGNORE,
        ))
        .with_children(|m| {
            m.spawn((
                Name::new("Orchard terrain survey"),
                MapImage,
                ImageNode::default(),
                Node { width: Val::Percent(74.0), aspect_ratio: Some(4.0 / 3.0), ..default() },
                FocusPolicy::Block,
            ));
            m.spawn((
                Node {
                    width: Val::Percent(23.0),
                    aspect_ratio: Some(1.0),
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Percent(50.0)),
                    ..default()
                },
                BackgroundColor(paper::PAPER),
                BorderColor::all(paper::WALNUT),
                bevy::picking::Pickable::IGNORE,
            ))
            .with_children(|rim| {
                rim.spawn((
                    Specimen,
                    ImageNode::new(seed.clone()),
                    Node { width: Val::Percent(100.0), height: Val::Percent(100.0), ..default() },
                    bevy::picking::Pickable::IGNORE,
                ));
            });
        });
}

#[cfg(feature = "gpu-runtime")]
fn arrive(world: &mut World, destination: Destination) {
    let Some(tile) =
        world.get_non_send::<ProductionGpuBrainRuntimeResource>().and_then(|r| destination.resolve(r.runtime.world()))
    else {
        return;
    };
    world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = Some(orchard::selected_soil(tile));
    world.resource_mut::<Fvr04ProductionCreatureFollowResource>().enabled = false;
    let mut dock = world.resource_mut::<care_dock::State>();
    dock.hand_focus = Some(care_dock::HandFocus::bed(tile));
    dock.bed_notice(tile, orchard::BedCue::Visit);
}

fn pointed_bed(world: &mut World) -> Option<VoxelTileCoord> {
    if world.resource::<MenuState>().release_gate
        || !world.get_resource::<ButtonInput<MouseButton>>()?.just_pressed(MouseButton::Left)
    {
        return None;
    }
    let cursor = super::ui_cursor(world)?;
    let (node, pose) =
        world.query_filtered::<(&ComputedNode, &bevy::ui::UiGlobalTransform), With<MapImage>>().single(world).ok()?;
    if !node.contains_point(*pose, cursor) {
        return None;
    }
    let survey = world.get_resource::<Survey>()?;
    chart::pick(
        &survey.plots,
        survey.selected().map(|r| r.0),
        pose.affine().inverse().transform_point2(cursor) / node.size(),
    )
}

pub(super) fn handle(world: &mut World, outcome: &mut InputOutcome, focused: bool) {
    let screen = world.resource::<MenuState>().screen;
    #[cfg(feature = "gpu-runtime")]
    let captured = world.resource::<MenuState>().captured;
    let action = world.resource_mut::<MenuState>().garden_action.take();
    #[cfg(feature = "gpu-runtime")]
    if let Some(mut state) = world.get_resource_mut::<Survey>() {
        if !focused || screen != Screen::Closed {
            state.arrival = None;
        } else if !captured {
            if let Some(dest) = state.arrival.take() {
                arrive(world, dest);
            }
        }
    }
    if screen != Screen::Garden || !focused {
        return;
    }
    let pointed = action.is_none().then(|| pointed_bed(world)).flatten();
    let step_action = if action.is_none() && pointed.is_none() {
        let m = world.resource::<MenuState>();
        if !m.release_gate && !m.conversation_capture && !m.busy() {
            world
                .get_resource::<ButtonInput<KeyCode>>()
                .and_then(|k| {
                    if k.just_pressed(KeyCode::BracketLeft) {
                        Some(Action::PreviousBed)
                    } else if k.just_pressed(KeyCode::BracketRight) {
                        Some(Action::NextBed)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    use bevy::input::gamepad::GamepadButton;
                    let (c_btn, b_btn) = world.get_resource::<super::settings_runtime::PlayerSettingsState>().map_or(
                        (Some(GamepadButton::South), Some(GamepadButton::East)),
                        |ps| {
                            (
                                ps.draft
                                    .controller
                                    .button_for(crate::player_settings::GamepadAction::Confirm)
                                    .map(super::settings_runtime::bindable_to_gamepad_button),
                                ps.draft
                                    .controller
                                    .button_for(crate::player_settings::GamepadAction::Back)
                                    .map(super::settings_runtime::bindable_to_gamepad_button),
                            )
                        },
                    );
                    let free = |b| c_btn != Some(b) && b_btn != Some(b);
                    world.query::<&Gamepad>().iter(world).find_map(|pad| {
                        if free(GamepadButton::LeftTrigger) && pad.just_pressed(GamepadButton::LeftTrigger) {
                            Some(Action::PreviousBed)
                        } else if free(GamepadButton::RightTrigger) && pad.just_pressed(GamepadButton::RightTrigger) {
                            Some(Action::NextBed)
                        } else {
                            None
                        }
                    })
                })
        } else {
            None
        }
    } else {
        None
    };
    let Some(action) = action.or(pointed.map(|_| Action::Garden)).or(step_action) else { return };
    if !world.contains_resource::<Survey>() {
        return;
    }
    world.resource_scope(|world, mut s: Mut<Survey>| {
        if action == Action::NextReadyBed && !s.available(action) {
            return;
        }
        #[cfg(feature = "gpu-runtime")]
        let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| r.runtime.world());
        #[cfg(not(feature = "gpu-runtime"))]
        let live = None::<&alife_world::HeadlessWorld>;
        #[cfg(feature = "gpu-runtime")]
        if let Some(dest) = match action {
            Action::VisitBed => s.selected().map(|r| Destination::Bed(r.0)),
            Action::FindSoil => s.soil.map(Destination::Soil),
            _ => None,
        }
        .filter(|d| live.is_some_and(|w| d.resolve(w).is_some()))
        {
            s.arrival = Some(dest);
            outcome.resume = Some(world.resource_mut::<MenuState>().close(false));
            return;
        }
        #[cfg(not(feature = "gpu-runtime"))]
        let _ = &outcome;
        let picked = world.get_resource::<Fvr03ProductionVoxelSelectionResource>().and_then(|s| s.selected);
        let preferred = if action == Action::Garden {
            pointed.or_else(|| picked.and_then(|r| r.tile))
        } else {
            s.selected().map(|r| r.0)
        };
        if let Some(live) = live {
            s.read(live, preferred, action);
            #[cfg(feature = "gpu-runtime")]
            {
                s.soil = orchard::starting_soil(live, s.selected().map(|r| orchard::selected_soil(r.0)).or(picked));
            }
        } else {
            *s = Survey::default();
        }
        let drawn = chart::draw(
            live.filter(|_| !s.plots.is_empty()).and_then(|w| w.terrain()).map(|t| t.surface().as_ref()),
            &s.plots,
            s.selected().map(|r| r.0),
        );
        let caption = s.caption(live);
        display(world, &s, drawn, &caption);
    });
}

fn show_ready(world: &mut World, s: &Survey) {
    let glyphs = world.resource::<MenuGlyphs>();
    let (icon, tip) = match s.next_ready {
        Some((i, OrchardGesture::Water)) => (glyphs.water.clone(), format!("Next ready · Bed {} to water", i + 1)),
        Some((i, OrchardGesture::Pick)) => (glyphs.pick.clone(), format!("Next ready · Bed {} to pick", i + 1)),
        _ => (glyphs.watch.clone(), "No other bed ready".into()),
    };
    for mut image in world.query_filtered::<&mut ImageNode, With<ReadyPreview>>().iter_mut(world) {
        image.image = icon.clone();
    }
    for mut text in world.query_filtered::<&mut Text, With<ReadyPreview>>().iter_mut(world) {
        text.0.clone_from(&tip);
    }
    for (button, mut node) in world.query::<(&MenuButton, &mut AccessibilityNode)>().iter_mut(world) {
        if button.action == Action::NextReadyBed {
            node.set_label(tip.as_str());
            node.set_description("Select the next bed ready to water or pick in the survey.");
        }
    }
}

fn display(world: &mut World, s: &Survey, drawn: Image, caption: &str) {
    show_ready(world, s);
    for mut text in world.query_filtered::<&mut Text, With<BedCaption>>().iter_mut(world) {
        if text.0 != caption {
            caption.clone_into(&mut text.0);
        }
    }
    let art = world.resource_mut::<Assets<Image>>().add(drawn);
    let (label, specimen) = if let Some((t, stage)) = s.selected() {
        let name = match stage {
            OrchardStage::Seed => "Seed",
            OrchardStage::Bud => "Budding",
            OrchardStage::Bloom => "Flowering",
            OrchardStage::Ripe => "Ripe pears",
        };
        (format!("{caption}. {name} at {}, {}", t.x, t.z), world.resource::<Specimens>().get(stage))
    } else {
        (caption.to_owned(), world.resource::<MenuGlyphs>().sow.clone())
    };
    for mut a in world.query_filtered::<&mut AccessibilityNode, With<Relief>>().iter_mut(world) {
        a.set_label(label.clone());
    }
    for mut img in world.query_filtered::<&mut ImageNode, With<MapImage>>().iter_mut(world) {
        img.image = art.clone();
    }
    for mut img in world.query_filtered::<&mut ImageNode, With<Specimen>>().iter_mut(world) {
        img.image = specimen.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_world::{orchard::OrchardReceipt, HeadlessWorld};

    #[test]
    fn garden_shows_action_names_when_they_fit_and_keeps_all_six_buttons_in_view() {
        use crate::player_settings::UiTextSize;
        use crate::production_voxel_renderer::{care_dock, settings_runtime};
        use bevy::ui::UiGlobalTransform;
        for (size, inline, ready_inline) in [
            (Vec2::new(320., 240.), false, false),
            (Vec2::new(640., 360.), false, false),
            (Vec2::new(800., 440.), true, false),
            (Vec2::new(1280., 720.), true, true),
            (Vec2::new(1920., 1080.), true, true),
        ] {
            let mut app = care_dock::tests::layout_app(size);
            let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
            settings.draft.accessibility.ui_text_size = UiTextSize::Large;
            app.insert_resource(settings);
            let w = app.world_mut();
            spawn_ui(w);
            for (root, mut node) in w.query::<(&MenuRoot, &mut Node)>().iter_mut(w) {
                node.display = if root.0 == Screen::Garden { Display::Flex } else { Display::None };
            }
            // Reserve two lines of large type in the layout harness without a font atlas.
            w.query_filtered::<&mut Node, With<BedCaption>>().single_mut(w).unwrap().min_height = Val::Px(44.);
            apply_layout(w, size);
            app.update();
            let w = app.world_mut();
            let mut labels = [0; 2];
            for (part, node) in w.query::<(&GardenLabel, &Node)>().iter(w) {
                let show = match part {
                    GardenLabel::Inline(Action::NextReadyBed) => ready_inline,
                    GardenLabel::Inline(_) => inline,
                    GardenLabel::Hover => !inline,
                };
                labels[usize::from(matches!(part, GardenLabel::Inline(_)))] += 1;
                assert_eq!(node.display == Display::Flex, show);
            }
            assert_eq!(labels, [2, 3]);
            let mut row = Vec::new();
            for (button, node, tf) in w.query::<(&MenuButton, &ComputedNode, &UiGlobalTransform)>().iter(w) {
                if button.screen != Screen::Garden {
                    continue;
                }
                let p = tf.affine().transform_point2(Vec2::ZERO);
                let half = node.size() * 0.5;
                assert!(node.size().min_element() >= 36.);
                assert!(p.cmpge(half).all() && (p + half).cmple(size).all(), "{size:?} {p:?} {half:?}");
                if garden_label(button.action).is_some() {
                    assert_eq!(
                        node.size().x > 100.,
                        if button.action == Action::NextReadyBed { ready_inline } else { inline }
                    );
                }
                row.push((p.x - half.x, p.x + half.x, p.y));
            }
            row.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert_eq!(row.len(), 6);
            assert!(row.windows(2).all(|pair| pair[0].1 < pair[1].0 && pair[0].2 == pair[1].2), "{size:?} {row:?}");
        }
    }

    #[test]
    fn next_ready_steps_forward_across_fourteen_beds_without_tending_or_travelling() {
        let mut garden = HeadlessWorld::new(18);
        let bed = |i| VoxelTileCoord::new(4 + 5 * i, 3);
        garden.tend_orchard(bed(12)).unwrap();
        for _ in 0..360 {
            garden.try_advance_tick().unwrap();
        }
        for i in [3, 6] {
            garden.tend_orchard(bed(i)).unwrap();
        }
        for _ in 0..80 {
            garden.try_advance_tick().unwrap();
        }
        assert_eq!(garden.tend_orchard(bed(3)).unwrap(), OrchardReceipt::Watered);
        for i in 0..14 {
            if !matches!(i, 3 | 6 | 12) {
                garden.tend_orchard(bed(i)).unwrap();
            }
        }
        let before = garden.canonical_signature_digest().unwrap();
        let mut survey = Survey::default();
        survey.read(&garden, Some(bed(2)), Action::Garden);
        assert_eq!(survey.index, 2);
        assert_eq!(survey.next_ready, Some((6, OrchardGesture::Water)));
        for target in [6, 12, 6] {
            survey.read(&garden, survey.selected().map(|r| r.0), Action::NextReadyBed);
            assert_eq!(survey.index, target);
            assert!(survey.available(Action::NextReadyBed));
            #[cfg(feature = "gpu-runtime")]
            assert!(survey.arrival.is_none());
        }
        survey.read(&garden, Some(bed(6)), Action::NextBed);
        assert_eq!(survey.index, 7);
        assert_eq!(survey.next_ready, Some((12, OrchardGesture::Pick)));
        assert_eq!(garden.canonical_signature_digest().unwrap(), before);
    }

    #[test]
    fn next_ready_preview_and_disabled_focus_use_the_survey_snapshot() {
        let mut app = load_tests::input_fixture();
        app.add_systems(Update, sync_ui);
        let w = app.world_mut();
        let (id, index) = w
            .query::<(Entity, &MenuButton)>()
            .iter(w)
            .find_map(|(e, b)| (b.action == Action::NextReadyBed).then_some((e, b.index)))
            .unwrap();
        let mut state = w.resource_mut::<MenuState>();
        state.screen = Screen::Garden;
        state.selected = index;
        for (next_ready, tip) in [
            (Some((13, OrchardGesture::Water)), "Next ready · Bed 14 to water"),
            (Some((2, OrchardGesture::Pick)), "Next ready · Bed 3 to pick"),
            (None, "No other bed ready"),
        ] {
            let w = app.world_mut();
            w.resource_scope(|w, mut survey: Mut<Survey>| {
                survey.next_ready = next_ready;
                show_ready(w, &survey);
            });
            app.update();
            let w = app.world_mut();
            let node = w.get::<AccessibilityNode>(id).unwrap();
            assert!(!node.is_hidden());
            assert_eq!(node.is_disabled(), next_ready.is_none());
            assert_eq!(node.label(), Some(tip));
            assert_eq!(node.description(), Some("Select the next bed ready to water or pick in the survey."));
            assert_eq!(*w.get::<BorderColor>(id).unwrap(), BorderColor::all(paper::INK));
            assert_eq!(w.query_filtered::<&Text, With<ReadyPreview>>().single(w).unwrap().0, tip);
        }
    }

    #[test]
    fn next_ready_click_and_confirm_stay_in_the_survey() {
        let mut state = MenuState { screen: Screen::Garden, ..default() };
        let action = Action::NextReadyBed;
        let click = [(Screen::Garden, action)];
        let kb = ButtonInput::default();
        let result = state.input(&kb, true, true, false, None, false, &click, false, false, LoadAvailability::Ready);
        assert_eq!(state.garden_action, Some(action));
        assert!(result.resume.is_none() && state.pending.is_none());
        assert_eq!(state.screen, Screen::Garden);
        let mut tab = ButtonInput::default();
        tab.press(KeyCode::Tab);
        for _ in 0..2 {
            state.input(&tab, false, false, false, None, false, &[], false, false, LoadAvailability::Ready);
        }
        assert_eq!(state.rows()[state.selected].0, action);
        assert!(state.garden_action.is_none());
        let mut enter = ButtonInput::default();
        enter.press(KeyCode::Enter);
        state.input(&enter, false, false, true, None, false, &[], false, false, LoadAvailability::Ready);
        assert_eq!(state.garden_action, Some(action));
        state.input_with_shortcuts(
            &kb,
            false,
            false,
            false,
            None,
            false,
            &[],
            false,
            false,
            LoadAvailability::Ready,
            MenuShortcuts { gp_confirm: true, ..default() },
        );
        assert_eq!(state.garden_action, Some(action));
        assert_eq!(state.screen, Screen::Garden);
        assert!(state.pending.is_none());
    }

    #[test]
    fn garden_caption_follows_real_water_and_room_to_harvest() {
        let mut garden = HeadlessWorld::new(18);
        let tile = VoxelTileCoord::new(4, 3);
        let mut survey = Survey { soil: Some(tile), ..default() };
        assert_eq!(survey.caption(None), "Garden unavailable");
        assert!(survey.caption(Some(&garden)).contains("Find Soil"));
        garden.tend_orchard(tile).unwrap();
        for _ in 0..80 {
            garden.try_advance_tick().unwrap();
        }
        survey.read(&garden, Some(tile), Action::Garden);
        assert_eq!(survey.caption(Some(&garden)), "Bed 1 of 1  ·  Ready to water");
        assert_eq!(garden.tend_orchard(tile).unwrap(), OrchardReceipt::Watered);
        survey.read(&garden, Some(tile), Action::Garden);
        assert!(survey.caption(Some(&garden)).ends_with("Watered and growing"));
        for _ in 0..220 {
            garden.try_advance_tick().unwrap();
        }
        survey.read(&garden, Some(tile), Action::Garden);
        assert!(survey.caption(Some(&garden)).ends_with("Ready to pick"));
        assert!(!survey.available(Action::NextReadyBed));
        let seed = VoxelTileCoord::new(14, 3);
        garden.tend_orchard(seed).unwrap();
        survey.read(&garden, Some(seed), Action::Garden);
        assert_eq!(survey.next_ready, Some((0, OrchardGesture::Pick)));
        for x in 3..=5 {
            for y in 2..=4 {
                if (x, y) != (4, 3) {
                    garden
                        .spawn_toy(
                            &format!("block-{x}-{y}"),
                            alife_core::Vec3f::new(x as f32 + 0.5, y as f32 + 0.5, 0.),
                            true,
                        )
                        .unwrap();
                }
            }
        }
        survey.read(&garden, Some(seed), Action::NextReadyBed);
        assert_eq!(survey.selected(), Some((seed, OrchardStage::Seed)));
        assert!(!survey.available(Action::NextReadyBed));
        survey.read(&garden, Some(seed), Action::PreviousBed);
        assert_eq!(survey.selected(), Some((tile, OrchardStage::Ripe)));
        assert!(survey.caption(Some(&garden)).contains("Clear space"));
    }

    #[test]
    fn saved_household_revisits_every_real_bed_without_mutating_world() {
        let mut garden = HeadlessWorld::new(43);
        let (east, west) = (VoxelTileCoord::new(14, -4), VoxelTileCoord::new(-7, 3));
        let mut survey = Survey::default();
        survey.read(&garden, None, Action::Garden);
        assert!(!survey.available(Action::NextReadyBed));
        assert!(!survey.available(Action::VisitBed));
        assert_eq!(garden.tend_orchard(east).unwrap(), OrchardReceipt::Sown);
        for _ in 0..440 {
            garden.try_advance_tick().unwrap();
        }
        assert_eq!(garden.tend_orchard(west).unwrap(), OrchardReceipt::Sown);
        let garden = alife_world::PortableSaveFile::from_headless_world(
            "orchard-survey",
            &garden,
            alife_world::RuntimeConfig::deterministic_default(garden.seed(), alife_core::BrainScaleTier::Nano512),
            alife_world::AssetManifest::empty(),
            Vec::new(),
        )
        .unwrap()
        .restore_headless_world()
        .unwrap();
        let before = garden.canonical_signature_digest().unwrap();
        survey.read(&garden, Some(west), Action::Garden);
        assert_eq!(survey.selected(), Some((west, OrchardStage::Seed)));
        survey.read(&garden, Some(west), Action::PreviousBed);
        assert_eq!(survey.selected(), Some((east, OrchardStage::Ripe)));
        assert_eq!(survey.caption(Some(&garden)), "Bed 2 of 2  ·  Ready to pick");
        survey.read(&garden, Some(east), Action::NextBed);
        assert_eq!(survey.selected(), Some((west, OrchardStage::Seed)));
        assert_eq!(garden.canonical_signature_digest().unwrap(), before);
        #[cfg(feature = "gpu-runtime")]
        assert_eq!(
            (Destination::Bed(west).resolve(&garden), Destination::Soil(west).resolve(&garden)),
            (Some(west), None)
        );
    }
}
