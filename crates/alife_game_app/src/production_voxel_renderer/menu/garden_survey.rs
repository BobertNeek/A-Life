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
    fn step(stage: OrchardStage, gesture: Option<OrchardGesture>) -> &'static str {
        match (stage, gesture) {
            (OrchardStage::Ripe, Some(OrchardGesture::Pick)) => "Ready to pick",
            (OrchardStage::Ripe, Some(OrchardGesture::Watch)) => "Ripe. Clear space nearby.",
            (_, Some(OrchardGesture::Water)) => "Ready to water",
            (OrchardStage::Seed, _) => "Seeds planted",
            (OrchardStage::Bud | OrchardStage::Bloom, Some(OrchardGesture::Watch)) => "Watered and growing",
            _ => "Check the bed",
        }
    }
    #[cfg(any(feature = "gpu-runtime", test))]
    fn hint(&self, tile: VoxelTileCoord, world: &alife_world::HeadlessWorld) -> Option<String> {
        let i = self.plots.iter().position(|&(t, _)| t == tile)?;
        let stage = self.plots[i].1;
        let gesture = world.orchard_gesture(tile);
        let instruction = if i == self.index { "Selected for Visit Bed" } else { "Click to select" };
        let number = i + 1;
        if stage == OrchardStage::Seed {
            return Some(format!("Bed {number} · Seeds planted\n{instruction}"));
        }
        let step = if (stage, gesture) == (OrchardStage::Ripe, Some(OrchardGesture::Watch)) {
            "Clear space nearby"
        } else {
            Self::step(stage, gesture)
        };
        Some(format!("Bed {number} · {}\n{step}\n{instruction}", stage_name(stage)))
    }
    fn caption(&self, live: Option<&alife_world::HeadlessWorld>) -> String {
        let Some(world) = live else { return "Garden unavailable".into() };
        let Some((tile, stage)) = self.selected() else {
            return if self.soil.is_some() { "No beds yet. Choose Find Soil." } else { "No planted beds" }.into();
        };
        let step = Self::step(stage, world.orchard_gesture(tile));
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

fn stage_name(stage: OrchardStage) -> &'static str {
    match stage {
        OrchardStage::Seed => "Seed",
        OrchardStage::Bud => "Budding",
        OrchardStage::Bloom => "Flowering",
        OrchardStage::Ripe => "Ripe pears",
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
struct PinRing;
#[derive(Component)]
struct BedHint;
#[derive(Component)]
struct HintText;
#[derive(Resource)]
struct HoveredBed(chart::Hit);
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
            ))
            .with_children(|map| {
                map.spawn((
                    PinRing,
                    Visibility::Hidden,
                    Node {
                        position_type: PositionType::Absolute,
                        border: UiRect::all(Val::Px(1.5)),
                        border_radius: BorderRadius::all(Val::Percent(50.)),
                        ..default()
                    },
                    BorderColor::all(Color::WHITE),
                    paper::decoration(),
                ));
                // Out of flow and transparent to picking. Leave the selected specimen and caption in place.
                map.spawn((
                    BedHint,
                    Visibility::Hidden,
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Px(0.),
                        right: Val::Px(0.),
                        justify_content: JustifyContent::Center,
                        ..default()
                    },
                    paper::decoration(),
                ))
                .with_children(|row| {
                    row.spawn((
                        HintText,
                        paper::text("", 13.),
                        TextLayout::justify(Justify::Center),
                        Node { padding: UiRect::axes(Val::Px(7.), Val::Px(3.)), ..paper::border(1.5, 8.) },
                        BackgroundColor(paper::PAPER),
                        BorderColor::all(paper::WALNUT),
                    ));
                });
            });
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

fn pointed_bed(world: &mut World) -> Option<chart::Hit> {
    let state = world.resource::<MenuState>();
    if state.release_gate || state.conversation_capture || state.busy() {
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

fn clicked_bed(world: &World, hit: Option<chart::Hit>) -> Option<VoxelTileCoord> {
    hit.filter(|_| world.get_resource::<ButtonInput<MouseButton>>().is_some_and(|m| m.just_pressed(MouseButton::Left)))
        .map(|h| h.tile)
}

// Only a change of pin needs a landing-space check or new text. The paused
// survey is refreshed on every action, which also invalidates this preview.
fn show_hover(world: &mut World, hit: Option<chart::Hit>) {
    if world.get_resource::<HoveredBed>().map(|h| h.0) == hit {
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let hint = hit.and_then(|hit| {
        let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>()?.runtime.world();
        world.resource::<Survey>().hint(hit.tile, live)
    });
    #[cfg(not(feature = "gpu-runtime"))]
    let hint = None::<String>;
    set_hover(world, hit.zip(hint));
}

fn set_hover(world: &mut World, preview: Option<(chart::Hit, String)>) {
    let visible = if preview.is_some() { Visibility::Inherited } else { Visibility::Hidden };
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<PinRing>>().iter_mut(world) {
        *vis = visible;
        if let Some((hit, _)) = &preview {
            let width = if hit.overview { 2.6 } else { 6.8 };
            let height = width * 4. / 3.;
            node.width = Val::Percent(width);
            node.height = Val::Percent(height);
            node.left = Val::Percent(hit.uv.x * 100. - width * 0.5);
            node.top = Val::Percent(hit.uv.y * 100. - height * 0.5);
        }
    }
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<BedHint>>().iter_mut(world) {
        *vis = visible;
        if let Some((hit, _)) = &preview {
            // Put the hint on the side with room, clear of the pin and pointer.
            let y = hit.uv.y * 100.;
            node.top = if y < 50. { Val::Percent(y + 9.) } else { Val::Auto };
            node.bottom = if y < 50. { Val::Auto } else { Val::Percent(109. - y) };
        }
    }
    if let Some((hit, hint)) = preview {
        world.insert_resource(HoveredBed(hit));
        if let Ok(mut text) = world.query_filtered::<&mut Text, With<HintText>>().single_mut(world) {
            text.0 = hint;
        }
    } else {
        world.remove_resource::<HoveredBed>();
    }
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
        show_hover(world, None);
        return;
    }
    let hit = action.is_none().then(|| pointed_bed(world)).flatten();
    let pointed = clicked_bed(world, hit);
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
    let action = action.or(pointed.map(|_| Action::Garden)).or(step_action);
    show_hover(world, hit.filter(|_| action.is_none()));
    let Some(action) = action else { return };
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
        let name = stage_name(stage);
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
            let compact = size == Vec2::new(640., 360.);
            if compact {
                let hit = chart::Hit { tile: VoxelTileCoord::new(4, 3), uv: Vec2::new(0.2, 0.49), overview: true };
                set_hover(w, Some((hit, "Bed 14 · Flowering\nWatered and growing\nSelected for Visit Bed".into())));
                // Reserve three lines at large type, as for the caption above.
                let mut hint = w.query_filtered::<&mut Node, With<HintText>>().single_mut(w).unwrap();
                hint.min_height = Val::Px(68.);
                hint.min_width = Val::Px(232.);
            }
            app.update();
            let w = app.world_mut();
            if compact {
                let bounds = |node: &ComputedNode, tf: &UiGlobalTransform| {
                    let p = tf.affine().transform_point2(Vec2::ZERO);
                    (p - node.size() * 0.5, p + node.size() * 0.5)
                };
                let (map, pose) =
                    w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<MapImage>>().single(w).unwrap();
                let (lo, hi) = bounds(map, pose);
                let (hint, pose) =
                    w.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<HintText>>().single(w).unwrap();
                let (a, b) = bounds(hint, pose);
                assert!(a.cmpge(lo).all() && b.cmple(hi).all(), "hint {a:?}..{b:?}, map {lo:?}..{hi:?}");
                assert!(a.y > (lo.y + hi.y) * 0.5);
            }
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
