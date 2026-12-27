//! Wordless, responsive portrait and relationship diagram.
use super::*;
use crate::production_voxel_renderer::ui_kit;

fn row(world: &mut World, parent: Entity, height: f32, gap: f32) -> Entity {
    let mut node = ui_kit::row(gap, AlignItems::Center, JustifyContent::Center);
    node.width = Val::Percent(100.);
    node.height = Val::Px(height);
    world.spawn((node, AccessibilityNode(accesskit::Node::new(Role::Group)), ChildOf(parent))).id()
}

fn branches(world: &mut World, panel: Entity, seats: usize, spacing: f32, up: bool) {
    let r = row(world, panel, 16., 0.);
    if seats == 0 {
        return;
    }
    let span = seats.saturating_sub(1) as f32 * spacing;
    let frame = world.spawn((Node { width: Val::Px(span + 2.), height: Val::Px(16.), ..default() }, ChildOf(r))).id();
    let mut line = |x, y, w, h| {
        world.spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(x),
                top: Val::Px(y),
                width: Val::Px(w),
                height: Val::Px(h),
                ..default()
            },
            BackgroundColor(ink::JADE),
            FocusPolicy::Pass,
            bevy::picking::Pickable::IGNORE,
            ChildOf(frame),
        ));
    };
    line(span * 0.5, if up { 7. } else { 0. }, 2., 9.);
    line(0., 7., span + 2., 2.);
    for i in 0..seats {
        line(i as f32 * spacing, if up { 0. } else { 7. }, 2., 9.);
    }
}

fn quiet_sign(world: &mut World, parent: Entity, art: &Signs, kind: &str, label: &str, size: f32) {
    let id = world.spawn((Node::default(), a11y(Role::Image, label), ChildOf(parent))).id();
    image(world, id, art, kind, size, size);
}

fn person(world: &mut World, parent: Entity, m: &Member, portrait_h: Option<f32>) {
    let (focal, crest, size) = (portrait_h.is_some(), ink::Crest::new(m.id), portrait_h.unwrap_or(34.));
    let label = format!(
        "{}: {}. {} ({})",
        if focal { "Selected individual" } else { "Explore individual" },
        m.name,
        if m.alive { "Living" } else { "Deceased" },
        m.brain_tier
    );
    let mut entity = world.spawn((
        Node {
            width: Val::Px(size + 19.),
            height: Val::Px(size),
            border: UiRect::all(Val::Px(if focal { 2. } else { 1. })),
            border_radius: BorderRadius::all(Val::Px(12.)),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            column_gap: Val::Px(2.),
            ..default()
        },
        a11y(if focal { Role::Image } else { Role::Button }, &label),
        BorderColor::all(if focal { paper::SAGE } else { paper::WALNUT }),
        BackgroundColor(paper::WELL),
        ChildOf(parent),
    ));
    if !focal {
        entity.insert((UiPointer::None, FocusPolicy::Block, Control::Visit(m.id)));
    }
    let medal = entity.id();
    let id = if focal {
        let art = signs(world);
        let mut node = world.get_mut::<Node>(medal).unwrap();
        node.flex_direction = FlexDirection::Column;
        node.row_gap = Val::Px(1.);
        node.overflow = Overflow::clip();
        image(world, medal, &art, "cameo", size - 23., size - 23.);
        let mut sub = ui_kit::row(2., AlignItems::Center, JustifyContent::Default);
        sub.height = Val::Px(17.);
        world.spawn((sub, ChildOf(medal))).id()
    } else {
        medal
    };
    world.spawn((
        Node { width: Val::Px(9.), height: Val::Px(9.), border_radius: BorderRadius::MAX, ..default() },
        BackgroundColor(crest.pigment()),
        ChildOf(id),
    ));
    let bar_color = if m.alive { ink::PORCELAIN } else { Color::srgb(0.52, 0.62, 0.63) };
    for slot in 0..5 {
        world.spawn((
            Node {
                width: Val::Px(3.),
                height: Val::Px(crest.bar_height(slot)),
                border_radius: BorderRadius::MAX,
                ..default()
            },
            BackgroundColor(bar_color),
            ChildOf(id),
        ));
    }
    if !m.alive {
        let art = signs(world);
        image(world, id, &art, "memorial", 10., 10.);
    }
}

pub(super) fn draw(world: &mut World) {
    let st = world.resource::<State>();
    if !st.dirty && st.album.is_none() {
        return;
    }
    let compact =
        world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next().is_some_and(|w| w.height() < 320.);
    if !world.resource::<State>().dirty && compact == world.resource::<State>().compact {
        return;
    }
    let old = {
        let mut s = world.resource_mut::<State>();
        s.dirty = false;
        s.compact = compact;
        s.root.take()
    };
    if let Some(id) = old {
        world.despawn(id);
    }
    if world.resource::<State>().album.is_none() {
        let back =
            world.query::<(Entity, &Control)>().iter(world).find_map(|(e, c)| (*c == Control::Open).then_some(e));
        if let Some(mut focus) = world.get_resource_mut::<InputFocus>() {
            crate::production_voxel_renderer::set_input_focus(&mut focus, back);
        }
        return;
    }
    let art = signs(world);
    let st = world.resource::<State>();
    let can_promote = st.album.as_ref().is_some_and(|a| {
        st.archived.contains_key(&a.focus)
            || world
                .get_non_send::<ProductionGpuBrainRuntimeResource>()
                .is_some_and(|rt| menu::breed_eligible(&rt.runtime, a.focus).is_some())
    });
    let root = world
        .spawn((
            Name::new("Family album"),
            a11y(Role::Dialog, "Family album. A snapshot of this world. Select a relative to explore. Escape closes."),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.),
                height: Val::Percent(100.),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..default()
            },
            UiPointer::None,
            RelativeCursorPosition::default(),
            FocusPolicy::Block,
            GlobalZIndex(95),
            BackgroundColor(Color::srgba_u8(46, 35, 26, 95)),
        ))
        .id();

    let portrait_h = if compact { 49. } else { 84. };
    let (mut p_node, p_bg, p_border, p_fp) =
        ui_kit::panel(paper::PAPER.with_alpha(1.), BorderColor::all(paper::WALNUT), 2., 12., 12., 12., 0.);
    p_node.width = Val::Percent(91.);
    p_node.max_width = Val::Px(420.);
    p_node.align_items = AlignItems::Center;
    let panel = world
        .spawn((p_node, p_bg, p_border, p_fp, AccessibilityNode(accesskit::Node::new(Role::Group)), ChildOf(root)))
        .id();

    world.resource_scope(|w, mut state: Mut<State>| {
        let album = state.album.as_ref().unwrap();
        let me = &album.members[&album.focus];
        let head = row(w, panel, 32., 16.);
        {
            let mut bar = w.get_mut::<Node>(head).unwrap();
            bar.justify_content = JustifyContent::SpaceBetween;
            bar.padding = UiRect::horizontal(Val::Px(7.));
        }
        if !album.history.is_empty() {
            button(w, head, Control::Back, &art, "previous", "Go back to previous individual", 31.);
        }
        w.spawn((paper::text("Kinship Album", 17.), ChildOf(head)));
        let close = button(w, head, Control::Close, &art, "close", "Close family album", 31.);

        let tabs = row(w, panel, 30., 8.);
        for (tab, label) in [(AlbumTab::Tree, "Tree"), (AlbumTab::Chronicle, "Chronicle")] {
            let active = state.tab == tab;
            let mut a = a11y(Role::Button, label);
            a.set_toggled(if active { accesskit::Toggled::True } else { accesskit::Toggled::False });
            w.spawn((
                Control::Tab(tab),
                a,
                FocusPolicy::Block,
                UiPointer::None,
                ChildOf(tabs),
                Node {
                    padding: UiRect::axes(Val::Px(12.), Val::Px(4.)),
                    border: UiRect::all(Val::Px(1.5)),
                    border_radius: BorderRadius::all(Val::Px(8.)),
                    ..default()
                },
                BackgroundColor(if active { paper::HOVER } else { paper::WELL }),
                BorderColor::all(if active { paper::WALNUT } else { paper::STONE }),
            ))
            .with_child(paper::text(label, 13.));
        }
        if state.tab == AlbumTab::Chronicle {
            draw_chronicle(w, panel, &state.chronicle);
            state.controls.clear();
            tab_order(w, panel, &mut state.controls);
            if let Some(mut focus) = w.get_resource_mut::<InputFocus>() {
                focus.set(close, bevy::input_focus::FocusCause::Navigated);
            }
            state.root = Some(root);
            return;
        }
        let up = row(w, panel, 36., 26.);
        if me.parents.is_empty() {
            let (icon, lbl) = if me.founder {
                ("seed", "Founder genome; no recorded parents")
            } else {
                ("veil", "Parentage unrecorded")
            };
            quiet_sign(w, up, &art, icon, lbl, 30.);
        }
        for &genome in &me.parents {
            match album.parent(me, genome) {
                Relative::Individual(id) => person(w, up, &album.members[&id], None),
                Relative::Unresolved(_) => {
                    let slot = w
                        .spawn((
                            Node { width: Val::Px(53.), justify_content: JustifyContent::Center, ..default() },
                            ChildOf(up),
                        ))
                        .id();
                    quiet_sign(
                        w,
                        slot,
                        &art,
                        "veil",
                        "Recorded parent genome; individual unavailable or ambiguous",
                        30.,
                    );
                }
            }
        }
        branches(w, panel, me.parents.len().max(1), 79., true);
        let center = row(w, panel, portrait_h + 2., 0.);
        person(w, center, me, Some(portrait_h));
        let badge_row = row(w, panel, 20., 6.);
        w.spawn((paper::text(format!("{} · {}", me.brain_tier, me.promotion.label()), 13.), ChildOf(badge_row)));

        let children = album.children();
        branches(w, panel, children.len().saturating_sub(album.page * PAGE).min(PAGE), 61., false);
        let down = row(w, panel, 38., 8.);
        if children.is_empty() {
            quiet_sign(w, down, &art, "veil", "No individual children identified in this world", 22.);
        }
        for &id in children.iter().skip(album.page * PAGE).take(PAGE) {
            person(w, down, &album.members[&id], None);
        }
        if children.len() > PAGE {
            let paging = row(w, panel, 24., 26.);
            if album.page > 0 {
                button(w, paging, Control::Earlier, &art, "previous", "Previous descendants", 24.);
            }
            if (album.page + 1) * PAGE < children.len() {
                button(w, paging, Control::Later, &art, "next", "More descendants", 24.);
            }
        }
        if can_promote {
            let promote = row(w, panel, 41., 7.);
            if let Some(name) = &state.promotion_name {
                promotion_control(w, promote, Control::BreedName, if name.is_empty() { "Breed Name" } else { name });
                promotion_control(w, promote, Control::KeepBreed, "Keep");
                promotion_control(w, promote, Control::CancelBreed, "Cancel");
            } else {
                promotion_control(w, promote, Control::Promote, "Promote");
            }
            if let Some(status) = state.promotion_status.as_deref() {
                w.spawn((paper::text(status, 13.), ChildOf(panel)));
            }
        }
        state.controls.clear();
        tab_order(w, panel, &mut state.controls);
        let desired = state
            .edit_focus
            .take()
            .and_then(|c| state.controls.iter().copied().find(|e| w.get::<Control>(*e) == Some(&c)))
            .unwrap_or(close);
        if let Some(mut focus) = w.get_resource_mut::<InputFocus>() {
            focus.set(desired, bevy::input_focus::FocusCause::Navigated);
        }
        state.root = Some(root);
    });
}

fn promotion_control(world: &mut World, parent: Entity, action: Control, text: &str) {
    let access = if action == Control::BreedName {
        let mut n = a11y(Role::TextInput, "Breed name");
        n.set_value(text);
        n.add_action(A11yAction::Click);
        n
    } else {
        a11y(Role::Button, text)
    };
    world
        .spawn((
            action,
            access,
            FocusPolicy::Block,
            UiPointer::None,
            ChildOf(parent),
            Node {
                padding: UiRect::axes(Val::Px(12.), Val::Px(6.)),
                border: UiRect::all(Val::Px(1.5)),
                border_radius: BorderRadius::all(Val::Px(8.)),
                ..default()
            },
            BackgroundColor(paper::WELL),
            BorderColor::all(paper::WALNUT),
        ))
        .with_child(paper::text(text, 15.));
}

fn draw_chronicle(world: &mut World, panel: Entity, c: &ColonyChronicle) {
    let (mut cn, bg, bd, fp) = ui_kit::panel(paper::WELL, BorderColor::all(paper::STONE), 1., 8., 8., 8., 6.);
    cn.width = Val::Percent(100.);
    cn.margin = UiRect::top(Val::Px(6.));
    let container =
        world.spawn((cn, bg, bd, fp, AccessibilityNode(accesskit::Node::new(Role::Group)), ChildOf(panel))).id();
    for (title, value) in [
        (
            "Population",
            format!("{} living · {} archived · {} eggs · {} memorials", c.living, c.deceased, c.eggs, c.memorials),
        ),
        (
            "Generations",
            format!(
                "Gen {} max · {} births · N2048 {} / N512 {}",
                c.max_generation.max(1),
                c.ordinary_births,
                c.n2048_living,
                c.n512_living
            ),
        ),
        ("Coats & Manes", format!("{} coat lines · {} adult maned", c.distinct_coats, c.adult_maned_males)),
        ("Temp Tolerance", TraitBand::format_band(c.temperature_tolerance)),
        ("Repro Threshold", TraitBand::format_band(c.reproductive_threshold)),
        ("Metabolism", TraitBand::format_band(c.metabolic_efficiency)),
    ] {
        let mut en = ui_kit::row(8., AlignItems::Center, JustifyContent::SpaceBetween);
        en.width = Val::Percent(100.);
        let entry = world.spawn((en, ChildOf(container))).id();
        world.spawn((paper::text(title, 12.), TextLayout::no_wrap(), ChildOf(entry)));
        world.spawn((paper::text(value, 12.), TextLayout::no_wrap(), ChildOf(entry)));
    }
}

fn tab_order(world: &World, root: Entity, controls: &mut Vec<Entity>) {
    if world.get::<Control>(root).is_some() {
        controls.push(root);
    }
    if let Some(children) = world.get::<Children>(root) {
        for c in children.iter() {
            tab_order(world, c, controls);
        }
    }
}
