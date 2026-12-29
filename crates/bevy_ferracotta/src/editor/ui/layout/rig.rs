//! The rig bench uses Studio’s existing rails, art, action routing and theme.
use super::*;
use ferracotta_core::rig::{Change, Primitive};
use rigging::{Action as A, Field as F, Gesture as G, Mode as M, Workspace, PAGE};

mod detail;
#[cfg(test)]
mod tests;

fn act(a: A) -> Act {
    tool(Cmd::Rig(a))
}
fn choice(icon: &'static str, label: impl Into<String>) -> Art {
    Art::Choice { icon, label: label.into() }
}
// Keep distinct f32 times readable even when they share the same millisecond.
fn key_time(seconds: f32) -> String {
    if seconds > 0. && seconds < 0.001 {
        format!("{seconds:e}")
    } else {
        seconds.to_string()
    }
}
fn shorten(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.into()
    } else {
        let end: String = s.chars().skip(s.chars().count() - n / 2).collect();
        format!("{}…{end}", s.chars().take(n / 2 - 1).collect::<String>())
    }
}
// Keep generated left/right names distinguishable on narrow buttons.
// Tooltips and the rename dialog still show the stable name used in scripts.
fn joint_label(name: &str, width: usize) -> String {
    let label = || {
        if let Some(n) = name.strip_prefix("Spine.").and_then(|s| s.parse::<u16>().ok()) {
            return Some(format!("Spine {}", u32::from(n) + 1));
        }
        let mut fields = name.split('.');
        let (part, id) = fields.next()?.rsplit_once('-')?;
        let id = id.parse::<u32>().ok()?;
        let part = part.split('-').next()?;
        let side = fields.next()?;
        if !matches!(side, "L" | "R") {
            return None;
        }
        let title = match fields.next() {
            None => format!("{side} {part} {id}"),
            Some("jaw") => format!("{side} jaw {id}"),
            Some("joint" | "grip") => {
                let index = fields.next()?.parse::<u16>().ok()?;
                format!("{side} {part} {id} · {}", u32::from(index) + 1)
            }
            _ => return None,
        };
        fields.next().is_none().then_some(title)
    };
    shorten(label().as_deref().unwrap_or(name), width)
}
fn caption(l: &mut Rail, x: f32, y: f32, w: f32, h: f32, title: impl Into<String>, body: impl Into<String>) {
    l.items.push(Cell {
        rect: l.rect(x, y, w, h),
        art: Some(Art::Prompt { title: title.into(), body: body.into() }),
        shape: Shape::Flat,
        action: None,
        tip: String::new(),
        active: false,
    });
}

struct Pane<'a> {
    l: &'a mut Rail,
    w: &'a Workspace,
    bp: &'a CreatureBlueprint,
    x: f32,
    y: f32,
}
impl Pane<'_> {
    fn current_key(&self) -> Option<usize> {
        // Recording and deleting both use exact time equality in Rig::key.
        self.w.clip(self.bp)?.keys.iter().position(|key| key.time == self.w.seconds)
    }
    fn row(&mut self, y: f32, art: Art, action: A, tip: &str, active: bool) {
        self.l.add(self.x, self.y + y, 232., 40., Shape::Tile, art, act(action), tip, active);
    }
    fn pair(&mut self, y: f32, opts: [(&str, A, &str, bool); 2]) {
        for (i, (title, a, tip, lit)) in opts.into_iter().enumerate() {
            self.l.add(
                self.x + i as f32 * 119.,
                self.y + y,
                113.,
                39.,
                Shape::Tile,
                Art::Label(title.into()),
                act(a),
                tip,
                lit,
            );
        }
    }
    fn meter(&mut self, y: f32, field: F, name: &str) {
        let v = self.w.field_value(self.bp, field).unwrap_or_default();
        let text = match field {
            F::Seconds => format!("{name}   {} s", key_time(v)),
            F::Channel(_) | F::Detail | F::Passes => format!("{name}   {v:.0}"),
            F::Stretch(_) => format!("{name}   {v:.2}×"),
            F::Bend(_) | F::Turn(_) => format!("{name}   {v:.1}°"),
            F::Retain | F::Softness | F::Grip | F::Weight | F::Strength => format!("{name}   {:.0}%", v * 100.),
            _ => format!("{name}   {v:.3} m"),
        };
        self.l.add(
            self.x,
            self.y + y,
            184.,
            43.,
            Shape::Tile,
            Art::Meter(
                text,
                (1000. * if field == F::Seconds { v / self.w.timeline(self.bp) } else { Workspace::fraction(field, v) })
                    as u16,
            ),
            act(A::Slide(field)),
            format!("Drag to change {name}"),
            false,
        );
        self.l.add(
            self.x + 190.,
            self.y + y,
            42.,
            43.,
            Shape::Tile,
            Art::Glyph("rename"),
            act(A::Edit(field)),
            format!("Type an exact value for {name}"),
            false,
        );
    }
    fn shapes(&mut self, y: f32, new: bool) {
        for (i, (label, shape)) in
            [("Ball", Primitive::Ball), ("Box", Primitive::Box), ("Rod", Primitive::Rod), ("Ring", Primitive::Ring)]
                .into_iter()
                .enumerate()
        {
            self.l.add(
                self.x + i as f32 * 59.,
                self.y + y,
                55.,
                40.,
                Shape::Tile,
                Art::Label(label.into()),
                act(if new { A::New(shape) } else { A::Gesture(G::Place(shape)) }),
                if shape == Primitive::Ring {
                    "Hollow band around Y. Scale its height to make a rim or a sleeve."
                } else if new {
                    "Start a new rig with this shape"
                } else {
                    "Choose a shape, then click the surface to place it"
                },
                !new && self.w.gesture == G::Place(shape),
            );
        }
    }
    fn id(&mut self, y: f32, face: bool) {
        let idx = if face { self.w.last_face } else { self.w.last };
        let label = if face { "Face" } else { "Vertex" };
        self.row(
            y,
            choice("target", idx.map_or_else(|| format!("{label} number"), |i| format!("{label}  {i}"))),
            A::Edit(if face { F::FaceId } else { F::VertexId }),
            "Select by number, including points inside the surface",
            false,
        );
    }
    fn joint(&mut self) {
        let w = self.w;
        let Some(r) = self.bp.design.rig.as_ref() else { return };
        let b = &r.bones[w.current(self.bp).unwrap_or(0)];
        if let Some(p) = b.parent.map(usize::from) {
            let parent = &r.bones[p].name;
            self.row(
                20.,
                choice("back", format!("To {}", joint_label(parent, 14))),
                A::Select(p),
                "Select the parent joint",
                false,
            );
        } else {
            caption(self.l, self.x, self.y + 8., 232., 61., "Joint settings", "Root of this rig");
        }
        self.row(79., choice("rename", joint_label(&b.name, 17)), A::Edit(F::Name), "Rename this joint", false);
        self.pair(
            128.,
            [
                (
                    "Branch",
                    A::Gesture(G::Branch),
                    "Drag from any joint to add a child inside the mesh",
                    w.gesture == G::Branch,
                ),
                (
                    "Grow clay",
                    A::Gesture(G::Grow),
                    "Drag a new branch with a rounded sleeve of clay",
                    w.gesture == G::Grow,
                ),
            ],
        );
        if matches!(w.gesture, G::Grow | G::Branch) {
            self.meter(177., F::Radius, if w.gesture == G::Grow { "Thickness" } else { "Influence" });
            caption(self.l, self.x, self.y + 225., 232., 57., "Drag from a joint", "Release at the new pivot.");
            if w.gesture == G::Grow {
                self.pair(
                    286.,
                    [
                        ("Weld", A::Weld(true), "Open the parent surface and stitch the new branch to it", w.weld),
                        ("Separate", A::Weld(false), "Grow a separate rounded shell", !w.weld),
                    ],
                );
            }
            self.row(334., choice("move", "Move joints"), A::Gesture(G::Move), "Finish adding branches", false);
        } else {
            for (i, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
                self.meter(179. + i as f32 * 50., F::Pivot(i), axis);
            }
            if b.parent.is_some() {
                self.pair(
                    339.,
                    [
                        (
                            "Reparent",
                            A::Gesture(G::Reparent),
                            "Choose another parent from the list or the model",
                            w.gesture == G::Reparent,
                        ),
                        ("Remove", A::Remove, "Hand this joint's children and weights to its parent", false),
                    ],
                );
            }
        }
        self.l.line(self.x, self.y + 397., 232.);
        if w.gesture == G::Move {
            self.pair(
                413.,
                [
                    ("Move clay", A::Carry(true), "Drag this branch and its weighted surface", w.carry),
                    ("Pivot only", A::Carry(false), "Set the centre of rotation without moving any clay", !w.carry),
                ],
            );
            self.l.items.push(Cell {
                rect: self.l.rect(self.x, self.y + 459., 232., 49.),
                art: Some(Art::Label(if w.carry { "Move the whole branch" } else { "Adjust the bend point" }.into())),
                shape: Shape::Flat,
                action: None,
                tip: String::new(),
                active: false,
            });
            return;
        }
        caption(
            self.l,
            self.x,
            self.y + 408.,
            232.,
            95.,
            match w.gesture {
                G::Reparent => "Choose a parent",
                G::Grow if w.weld => "Join the clay",
                _ => "Add a branch",
            },
            match w.gesture {
                G::Reparent => "Pick a joint in the list or on the model.",
                G::Grow if w.weld => "Drag past the surface. Start again at the same joint to grow another finger.",
                G::Grow => "Each drag adds a separate piece. Use Weld for a single surface.",
                _ => "Drag inside the clay. Influence sets how much nearby clay follows the new joint.",
            },
        );
    }
    fn pose(&mut self) {
        let w = self.w;
        self.pair(
            19.,
            [
                ("Bend", A::Orient(false), "Pose the selected joint", !w.orienting),
                ("Set axes", A::Orient(true), "Turn this joint's local axes in the resting form", w.orienting),
            ],
        );
        for (i, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
            self.l.add(
                self.x + i as f32 * 79.,
                self.y + 80.,
                74.,
                40.,
                Shape::Tile,
                Art::Label(axis.into()),
                act(A::Axis(i)),
                "Set the wheel and ring axis",
                w.axis == i,
            );
            self.meter(131. + i as f32 * 51., F::Bend(i), axis);
        }
        if w.orienting {
            self.row(295., choice("undo", "Reset axes"), A::Reset, "Align this joint with the model again", false);
            caption(self.l, self.x, self.y + 349., 232., 155., "Local axes",
                "Turn the ring to change how this joint bends in every pose. Red is X, green is Y and blue is Z. Choose Bend to try it.");
            return;
        }
        self.row(295., choice("undo", "Clear bend"), A::Reset, "Reset this joint's three angles", false);
        self.meter(348., F::Grip, "Preview");
        if w.clip_name.is_empty() {
            caption(
                self.l,
                self.x,
                self.y + 401.,
                232.,
                104.,
                "Try the motion",
                "Drag the ring or scroll over a joint. Open Clips to save a pose.",
            );
        } else {
            let verb = if self.current_key().is_some() { "Replace" } else { "Save" };
            self.row(
                403.,
                choice("check", format!("{verb} at {} s", key_time(w.seconds))),
                A::Record,
                "Record this pose in the active clip",
                false,
            );
            if w.clip(self.bp).is_some() {
                self.pair(
                    455.,
                    [
                        (&shorten(&w.clip_name, 11), A::Mode(M::Clips), "Return to this clip", false),
                        ("Hold in clip", A::Hold(false), "Preview this bend on every key of the clip", false),
                    ],
                );
            } else {
                self.row(
                    455.,
                    choice("next", shorten(&w.clip_name, 18)),
                    A::Mode(M::Clips),
                    "Return to this clip",
                    false,
                );
            }
        }
    }

    fn hold_preview(&mut self, bone: &str, name: &str, branch: bool) {
        let hold = &self.w.hold;
        let count = if branch { hold.branch_len } else { 1 };
        let changed = hold.changed_keys > 0 || hold.adds_start;
        let error = self.w.preview_error();
        let describe = if let Some(message) = error {
            message.to_owned()
        } else if changed {
            let mut text = format!(
                "Hold {count} joint{} across the clip. Update {} key{}.",
                if count == 1 { "" } else { "s" },
                hold.changed_keys,
                if hold.changed_keys == 1 { "" } else { "s" }
            );
            if hold.adds_start {
                text.push_str(" Add a key at zero.");
            } else if self.bp.design.rig.as_ref().is_some_and(|rig| count == rig.bones.len()) {
                text.push_str(" All joints will stay still.");
            }
            text
        } else {
            "Already held through the entire clip.".into()
        };
        caption(
            self.l,
            self.x,
            self.y + 12.,
            232.,
            79.,
            "Hold in clip",
            format!("{}\n{}", shorten(name, 22), joint_label(bone, 22)),
        );
        if hold.branch_len > 1 {
            self.pair(
                99.,
                [
                    ("Joint only", A::Hold(false), "Keep this joint at its current bend", !branch),
                    ("Branch", A::Hold(true), "Hold this joint and every joint below it", branch),
                ],
            );
        } else {
            self.row(99., Art::Label("Joint only".into()), A::Hold(false), "This joint has no children", true);
        }
        self.l.line(self.x, self.y + 151., 232.);
        caption(
            self.l,
            self.x,
            self.y + 164.,
            232.,
            104.,
            if error.is_some() {
                "Cannot apply hold".into()
            } else {
                format!("Preview   {} s", key_time(hold.seconds))
            },
            describe,
        );
        self.pair(
            274.,
            [
                ("Original", A::Original(true), "See this frame without the hold", hold.original),
                ("With hold", A::Original(false), "See this frame with the hold", !hold.original),
            ],
        );
        self.pair(
            322.,
            [
                ("Prev key", A::StepKey(false), "See the previous key", false),
                ("Next key", A::StepKey(true), "See the next key", false),
            ],
        );
        self.row(
            370.,
            Art::Label(if self.w.playing { "Pause" } else { "Play" }.into()),
            A::Play,
            "Watch the clip with the chosen bends",
            self.w.playing,
        );
        self.l.line(self.x, self.y + 435., 232.);
        if changed && error.is_none() {
            self.pair(
                470.,
                [
                    ("Cancel", A::Cancel, "Return to Pose without changing any key", false),
                    ("Apply hold", A::Confirm, "Apply the hold to this clip as one undoable edit", true),
                ],
            );
        } else {
            self.row(470., choice("back", "Back to Pose"), A::Cancel, "Keep the original clip", false);
        }
    }
    fn weights(&mut self) {
        let w = self.w;
        let soften = w.gesture == G::Smooth;
        self.pair(
            20.,
            [
                ("Paint", A::Gesture(G::Move), "Paint how much the clay follows the selected joint", !soften),
                ("Soften", A::Gesture(G::Smooth), "Blend neighbouring weights across a stiff bend", soften),
            ],
        );
        self.pair(
            80.,
            [
                ("Heat map", A::Heat, "Show this joint's influence without changing pigments", w.heat),
                ("One point", A::Point, "Touch just the nearest vertex", w.point),
            ],
        );
        if soften {
            self.meter(131., F::Passes, "Passes");
        } else {
            self.meter(131., F::Weight, "Weight");
        }
        self.meter(182., F::Radius, if w.point || w.whole_piece { "Brush off" } else { "Radius" });
        self.l.items.push(Cell {
            rect: self.l.rect(self.x + 2., self.y + 243., 228., 12.),
            shape: Shape::Divider,
            art: Some(Art::Influence),
            action: None,
            tip: String::new(),
            active: false,
        });
        self.id(275., false);
        let apply_tip = match (soften, w.whole_piece) {
            (false, false) => "Paint the numbered vertex",
            (false, true) => "Set the weight on the whole piece containing this vertex",
            (true, false) => "Soften at the numbered vertex",
            (true, true) => "Soften the whole piece containing this vertex",
        };
        let piece_tip = if soften {
            "Click once to soften an entire connected surface"
        } else {
            "Click once to set the weight on a connected piece, including its back"
        };
        self.pair(
            322.,
            [("Apply", A::Apply, apply_tip, false), ("Whole piece", A::WholePiece, piece_tip, w.whole_piece)],
        );
        let value = self
            .bp
            .design
            .rig
            .as_ref()
            .and_then(|r| r.skin.get(w.vertex.or(w.last)?))
            .map(|v| v.influence(w.selected as u16));
        let hint = if let Some(((points, joints), rig)) = w.brush_area().zip(self.bp.design.rig.as_ref()) {
            let count = if points == 1 { "1 point".to_owned() } else { format!("{points} points") };
            let name = |i: usize| joint_label(&rig.bones[i].name, 17);
            match joints {
                [] => count,
                [i] => format!("{count} · 1 joint\n{}", name(*i)),
                [i, j, rest @ ..] => {
                    let (a, b) = (name(*i), name(*j));
                    let names = if rest.is_empty() {
                        format!("{a}\n{b}")
                    } else if a.chars().count() + b.chars().count() <= 18 {
                        let extra = if rest.len() == 1 { name(rest[0]) } else { format!("+ {} more", rest.len()) };
                        format!("{a}, {b}\n{extra}")
                    } else {
                        format!("{a}\n{}  +{}", shorten(&b, 13), rest.len())
                    };
                    format!("{count} · {} joints\n{names}", joints.len())
                }
            }
        } else if soften && w.whole_piece {
            "Click a piece to blend its weights. Separate pieces stay as they are.".into()
        } else if w.whole_piece {
            "Click to set this weight on the entire piece. Welded clay counts as one piece.".into()
        } else if soften {
            "Brush over a stiff bend. More passes spread the bend across more clay.".into()
        } else {
            "Warm areas follow more. An amber ring spans several joints.".into()
        };
        caption(
            self.l,
            self.x,
            self.y + 384.,
            232.,
            116.,
            value.map_or_else(
                || "Hover over clay".to_string(),
                |v| {
                    format!(
                        "{}   {:.1}%",
                        if w.vertex.is_none() {
                            "Selected"
                        } else if w.whole_piece {
                            "At pointer"
                        } else {
                            "Under brush"
                        },
                        100. * v
                    )
                },
            ),
            hint,
        );
    }
    fn mesh(&mut self) {
        let w = self.w;
        self.pair(
            13.,
            [
                ("Move", A::Gesture(G::Move), "Drag a vertex and its neighbours", w.gesture == G::Move),
                ("Smooth", A::Gesture(G::Smooth), "Relax a connected patch of clay", w.gesture == G::Smooth),
            ],
        );
        self.pair(
            59.,
            [
                (
                    "Split face",
                    A::Gesture(G::Split),
                    "Add one vertex at the centre of a triangle",
                    w.gesture == G::Split,
                ),
                ("Extrude", A::Gesture(G::Extrude), "Pull or recess a face along its normal", w.gesture == G::Extrude),
            ],
        );
        self.shapes(105., false);
        self.l.line(self.x, self.y + 160., 232.);
        match w.gesture {
            G::Split | G::Extrude => {
                let pull = w.gesture == G::Extrude;
                self.id(175., true);
                if pull {
                    self.meter(224., F::Extrusion, "Distance");
                }
                self.row(
                    285.,
                    choice("check", if pull { "Extrude face" } else { "Split face" }),
                    A::Apply,
                    "Apply to the numbered triangle",
                    false,
                );
                caption(
                    self.l,
                    self.x,
                    self.y + 343.,
                    232.,
                    135.,
                    "Edit a triangle",
                    if pull {
                        "Click a face to extend it. The new cap inherits its skin and colour."
                    } else {
                        "Click a face to split it. Switch to Move to shape the new vertex."
                    },
                );
            }
            G::Place(_) | G::Reshape => {
                let reshape = w.gesture == G::Reshape;
                if reshape {
                    self.row(
                        169.,
                        choice("target", w.last.map_or_else(|| "Click a piece".into(), |id| format!("Piece at {id}"))),
                        A::Edit(F::VertexId),
                        "Click the clay in the viewport or enter a vertex number here",
                        w.last.is_some(),
                    );
                } else {
                    self.meter(169., F::Size, "Size");
                }
                for (i, name) in [if reshape { "Move" } else { "Place" }, "Scale", "Turn"].into_iter().enumerate() {
                    self.l.add(
                        self.x + 79. * i as f32,
                        self.y + 219.,
                        74.,
                        39.,
                        Shape::Tile,
                        Art::Label(name.into()),
                        act(A::Transform(i)),
                        ["Position in metres", "Stretch along each local axis", "Rotate around the centre in degrees"]
                            [i],
                        w.transform == i,
                    );
                }
                for (i, label) in ["X", "Y", "Z"].into_iter().enumerate() {
                    self.meter(
                        265. + i as f32 * 48.,
                        match w.transform {
                            1 => F::Stretch(i),
                            2 => F::Turn(i),
                            _ => F::Center(i),
                        },
                        label,
                    );
                }
                if reshape {
                    self.pair(
                        411.,
                        [
                            ("Apply", A::Apply, "Keep the previewed shape", w.last.is_some()),
                            ("Cancel", A::Cancel, "Discard the preview", false),
                        ],
                    );
                    self.row(
                        467.,
                        choice(
                            "target",
                            if w.fit && w.preview_error().is_some() { "Check fit" } else { "Fit to clay" },
                        ),
                        A::Fit,
                        w.preview_error()
                            .unwrap_or("Curve a thin piece over the nearest surface and follow its joints"),
                        w.fit,
                    );
                } else {
                    self.pair(
                        411.,
                        [
                            ("Place here", A::Apply, "Use the coordinates above", false),
                            ("On joint", A::Center, "Centre on the selected joint", false),
                        ],
                    );
                    self.row(
                        467.,
                        choice("morph", "Replace clay"),
                        A::ReplaceClay,
                        "Start with just this shape at the chosen coordinates. Keep joints and clips.",
                        false,
                    );
                }
            }
            _ => {
                self.meter(172., F::Radius, if w.point { "Brush off" } else { "Radius" });
                self.row(223., choice("target", "One point"), A::Point, "Move only the nearest vertex", w.point);
                self.id(271., false);
                if w.gesture == G::Smooth {
                    self.meter(327., F::Strength, "Strength");
                    self.row(382., choice("check", "Smooth"), A::Apply, "Smooth around the selected vertex", false);
                } else if w.field_value(self.bp, F::Vertex(0)).is_none() {
                    caption(
                        self.l,
                        self.x,
                        self.y + 333.,
                        232.,
                        147.,
                        "Pick a point",
                        "Drag the clay to shape it. Click a point to adjust its X, Y and Z here.",
                    );
                } else {
                    for (i, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
                        self.meter(323. + i as f32 * 50., F::Vertex(i), axis);
                    }
                }
            }
        }
    }
}
pub(super) fn apply_to_ages(l: &mut Rail, x: f32) {
    l.add(
        x,
        l.h - 79.,
        220.,
        51.,
        Shape::Tile,
        choice("dna", "Apply to all ages"),
        tool(Cmd::PromptAutoGen),
        "Regenerate all other life stages from the current one",
        false,
    );
}

pub(super) fn workspace(l: &mut Rail, y: f32, state: &StudioState, bp: &CreatureBlueprint) {
    let w = &state.tools.rig;
    let left = 16.;
    let right = l.w - 280.;
    if let Some(Change::Hold { name, bone, branch }) = &w.prompt {
        // The model stays visible during comparison. Hide controls that would
        // change the draft while the player is choosing the extent of a hold.
        l.items.clear();
        l.panel(right, y, 264., 528.);
        Pane { l, w, bp, x: right + 16., y }.hold_preview(bone, name, *branch);
        return;
    }
    let x = left + 16.;
    l.panel(left, y, 264., 528.);
    if let Some(rig) = bp.design.rig.as_ref() {
        if state.tools.shelf.game.is_none() {
            l.circle(
                l.w - 357.,
                l.h - 80.,
                "export",
                file(FileAction::Card),
                "Save an editable PNG card with all five forms",
            );
        }
        if state.tools.shelf.game.as_ref().is_none_or(|m| m.rules.forms) {
            apply_to_ages(l, x);
        }
        l.panel(right, y, 264., 528.);
        for (i, (icon, title, m, tip)) in [
            ("spine", "Joints", M::Bones, "Add and move joints"),
            ("morph", "Mesh", M::Mesh, "Shape the surface"),
            ("brush", "Weights", M::Weights, "Control which joints move the clay"),
            ("rotate", "Pose", M::Pose, "Bend and test the joints"),
            ("brush", "Finish", M::Finish, "Paint colour and material on the mesh"),
            ("next", "Clips", M::Clips, "Record and play poses over time"),
        ]
        .into_iter()
        .enumerate()
        {
            l.add(
                x + (i % 2) as f32 * 119.,
                y + 16. + (i / 2) as f32 * 48.,
                113.,
                41.,
                Shape::Tile,
                choice(icon, title),
                act(A::Mode(m)),
                tip,
                w.mode == m,
            );
        }
        l.line(x, y + 163., 232.);
        if w.mode == M::Clips {
            Pane { l, w, bp, x, y }.key_list();
            Pane { l, w, bp, x: right + 16., y }.clips();
            if w.field.is_some() {
                confirm(l, w);
            }
            return;
        }
        let n = rig.bones.len();
        let pages = n.div_ceil(PAGE);
        let page = w.page.min(pages.saturating_sub(1));
        for (i, icon) in ["back", "next"].into_iter().enumerate() {
            l.add(
                x + i as f32 * 194.,
                y + 170.,
                38.,
                36.,
                Shape::Flat,
                Art::Glyph(icon),
                act(A::Page(if i == 0 { -1 } else { 1 })),
                "Page through joints",
                false,
            );
        }
        l.items.push(Cell {
            rect: l.rect(x + 38., y + 170., 156., 36.),
            shape: Shape::Flat,
            art: Some(Art::Label(if pages > 1 {
                format!("Joints   {} / {}", page + 1, pages)
            } else {
                format!("{n} joint{}", if n == 1 { "" } else { "s" })
            })),
            action: None,
            tip: String::new(),
            active: false,
        });
        let direct = w.mode != M::Reduce;
        let pitch = if direct { 35. } else { 40. };
        for (i, bone) in rig.bones.iter().enumerate().skip(page * PAGE).take(PAGE) {
            let mut depth = 0;
            let mut p = bone.parent;
            while let Some(idx) = p.filter(|_| depth < 3) {
                p = rig.bones[idx as usize].parent;
                depth += 1;
            }
            let indent = depth as f32 * 9.;
            let title = joint_label(&bone.name, 19 - depth);
            let tip = bone
                .parent
                .map_or_else(|| bone.name.clone(), |j| format!("{}  /  {}", rig.bones[j as usize].name, bone.name));
            l.add(
                x + indent,
                y + 209. + (i % PAGE) as f32 * pitch,
                232. - indent,
                pitch - 3.,
                Shape::Flat,
                choice(if bone.parent.is_none() { "target" } else { "chain" }, title),
                act(A::Select(i)),
                tip,
                i == w.selected,
            );
        }
        if direct {
            let mut p = Pane { l, w, bp, x, y };
            p.pair(
                420.,
                [
                    (
                        if w.picking { "Cancel" } else { "Pick joint" },
                        A::Pick,
                        "Select the strongest joint under the pointer without editing clay",
                        w.picking,
                    ),
                    ("Focus", A::Focus, "Centre the camera on this joint. Frame shows the whole creature again", false),
                ],
            );
        }
        l.line(x, y + 465., 232.);
        if matches!(w.mode, M::Bones | M::Pose) {
            use rigging::Visibility as V;
            for (i, (v, title, tip)) in [
                (V::All, "All", "Show every joint"),
                (V::Local, "Local", "Show this joint and its direct connections"),
                (V::Hidden, "Hide", "Preview the figure without joint guides"),
            ]
            .into_iter()
            .enumerate()
            {
                l.add(
                    x + i as f32 * 79.,
                    y + 475.,
                    74.,
                    38.,
                    Shape::Tile,
                    Art::Label(title.into()),
                    act(A::Show(v)),
                    tip,
                    w.visibility == v,
                );
            }
        } else if w.mode == M::Finish && !w.flood {
            l.add(
                x,
                y + 475.,
                232.,
                38.,
                Shape::Tile,
                choice("target", w.last.map_or_else(|| "Vertex number".to_string(), |i| format!("Vertex  {i}"))),
                act(A::Edit(F::VertexId)),
                "Set the brush centre by vertex number",
                false,
            );
        } else if w.mode == M::Mesh {
            Pane { l, w, bp, x, y }.pair(
                475.,
                [
                    (
                        "Reshape",
                        A::Gesture(G::Reshape),
                        "Move, scale or turn a connected piece of clay",
                        w.gesture == G::Reshape,
                    ),
                    ("Rebuild", A::Mode(M::Reduce), "Fuse overlapping clay or simplify the mesh", false),
                ],
            );
        } else {
            l.add(
                x,
                y + 475.,
                232.,
                38.,
                Shape::Flat,
                Art::Label(format!("{} vertices", rig.skin.len())),
                act(A::Mode(M::Mesh)),
                "Inspect individual vertices",
                false,
            );
        }
        let mut pane = Pane { l, w, bp, x: right + 16., y };
        if w.picking {
            caption(pane.l, pane.x, y + 16., 232., 145., "Pick a joint",
                "Move over the clay to see which joint moves it most. Click to select that joint without changing the surface.");
            let name = w.hover.and_then(|i| rig.bones.get(i)).map(|b| joint_label(&b.name, 16));
            let share = w.vertex.and_then(|v| rig.skin.get(v)).and_then(|s| s.dominant());
            pane.l.line(pane.x, y + 172., 232.);
            caption(
                pane.l,
                pane.x,
                y + 187.,
                232.,
                86.,
                name.unwrap_or_else(|| "Under pointer".into()),
                share.map_or_else(
                    || "Point at the model".into(),
                    |(_, share)| format!("{:.1}% influence", share * 100.),
                ),
            );
            pane.row(280., choice("back", "Cancel pick"), A::Pick, "Return to editing", false);
            return;
        }
        match w.mode {
            M::Bones => pane.joint(),
            M::Mesh => pane.mesh(),
            M::Pose => pane.pose(),
            M::Weights => pane.weights(),
            M::Clips => unreachable!(),
            M::Finish => pane.finish(),
            M::Reduce => pane.reduce(),
        }
    } else {
        let mut p = Pane { l, w, bp, x, y };
        caption(
            p.l,
            x,
            y + 14.,
            232.,
            122.,
            "Rig this form",
            "Keep this shape and edit the joints, skin and vertices. You can undo the conversion.",
        );
        p.row(153., choice("chain", "Bind whole form"), A::Bind(false), "Capture all visible parts and motion", true);
        p.row(203., choice("torso", "Bind body only"), A::Bind(true), "Keep the current modular attachments", false);
        p.l.line(x, y + 266., 232.);
        caption(p.l, x, y + 280., 232., 105., "Start fresh", "Choose a simple shape and grow your own branches.");
        p.shapes(396., true);
        p.row(463., choice("back", "Back to Build"), A::Toggle, "Leave the rig tools", false);
    }
    if w.field.is_some() || w.prompt.is_some() {
        confirm(l, w);
    }
}

fn confirm(l: &mut Rail, w: &Workspace) {
    let x = (l.w - 498.) / 2.;
    let y = (l.h - 232.) / 2.;
    l.items.push(Cell {
        rect: l.rect(0., 0., l.w, l.h),
        shape: Shape::Scrim,
        art: None,
        action: None,
        tip: String::new(),
        active: false,
    });
    l.panel(x, y, 498., 232.);
    if w.working() {
        let title = match w.prompt {
            Some(Change::Soften { .. }) => "Softening joint weights…",
            Some(Change::Reduce { .. }) => "Simplifying the mesh…",
            _ => "Joining the clay…",
        };
        caption(
            l,
            x + 28.,
            y + 18.,
            442.,
            111.,
            title,
            "This can take a moment on a detailed model. Cancel keeps the current form unchanged.",
        );
        l.line(x + 28., y + 138., 442.);
        l.add(
            x + 161.,
            y + 158.,
            176.,
            50.,
            Shape::Tile,
            choice("close", "Cancel"),
            act(A::Cancel),
            "Keep the original form",
            false,
        );
        return;
    }
    let (title, body, ok) = match &w.prompt {
        Some(Change::Bind { body_only: false }) => (
            "Bind the whole form?",
            "The pieces become one editable mesh. Walk and Greet are kept. Other life stages stay as they are."
                .to_string(),
            "Bind",
        ),
        Some(Change::Bind { body_only: true }) => (
            "Bind just the body?",
            "The body becomes an editable mesh. Limbs and other attached parts keep their usual controls.".to_string(),
            "Bind",
        ),
        Some(Change::Fuse { detail, pieces, .. }) => (
            "Fuse overlapping clay?",
            format!("Rebuild {} at detail {detail}. Thin pieces and gaps can disappear. Point numbers change. Undo restores the original.",
                if pieces.is_empty() {"the whole form".to_string()} else {format!("{} selected pieces",pieces.len())}),
            "Fuse clay",
        ),
        Some(Change::Reduce { fraction }) => (
            "Simplify this mesh?",
            format!(
                "Aim to keep {:.0}% of faces. Vertex and triangle numbers will change. Undo restores the original.",
                fraction * 100.
            ),
            "Simplify",
        ),
        Some(Change::Shape { replace: true, .. }) => (
            "Replace the clay?",
            "Keep the joints and animations. This shape replaces the entire editable surface, including weights and paint. Undo restores it.".to_string(),
            "Replace clay",
        ),
        Some(Change::New { .. }) => (
            "Replace this form?",
            "Start with one shape and a root joint. Undo brings back the current form.".to_string(),
            "Replace",
        ),
        Some(Change::Remove { bone }) => (
            "Remove joint?",
            format!("The children and weights of {} will move to its parent.", shorten(bone, 30)),
            "Remove",
        ),
        _ => {
            let Some(e) = &w.field else {
                return;
            };
            (
                match e.field {
                    F::Name => "Joint name",
                    F::VertexId => "Vertex number",
                    F::FaceId => "Face number",
                    F::ClipName => "Clip name",
                    F::Seconds => "Time in seconds (0 to 60)",
                    F::Stretch(_) => "Axis scale",
                    F::Channel(_) => "Colour channel (0 to 255)",
                    F::Passes => "Smoothing passes (1 to 96)",
                    F::Retain => "Fraction to keep (0.05 to 0.95)",
                    F::Bend(_) | F::Turn(_) => "Angle in degrees",
                    F::Grip | F::Weight | F::Strength => "Value from 0 to 1",
                    _ => "Position or distance in metres",
                },
                e.display(40),
                "Apply",
            )
        }
    };
    caption(l, x + 28., y + 18., 442., 111., title, body);
    l.line(x + 28., y + 138., 442.);
    for (i, (icon, label, target)) in
        [("close", "Cancel", A::Cancel), ("check", ok, A::Confirm)].into_iter().enumerate()
    {
        l.add(
            x + 64. + i as f32 * 194.,
            y + 158.,
            176.,
            50.,
            Shape::Tile,
            choice(icon, label),
            act(target),
            label,
            i == 1,
        );
    }
}
