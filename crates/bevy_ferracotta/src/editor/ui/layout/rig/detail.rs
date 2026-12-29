use super::*;
use rigging::Scope;

impl Pane<'_> {
    pub(super) fn finish(&mut self) {
        let w = self.w;
        self.pair(
            8.,
            [
                ("Brush", A::Mask(Scope::Brush), "Paint where the pointer touches", w.scope == Scope::Brush),
                ("Whole mesh", A::Mask(Scope::All), "Include every shell", w.scope == Scope::All),
            ],
        );
        self.pair(
            51.,
            [
                (
                    "Joint",
                    A::Mask(Scope::Bone),
                    "Limit changes to vertices led by the selected joint",
                    w.scope == Scope::Bone,
                ),
                ("Shell", A::Mask(Scope::Shell), "Limit changes to a connected piece of clay", w.scope == Scope::Shell),
            ],
        );
        self.pair(
            97.,
            [
                (
                    match (w.coat, w.material) {
                        (false, _) => "Material",
                        (true, None) => "Base coat",
                        (true, Some(SurfaceTexture::Terracotta)) => "Terracotta",
                        (true, Some(SurfaceTexture::Metal)) => "Metal",
                        (true, Some(material)) => material.label(),
                    },
                    A::Coat,
                    "Toggle material changes",
                    w.coat,
                ),
                ("Colour", A::Tint, "Toggle colour changes", w.tint),
            ],
        );
        let mut y = 142.;
        if w.coat {
            for (i, m) in SurfaceTexture::ALL.into_iter().enumerate() {
                self.l.add(
                    self.x + 39. * (i % 6) as f32,
                    self.y + y + 37. * (i / 6) as f32,
                    36.,
                    35.,
                    Shape::Flat,
                    Art::FinishSample(m, if w.tint { w.channels } else { self.bp.coat.primary_rgb }),
                    act(A::Material(Some(m))),
                    m.label(),
                    w.material == Some(m),
                );
            }
            y += 76.;
        }
        if w.tint {
            for (i, label) in ["Red", "Green", "Blue"].into_iter().enumerate() {
                self.meter(y, F::Channel(i), label);
                y += 46.;
            }
            self.meter(y, F::Strength, "Opacity");
            y += 46.;
        }
        if w.flood && w.scope != Scope::Brush {
            self.id(y, false);
        } else {
            self.meter(y, F::Radius, "Radius");
        }
        y += 46.;
        if w.scope != Scope::Brush {
            self.pair(
                y,
                [
                    ("Fill", A::Flood, "Switch between filling a region and brushing inside it", w.flood),
                    (
                        "Clear finish",
                        A::Material(None),
                        "Return painted material to the base surface",
                        w.coat && w.material.is_none(),
                    ),
                ],
            );
        } else {
            self.pair(
                y,
                [
                    ("One point", A::Point, "Toggle the brush between one vertex and a patch", w.point),
                    (
                        "Clear finish",
                        A::Material(None),
                        "Restore the underlying coat material",
                        w.coat && w.material.is_none(),
                    ),
                ],
            );
        }
        y += 43.;
        self.row(
            y,
            choice("check", if w.flood { "Fill selection" } else { "Paint selection" }),
            A::Apply,
            "Apply to the selection, or click the surface directly",
            false,
        );
        if y < 370. {
            caption(
                self.l,
                self.x,
                self.y + y + 49.,
                232.,
                460. - y,
                "Paint the surface",
                match w.scope {
                    Scope::Shell => "Click a piece of clay to choose its connected surface.",
                    Scope::Bone => "Choose a joint on the left. Paint only where it has the most influence.",
                    _ => "Click on the model to apply the finish. Enable Colour to mix a tint.",
                },
            );
        }
    }

    pub(super) fn key_list(&mut self) {
        let w = self.w;
        if let Some(clip) = w.clip(self.bp) {
            let current = self.current_key();
            let pages = clip.keys.len().div_ceil(PAGE);
            let page = w.key_page.min(pages.saturating_sub(1));
            for (i, icon) in ["back", "next"].into_iter().enumerate().filter(|_| pages > 1) {
                self.l.add(
                    self.x + 194. * i as f32,
                    self.y + 170.,
                    38.,
                    36.,
                    Shape::Flat,
                    Art::Glyph(icon),
                    act(A::KeyPage(if i == 0 { -1 } else { 1 })),
                    "Browse saved keys",
                    false,
                );
            }
            self.l.items.push(Cell {
                rect: self.l.rect(self.x + 38., self.y + 170., 156., 36.),
                shape: Shape::Flat,
                art: Some(Art::Label(if pages > 1 {
                    format!("Keys   {} / {pages}", page + 1)
                } else {
                    "Saved poses".into()
                })),
                action: None,
                tip: String::new(),
                active: false,
            });
            for (i, key) in clip.keys.iter().enumerate().skip(page * PAGE).take(PAGE) {
                self.l.add(
                    self.x,
                    self.y + 209. + (i % PAGE) as f32 * 41.,
                    232.,
                    37.,
                    Shape::Tile,
                    choice("rotate", format!("Key {}    {} s", i + 1, key_time(key.time))),
                    act(A::GoKey(i)),
                    "Preview this exact pose. Edit pose opens its joints",
                    current == Some(i),
                );
            }
        } else {
            caption(
                self.l,
                self.x,
                self.y + 180.,
                232.,
                142.,
                "First pose",
                "Bend joints in Pose, then save a key here. Each key remembers all the joint angles.",
            );
            self.row(335., choice("rotate", "Bend joints"), A::Mode(M::Pose), "Edit the working pose", false);
        }
        self.l.line(self.x, self.y + 465., 232.);
        self.row(
            474.,
            choice("next", "Extend by 1 s"),
            A::Extend,
            "Add a second to the timeline and move to the end",
            false,
        );
    }

    pub(super) fn clips(&mut self) {
        let w = self.w;
        let clip = w.clip(self.bp);
        let count = clip.map_or(0, |c| c.keys.len());
        let at_key = self.current_key().is_some();
        self.row(
            12.,
            choice("rename", shorten(&w.clip_name, 18)),
            A::Edit(F::ClipName),
            "Set the name for recording. Existing clips keep their keys.",
            false,
        );
        self.pair(
            58.,
            [
                ("Previous", A::StepClip(false), "Choose the previous clip", false),
                ("Next", A::StepClip(true), "Choose the next clip", false),
            ],
        );
        self.pair(
            104.,
            [
                ("New clip", A::NewClip, "Name a new sequence, then save the first pose", false),
                (if w.playing { "Pause" } else { "Play" }, A::Play, "Preview this clip on the model", w.playing),
            ],
        );
        self.l.line(self.x, self.y + 155., 232.);
        self.meter(166., F::Seconds, "Time");
        if clip.is_some() {
            self.pair(
                216.,
                [
                    ("Prev key", A::StepKey(false), "Go to the previous saved key", false),
                    ("Next key", A::StepKey(true), "Go to the next saved key", false),
                ],
            );
            self.l.add(
                self.x,
                self.y + 262.,
                113.,
                39.,
                Shape::Tile,
                Art::Label("Edit pose".into()),
                act(A::LoadPose),
                "Copy this frame to Pose for editing",
                false,
            );
            self.l.items.push(Cell {
                rect: self.l.rect(self.x + 119., self.y + 262., 113., 39.),
                shape: if at_key { Shape::Tile } else { Shape::Flat },
                art: Some(Art::Label(if at_key { "Delete key" } else { "No key here" }.into())),
                action: at_key.then(|| act(A::EraseKey)),
                tip: if at_key {
                    "Remove the key at this time"
                } else {
                    "Use Prev key or Next key to select a saved pose"
                }
                .into(),
                active: false,
            });
        }
        if w.preview_clip && clip.is_some() {
            self.row(
                309.,
                choice("rotate", "Show working pose"),
                A::ShowPose,
                "Return to your joint edits before recording a key",
                false,
            );
        } else {
            self.row(
                if clip.is_some() { 309. } else { 216. },
                choice("check", if at_key { "Replace key" } else { "Save key" }),
                A::Record,
                "Record the joint angles from Pose at the current time",
                false,
            );
        }
        if let Some(clip) = clip {
            self.pair(
                355.,
                [
                    (
                        if clip.eyelids { "Drives blink" } else { "Use to blink" },
                        A::Eyelids,
                        if clip.eyelids {
                            "Stop using this clip for blinking and sleep"
                        } else {
                            "Assign to blinking and sleep. Start open and end closed. A clip can have one role."
                        },
                        clip.eyelids,
                    ),
                    (
                        if clip.walk { "Drives walk" } else { "Use to walk" },
                        A::Walk,
                        if clip.walk {
                            "Restore the original walk and keep this clip"
                        } else {
                            "Loop while moving. Match the first and last pose. A clip can have one role."
                        },
                        clip.walk,
                    ),
                ],
            );
            self.row(
                401.,
                choice("next", if clip.greet { "Drives greeting" } else { "Use to greet" }),
                A::Greet,
                if clip.greet {
                    "Restore the original greeting and keep this clip"
                } else {
                    "Use this clip when signalling. A clip can have one role."
                },
                clip.greet,
            );
        }
        let hint = if clip.is_some_and(|c| c.eyelids) {
            "End with eyes closed."
        } else if clip.is_some_and(|c| c.walk) {
            "Match the first and last pose."
        } else if clip.is_some_and(|c| c.greet) {
            "Plays when signalling."
        } else if w.preview_clip && clip.is_some() {
            "Edit pose opens this frame."
        } else if clip.is_some() {
            "Extend to add the next key."
        } else {
            "Save a key, extend the time, then bend the joints for your next pose."
        };
        caption(
            self.l,
            self.x,
            self.y + if clip.is_some() { 448. } else { 269. },
            232.,
            if clip.is_some() { 70. } else { 151. },
            format!(
                "{count} {}  ·  {:.2} s",
                if count == 1 { "key" } else { "keys" },
                clip.map_or(0., |c| c.duration())
            ),
            hint,
        );
    }
    pub(super) fn reduce(&mut self) {
        let Some(mesh) = self.bp.design.source.as_ref() else { return };
        let n = mesh.triangles.len();
        let fusing = self.w.fusing;
        self.pair(
            12.,
            [
                ("Simplify", A::Fuse(false), "Keep seams and the reach of each joint in rest and full bend", !fusing),
                ("Fuse clay", A::Fuse(true), "Join overlapping pieces into a continuous surface", fusing),
            ],
        );
        caption(
            self.l,
            self.x,
            self.y + 60.,
            232.,
            67.,
            format!("{n} triangles"),
            format!("{} vertices", mesh.vertices.len()),
        );
        if fusing {
            self.meter(133., F::Detail, "Detail");
            self.meter(183., F::Softness, "Smooth");
            let count = self.w.pieces.len();
            self.row(
                234.,
                choice("target", if count == 0 { "All pieces".into() } else { format!("{count} picked   ·   Clear") }),
                A::ClearPieces,
                "Clear the selection to rebuild the whole surface",
                count > 0,
            );
            caption(
                self.l,
                self.x,
                self.y + 280.,
                232.,
                82.,
                "Click clay to select",
                "Only amber pieces join. More detail keeps fine gaps.",
            );
            self.row(367., choice("morph", "Fuse clay"), A::Apply, "Review before joining the clay", true);
        } else {
            self.meter(130., F::Retain, "Keep");
            caption(
            self.l,
            self.x,
            self.y + 190.,
            232.,
            155.,
            format!("Aim for {:.0} faces", n as f32 * self.w.retain),
            "Keep joints and animations. Fine detail may soften. Material edges and seams can keep the count higher.",
        );
            self.row(367., choice("morph", "Simplify mesh"), A::Apply, "Review the change before simplifying", true);
        }
        self.row(420., choice("back", "Back to Mesh"), A::Mode(M::Mesh), "Return to shape tools", false);
    }
}
