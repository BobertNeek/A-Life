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
                    if w.coat { w.material.map_or("Base coat", |m| m.label()) } else { "Material" },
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

    pub(super) fn clips(&mut self) {
        let w = self.w;
        let clip = w.clip(self.bp);
        let count = clip.map_or(0, |c| c.keys.len());
        let at_key = clip.is_some_and(|c| c.keys.iter().any(|k| (w.seconds - k.time).abs() < 0.0001));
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
        self.pair(
            216.,
            [
                ("Prev key", A::StepKey(false), "Go back one key", false),
                ("Next key", A::StepKey(true), "Advance one key", false),
            ],
        );
        self.pair(
            262.,
            [
                ("Edit pose", A::LoadPose, "Copy this frame to Pose for editing", false),
                ("Delete key", A::EraseKey, "Remove the key at the current time", false),
            ],
        );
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
                309.,
                choice("check", if at_key { "Replace key" } else { "Save key" }),
                A::Record,
                "Record the joint angles from Pose at the current time",
                false,
            );
        }
        caption(self.l,self.x,self.y+362.,232.,151.,format!("{count} keys  ·  {:.2} s",clip.map_or(0.,|c|c.duration())),"Bend joints in Pose. Set a time here and save a key. Drag Time to preview, or type a later time to extend the clip.");
    }
    pub(super) fn reduce(&mut self) {
        let Some(mesh) = self.bp.design.source.as_ref() else { return };
        let n = mesh.triangles.len();
        caption(
            self.l,
            self.x,
            self.y + 14.,
            232.,
            98.,
            "Simplify mesh",
            format!("{} vertices\n{n} triangles", mesh.vertices.len()),
        );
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
        self.row(420., choice("back", "Back to Mesh"), A::Mode(M::Mesh), "Return to shape tools", false);
    }
}
