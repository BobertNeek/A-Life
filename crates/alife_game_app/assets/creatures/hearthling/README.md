# Hearthling production model

For the original Blender commands below, use the [builders from revision `340e9017`](../../../../../README.md#reproducing-older-builds).

`hearthling.blend` is the editable biped. The renderer samples the skinned
`hearthling.glb` and its detail and age variants between committed world poses.
Walk and Carry walk cover 0.36 model units per cycle. Run covers 0.704.
These distances come from the planted foot tracks and scale with the creature's
forward size and life stage. All three clips share the same left-foot phase.
When a carrier stops, the final planted pose of Pick up with both paws keeps
the grip steady. Body turns accelerate and brake at display rate with a
2.7 rad/s speed limit. Gaze moves separately. A stationary turn advances
the step phase by the displayed arc at the feet.

During ordinary idle, the existing Hungry expression adds a small forward ear
lean with a short fade. Pain, fear, sleep, movement, and player holding take
priority; returning to Neutral fades the cue out. Pause freezes its blend.
This is transient presentation state reconstructed after loading, not a change
to biology, learned behavior, saved creature identity, or the shipping model.

## Current sculpt and gait

From the repository root, use Python with NumPy and SciPy, then Blender 5.2.
Keep revisions `c0fe074a` and `d7d120c1` available for the reference proportions
and spring-fur rig. The fitter rebuilds the adult, elder and both distance
meshes. The Blender step imports the fitted adult and its 24 actions. Each
step refreshes its own production manifest entries.

```sh
python scripts/fit_hearthling.py
blender -b --python-exit-code 1 -P scripts/render_hearthling_hero.py -- editable
python scripts/test_hearthling_gait.py
python scripts/test_hearthling_skin_bounds.py
```

The eye fit expands the globes, socket rims and blink shapes together.
The anatomy pass rounds the rear skull, blends the shoulder and chest weights
and distributes bends across the elbows, hips and knees. The gait pass solves
both legs against planted foot paths without changing the bind skeleton.

## Earlier sculpt history

The older 34-joint pipeline in `scripts/export_hearthling.py` and the notes
below describe previous assets. Running that exporter replaces the current rig.

All groom textures use UV0. Adult and Elder albedo use sRGB. Sample the tangent
normal, packed roughness/AO, flow and ear masks as linear data. In
`groom/roughness-ao.png`, R is occlusion, G is roughness and B is metallic.
Decode `groom/fur-flow.png` RG as `2 * rg - 1` in the glTF tangent basis.
B controls fur coverage. In `groom/ear-sss.png`, R increases toward the thin
ear membrane. The fur cards use `groom/guard-hairs.png` and a 0.27 alpha cutoff.
The distance GLBs contain six adult materials followed by six Elder counterparts
in matching order. Run `python scripts/build_hearthling_lod_verify.py` to check
the animation streams, material variants and sampled silhouettes.

The selected 09/16/19 pass rounds the existing digits and palm transition,
softens the crown, and bakes finer fur relief into the existing shared atlas.
The cream upper-bib projects less like stacked collars and its lower tips taper
centrally; ear-lock tips are staggered toward the selected 16/19 references.
Topology, vertex colours, skin weights and the shared-material budget are retained.
`refine_hearthling_coat.py` can apply this follow-up once to a pre-pass editable
checkpoint; the full source exporter includes the same pass.
`refine_hearthling_selected.py` applies it reproducibly before the fur bake;
the original source, rig and three clips remain the starting point. Runtime
compact/neutral/broad paw proportions read the saved arm-family choice and reuse
the existing hand bones, with a neutral fallback for unrecognised families.
The re-import review checks every authored frame at compact, neutral and broad
paw scales, then renders the three clips and facial blinks. Set
`HEARTHLING_REVIEW_CPU=1` for CPU Cycles review; these previews are asset checks,
not native gameplay or frame-time evidence.

## Chubby raccoon-shaped extremities (2026-10-28)

The existing Hearthling now has five rounded, varied-length digits per hand,
a short fifth side digit and cushioned palm, plus five distinct toes and a longer,
flatter sole. This changes the extremities, not the selected creature identity.
Palm pads and finger curl share the same side; fifth-digit placement is mirrored
with the correct chirality. The wrist is welded into the forearm and the ankle
into the leg, rather than covering either joint with overlapping mitten shapes.

The native source retains the original 34-joint rig and three clips. Individual
fingers do not add bones or independently animate; they reuse each existing hand
bone and the compact/neutral/broad presentation scale. The six materials, one
packed normal atlas and its two texture registrations are unchanged. New smooth
surfaces use a checked, flat corner of that atlas. The original sculpt and all
prior refinement stages remain the reproducible source chain.

`refine_hearthling_extremities.py` applies this pass once to a pre-extremity
checkpoint (for example the editable asset at commit `240f434c`). Reapplication
is rejected before writing. To keep a review export separate:

```sh
blender --background --python-exit-code 1 --python scripts/refine_hearthling_extremities.py -- --source /path/to/pre-pass/hearthling.blend --output-dir /path/to/review
```

The full `export_hearthling.py` pipeline includes the same pass after the fur
bake. Bridge tessellation is explicitly nondegenerate, and the entry point checks
3D and UV area for every new hand/foot triangle before saving. The re-import
review covers 1,305 clip/profile samples, including quarter-frame sleep poses,
plus grounding and eye occlusion; CPU Cycles previews are not a native
gameplay/FPS benchmark.

| Shipping cost | Before | This pass |
| --- | ---: | ---: |
| Triangles | 32,694 | 32,718 |
| Exported vertices | 33,027 | 33,952 |
| GLB bytes | 3,067,564 | 3,123,208 |
| Meshes / material primitives | 1 / 6 | 1 / 6 |

The increase is 24 triangles, 925 exported vertices and 55,644 bytes, without new
material, texture, joint or clip cost. Native frame-time impact remains unmeasured.

### Sleep hand clearance

An animated audit found the existing left hand crossing the folded knee/thigh
in the seated sleep pose, including before the raccoon-shaped extremity pass.
The sleep clip now lifts the existing left upper-arm joint by 0.18 radians;
the approved hand/foot geometry, rig, materials and all idle/walk channel values
are unchanged. At that revision the GLB was 3,122,928 bytes with the same
geometry cost.

`refine_hearthling_sleep_pose.py --source /path/to/pre-clearance/hearthling.blend
--output-dir /path/to/review` applies this once to the accepted native checkpoint;
the full exporter includes the same correction. The re-import review now also
rejects hand-versus-thigh/shin surface intersections on both sides at 289
quarter-frame samples across the 73-frame sleep clip, at compact, neutral and
broad paw scales. This discrete sampling is not a continuous-time guarantee.
This is asset-level pose validation, not native locomotion, contact physics
or FPS qualification.

### Tail tuft tunnel repair

A small see-through tunnel in the tuft is closed with a local surface repair.
The repair reuses existing vertices and skin weights; the selected shape, rig,
materials and animation channels are preserved. The resulting GLB has 32,714
triangles, 33,956 exported vertices and 3,123,144 bytes, with six material
primitives. These are asset counts, not a native frame-time measurement.

`scripts/repair_hearthling_tail.py` applies the guarded repair to an isolated
native checkpoint, and the full source exporter includes it. The re-import
review checks a 121-ray grid from each side of the neutral idle tail aperture,
in addition to the pose, grounding and eye checks above.
`scripts/test_hearthling_tail_deformation.py` reimports the shipping GLB and
checks cap intersections at quarter-frame samples across all three clips and
three inherited tail scales. These discrete asset checks are not a
continuous-time or native-gameplay guarantee.
