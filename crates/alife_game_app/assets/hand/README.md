# The Shaper’s hand

The editable rig in `wizard-god-hand.blend` supplies the five pose actions.
The builder sculpts a continuous palm and thumb web, binds the skin and
nail beds, animates the fingers and adds a glazed cuff with gold inlay.
The game applies Ferracotta's terracotta surface to the skin at load time.
The five poses supply joint rotations to the live solver. It moves three
joints per finger, sizes the grip to the object or creature wrist and
positions the cursor from the solved fingertips. The game never plays
the Blender clips over the hand. Press **Ctrl + Shift + H** while the
hand is visible to inspect those same joints in the world.

Grab closes tip to tip. Carry spans a ball of radius 0.30 in hand space.
The game solves intermediate grips from these two poses. At close zoom
the pads rest higher on a large ball so the wrist keeps its screen size.
The recorded gap measures bone ends. The builder checks the posed skin
for fingertip contact and clearance around the ball. For every pose it
also checks that each fingertip tapers in both width and depth and that
the nail stays close to the skin.

From the repository root, with Blender 5.2 and Python with NumPy and
scikit-image on PATH, run the following commands.

```powershell
blender -b --factory-startup --python-exit-code 1 -P scripts/build_shaper_hand.py -- --review --blend-review
python scripts/register_approved_art.py
```

Open `target/shaper-hand/shaper-hand.blend` to pose the dressed hand.
It opens in Pose Mode with the thumb base selected and the armature
visible through the skin. Review renders are in the same folder.
After building the rig, run `blender -b --factory-startup --python-exit-code 1 -P scripts/build_shaper_hand.py -- --review-grip`
to inspect the Pinch and Carry contacts at full size. The side and palm
views of Carry each have a matching shot with the ball hidden. This
command leaves the game asset and the saved Blender scene untouched.
Open `target/shaper-hand/Pose-review-3D.html` to rotate the exported
hand offline, zoom in on the fingertips and toggle the skeleton. The
viewer uses its own lights and a teal test sphere. Use the live game
captures below for the Ferracotta material and grip transitions.

The builder exports `wizard-god-hand.glb` and measures the fingertip and
pinch positions in `hand-specification.json`. If the rig changes, compare
those positions against `POSE_CONTACTS` in the game renderer.
Run `validate-production-assets` on the game executable after an export.

To inspect the live solver, run `cargo test --locked -p alife_game_app --features production-voxel-frontend --lib render_hand_rig -- --ignored --test-threads=1`.
The hidden game window captures the animated skin beside its skeleton
in `target/shaper-hand/live`. The same folder contains side, palm, game
and fingertip views for Pinch and Carry, with and without the test ball.

The matching HUD keys have their own editable mesh generator at
`scripts/build_care_keys.py`. Their baked lighting requires no runtime 3D views.
