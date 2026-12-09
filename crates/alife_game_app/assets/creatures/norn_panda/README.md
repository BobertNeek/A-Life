# Norn Panda

The game rig contains 33,364 body and whisker triangles, 7,500 fur-card triangles, 103 joints, 80 animated performances and 42 Blender pose assets. The source reference and character were supplied for this project.

![Norn Panda running, carrying, eating, climbing, and expressing joy and fear](performance-preview.webp)

## Play in Bevy

From the repository root, run `cargo run -p alife_game_app --features bevy-app --example norn_panda`. The viewer loads the adjacent game asset from the crate's assets directory. Use `-- --model "path/to/character.glb" --clip "Eat and chew"` to select a different copy or starting clip.

Left and right arrows change the action. Space pauses playback. F layers spring motion over the baked motion of the ten four-joint fur locks. The reusable `norn_fur` crate exposes `NornFurPlugin` and the `NornFur` scene-root component. The springs preserve segment length and collide against head and torso capsules. H toggles fur shadow casting. The body keeps its shadows. Hair uses a double-sided alpha mask with a 0.5 cutoff.

## Animate in Blender

Open `norn_panda.blend` in Blender 5.2. Select the skeleton. In Pose Mode, the Action Editor lists the performances by group. The Asset Browser under Current File contains single-frame assets prefixed with **Pose**. Choose a clip and use **Frame Scene Range** in the Action Editor to play its full length at 24 fps.

Use the **Grip.L**, **Grip.R** and **Mouth socket** bones to attach props. Each **Blink** bone has an independent **Closure** slider. For a traveling gait choose **Walk forward** or **Run forward**. **Walk** and **Run** cycle in place. The climbing, swimming and carrying cycles can follow a path or character controller.

The game file packs the 4K body color atlas, 2K selected-to-active tangent normal and ambient occlusion bakes, and 1K hair color, coverage, normal and flow maps. The GLB embeds its render textures and includes the baked fur-bone animation in every clip.

## Action library

**Idle**

Easy breathing, Look around, Listen, Stand alert, Sit idle, Sleep curled.

**Travel**

Walk, Run, Walk forward, Run forward, Walk backwards, Sneak, Sidestep left, Sidestep right, Carry walk, Climb up, Climb down, Swim freestyle, Swim breaststroke, Tread water.

**Movement**

Jump up, Jump forward, Hop, Land, Sit down, Stand up, Lie down, Wake up, Turn left, Turn right, Full-body stretch, Crouch, Rise from crouch.

**Interaction**

Reach forward left, Reach forward right, Reach overhead, Reach low, Grab left, Grab right, Pick up with both paws, Lift overhead, Carry hold, Put down, Release left, Release right, Eat and chew, Drink, Push, Pull, Throw underhand, Dig, Sniff, Groom face.

**Gesture**

Wave left, Wave right, Point, Beckon, Nod yes, Shake no, Bow, Celebrate, Listen closely, Shrug.

**Emotion**

Joy, Contentment, Affection, Pride, Playfulness, Curiosity, Alertness, Surprise, Fear, Sadness, Anger, Disgust, Confusion, Shyness, Fatigue, Frustration, Excitement.

The asset manifest records the SHA-256 digests for the GLB and editable rig.
