# Norn Panda

The game rig contains 33,364 body and whisker triangles, 7,500 fur-card triangles, 103 joints, 80 animated performances and 42 Blender pose assets. The source reference and character were supplied for this project.

![Norn Panda running, carrying, eating, climbing, and expressing joy and fear](performance-preview.webp)

## Use the rig in Bevy 0.20.1

With the game crate's asset root, load `creatures/norn_panda/norn_panda.glb#Scene0` for the rig. Load the same path without `#Scene0` as a `Gltf` to look up the 80 clips in `named_animations`, including `Eat and chew`. For a visual preview, use the animation above or open the Blender source below.

The [fur plugin](../../../src/production_voxel_renderer/hearthling/norn_fur.rs) lives in the Hearthling renderer. Its `NornFur` component adds spring motion to the ten four-joint locks. The [distance budget](../../../src/production_voxel_renderer/hearthling/spring_fur.rs) controls which nearby creatures simulate the locks. The GLB uses a double-sided alpha mask for fur with a 0.5 cutoff.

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

**Selected interactions**

Reach forward left, Reach forward right, Reach overhead, Reach low, Grab left, Grab right, Pick up with both paws, Lift overhead, Carry hold, Put down, Release left, Release right, Eat and chew, Push, Pull, Throw underhand, Dig, Sniff, Groom face.

**Gesture**

Wave left, Wave right, Point, Beckon, Nod yes, Shake no, Bow, Celebrate, Listen closely, Shrug.

**Emotion**

Joy, Contentment, Affection, Pride, Playfulness, Curiosity, Alertness, Surprise, Fear, Sadness, Anger, Disgust, Confusion, Shyness, Fatigue, Frustration, Excitement.

The asset manifest records the SHA-256 digests for the GLB and editable rig.
