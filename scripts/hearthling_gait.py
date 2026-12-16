"""Bake distance-matched gait cycles on the existing Hearthling leg chains."""

import numpy as np
from scipy.spatial.transform import Rotation


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def swing(rest, direction):
    """Shortest swing from the bind vector, without adding a twist at the knee."""
    a, b = unit(rest), unit(direction)
    return Rotation.from_quat(np.column_stack((np.cross(a, b), 1 + b @ a)))


def ease(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def foot_path(phase, run):
    # A cubic return matches both the position AND backward velocity of the
    # planted foot at takeoff and landing. Both sides share the same contact.
    stride, stance, lift = (0.704, 0.35, 0.083) if run else (0.36, 0.54, 0.048)
    flight = np.clip((phase - stance) / (1 - stance), 0, 1)
    reach = stride * (stance / 2 - phase + ease(flight))
    roll = (
        -7 * (1 - ease(phase / (0.27 * stance)))
        + 12 * ease((phase / stance - 0.69) / 0.31)
        - 19 * ease(flight)
    )
    angle = np.radians(roll)
    # Roll off the heel and onto the toe pad. Keep the planted sole at
    # bind height, with zero vertical velocity as it enters and leaves stance.
    rise = np.maximum(0.149 * np.sin(angle), -0.039 * np.sin(angle))
    rise += 0.059 * (np.cos(angle) - 1) + lift * np.sin(np.pi * flight) ** 2
    return np.column_stack((np.zeros_like(phase), rise, reach)), angle


def bake_gaits(doc, data, arr):
    nodes = {n["name"]: n for n in doc["nodes"]}
    root = Rotation.from_quat(nodes["Root"]["rotation"])
    pelvis = root * Rotation.from_quat(nodes["Pelvis"]["rotation"])
    origin = root.apply(nodes["Pelvis"]["translation"])

    def append(values):
        values = np.ascontiguousarray(values, dtype="<f4")
        view = {"buffer": 0, "byteOffset": len(data), "byteLength": values.nbytes}
        doc["bufferViews"].append(view)
        data.extend(values.tobytes())
        return len(doc["bufferViews"]) - 1

    def bake_cycle(clip):
        run = clip["name"] == "Run"
        tracks = {
            (doc["nodes"][ch["target"]["node"]]["name"], ch["target"]["path"]): clip[
                "samplers"
            ][ch["sampler"]]
            for ch in clip["channels"]
        }
        # Sample every frame rather than every second frame. Odd half-cycles
        # (notably the nine-frame run step) now land exactly on the contact.
        duration = arr(doc, data, tracks["Pelvis", "translation"]["input"])[-1, 0]
        time = np.linspace(0, 1, round(duration * 24) + 1)
        timeline = len(doc["accessors"])
        doc["accessors"].append(
            {
                "bufferView": append(time * duration),
                "componentType": 5126,
                "type": "SCALAR",
                "count": len(time),
                "min": [0.0],
                "max": [float(duration)],
            }
        )

        def write(bone, values, path="rotation"):
            sampler = tracks[bone, path]
            sampler["input"] = timeline
            acc = doc["accessors"][sampler["output"]]
            # Each track owns its output view. The fitter repacks views at the end.
            view = doc["bufferViews"][acc["bufferView"]]
            values = np.ascontiguousarray(values, dtype="<f4")
            values[-1] = values[0]
            view.update(byteOffset=len(data), byteLength=values.nbytes)
            acc["count"] = len(values)
            data.extend(values.tobytes())

        # Two shallow compressions per cycle, transferring weight onto the
        # supporting side. Limit hip height by both legs' reach before IK.
        phase = 2 * np.pi * time
        hips = np.zeros((len(time), 3))
        hips[:, 0] = 0.010 * np.sin(phase)
        hips[:, 1] = (
            0.224 - 0.021 * np.cos(2 * phase)
            if run
            else 0.231 - 0.009 * np.cos(2 * phase)
        )

        def prepare_leg(side, offset):
            thigh, shin, foot, toe = [
                f"{bone}.{side}" for bone in ("Thigh", "Shin", "Foot", "Toe")
            ]
            upper = pelvis * Rotation.from_quat(nodes[thigh]["rotation"])
            lower = upper * Rotation.from_quat(nodes[shin]["rotation"])
            sole = lower * Rotation.from_quat(nodes[foot]["rotation"])
            socket = pelvis.apply(nodes[thigh]["translation"])
            femur = upper.apply(nodes[shin]["translation"])
            tibia = lower.apply(nodes[foot]["translation"])
            a, b = np.linalg.norm(femur), np.linalg.norm(tibia)
            delta, pitch = foot_path((time + offset) % 1, run)
            ankle = origin + socket + femur + tibia + delta
            horizontal = (ankle - socket - hips)[:, [0, 2]]
            reach = np.sqrt((a + b - 0.003) ** 2 - (horizontal**2).sum(1))
            limit = ankle[:, 1] - socket[1] + reach
            # Ease into the extension limit to avoid a straight-knee pop.
            hips[:, 1] -= np.logaddexp(0, (hips[:, 1] - limit) * 450) / 450

            # Solve both chains only after the lower of the two hip limits
            # is known. Keep the original length of every segment.
            def solve():
                line = ankle - (hips + socket)
                length = np.linalg.norm(line, axis=1, keepdims=True)
                axis = line / length
                pole = unit(femur - unit(femur + tibia) * (femur @ unit(femur + tibia)))
                bend = unit(pole - axis * (axis @ pole)[:, None])
                along = (a * a - b * b + length**2) / (2 * length)
                knee = axis * along + bend * np.sqrt(a * a - along**2)
                thigh_rot = swing(femur, knee) * upper
                shin_rot = swing(tibia, line - knee) * lower
                foot_rot = Rotation.from_euler("x", pitch[:, None]) * sole
                write(thigh, (pelvis.inv() * thigh_rot).as_quat())
                write(shin, (thigh_rot.inv() * shin_rot).as_quat())
                write(foot, (shin_rot.inv() * foot_rot).as_quat())
                if (toe, "rotation") in tracks:
                    write(toe, np.tile(nodes[toe]["rotation"], (len(time), 1)))

            return solve

        left = prepare_leg("L", 0.0)
        right = prepare_leg("R", 0.5)
        write("Pelvis", root.inv().apply(hips), "translation")
        left()
        right()

    for clip in doc["animations"]:
        if clip["name"] in ("Walk", "Carry walk", "Run"):
            bake_cycle(clip)
