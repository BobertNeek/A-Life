"""Colab end of the SSH connection. Only the MPEG transport stream goes to stdout."""

import json
import os
import secrets
import shutil
import subprocess as sp
import sys
import threading
import time
from pathlib import Path

from Xlib import XK, X, display, protocol
from Xlib.ext import xtest


def game_command(size, smoke):
    # Keep the fixture immutable. Each VM restores the same absolute paths,
    # including the save's sibling journals, slots, settings and lineage data.
    player = Path(os.environ["LOCALAPPDATA"])
    template = Path("crates/alife_game_app/environment_manifest.json")
    manifest = json.loads(template.read_text())
    scenario = manifest["scenarios"][0]
    shutil.copytree(template.parent / scenario["fixture_root"], player, dirs_exist_ok=True)
    scenario["fixture_root"] = str(player)
    worlds = list(player.glob("phase3-new-game-*.json"))
    args = ["./target/release/alife_game_app", "production-voxel",
            "--require-gpu", "--graphics-backend", "vulkan", "--brain-policy", "gpu-required",
            "--resolution", size, "--ui-settings", str(player / "ui.json")]
    if worlds:
        if len(worlds) != 1:
            raise RuntimeError("Ambiguous starting world in Colab profile")
        scenario["save_file"] = worlds[0].name
    else:
        args += ["--new-game", "--population", "1", "--seed", str(1 + secrets.randbelow(10**12))]
    path = template.with_name("colab_environment.json").resolve()
    path.write_text(json.dumps(manifest))
    if smoke:
        args += ["--smoke-seconds", "25"]
    return args + ["--manifest", str(path)]


def controls(game):
    d = display.Display()
    for line in sys.stdin:
        kind, *fields = line.split()
        if kind == "move":
            xtest.fake_input(d, X.MotionNotify, x=int(fields[0]), y=int(fields[1]))
        elif kind == "button":
            event = X.ButtonPress if fields[1] == "1" else X.ButtonRelease
            xtest.fake_input(d, event, int(fields[0]))
        elif kind == "key":
            symbol = fields[0]
            code = d.keysym_to_keycode(ord(symbol) if len(symbol) == 1 else XK.string_to_keysym(symbol))
            if code:
                xtest.fake_input(d, X.KeyPress if fields[1] == "1" else X.KeyRelease, code)
        elif kind == "quit":
            break
        d.flush()
    # Let Bevy process a real close request and finish writing saves.
    focus = d.get_input_focus().focus
    if hasattr(focus, "send_event"):
        focus.send_event(protocol.event.ClientMessage(
            window=focus, client_type=d.intern_atom("WM_PROTOCOLS"),
            data=(32, [d.intern_atom("WM_DELETE_WINDOW"), X.CurrentTime, 0, 0, 0])))
        d.flush()
    try:
        game.wait(timeout=25)
    except sp.TimeoutExpired:
        game.terminate()


def main(size, mode):
    info = sp.check_output(["vulkaninfo", "--summary"], text=True)
    print(info, file=sys.stderr, flush=True)
    if "NVIDIA" not in info:
        raise RuntimeError("No NVIDIA Vulkan device in this session")
    sp.Popen(["openbox", "--sm-disable"], stdout=sys.stderr)
    sp.run(["pulseaudio", "--start", "--exit-idle-time=-1"], check=True, stdout=sys.stderr)
    # A default null sink can hold more than a second of audio, stalling video.
    sp.run(["pactl", "load-module", "module-null-sink", "sink_name=game",
            "rate=48000", "norewinds=1"], check=True, stdout=sp.DEVNULL)
    sp.run(["pactl", "set-default-sink", "game"], check=True)
    game = sp.Popen(game_command(size, mode == "smoke"), stdin=sp.DEVNULL, stdout=sys.stderr)
    threading.Thread(target=controls, args=(game,), daemon=True).start()
    encoder = sp.Popen([
        "ffmpeg", "-nostdin", "-loglevel", "error",
        "-thread_queue_size", "4", "-probesize", "32", "-analyzeduration", "1",
        "-f", "x11grab", "-framerate", "30", "-video_size", size, "-draw_mouse", "0",
        "-i", os.environ["DISPLAY"], "-thread_queue_size", "256", "-f", "pulse",
        "-fragment_size", "4096", "-i", "game.monitor", "-c:v", "libx264",
        "-threads", "2", "-preset", "ultrafast",
        "-tune", "zerolatency", "-pix_fmt", "yuv420p", "-g", "30", "-crf", "20",
        "-maxrate", "7M", "-bufsize", "1M", "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
        "-ac", "2", "-muxdelay", "0", "-flush_packets", "1", "-f", "mpegts", "pipe:1",
    ], stdout=3)
    try:
        while game.poll() is None:
            if encoder.poll() is not None:
                game.terminate()
                raise RuntimeError("Video encoder stopped")
            time.sleep(0.2)
        return game.returncode
    finally:
        encoder.terminate()
        encoder.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
