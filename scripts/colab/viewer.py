"""Local SDL window for the game's private, bidirectional Colab SSH stream."""

import os
import threading
from collections import deque
from types import SimpleNamespace

import av

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame as pg


def keysym(key):
    names = {
        "left shift": "Shift_L", "right shift": "Shift_R", "left ctrl": "Control_L",
        "right ctrl": "Control_R", "left alt": "Alt_L", "right alt": "Alt_R",
        "page up": "Prior", "page down": "Next", "backspace": "BackSpace", "space": "space",
    }
    name = pg.key.name(key)
    if len(name) == 1:
        return name
    return names.get(name, name.capitalize())


def decode(pipe, frames, audio, errors):
    resampler = av.AudioResampler(format="s16", layout="stereo", rate=48000)
    try:
        # Windows pipes can report seekable even though FFmpeg cannot seek them.
        with av.open(SimpleNamespace(read=pipe.read), format="mpegts", mode="r", buffer_size=4096,
                     options={"probesize": "65536", "analyzeduration": "200000"}) as stream:
            for frame in stream.decode():
                if isinstance(frame, av.VideoFrame):
                    rgb = frame.to_rgb()
                    frames.append(pg.image.frombytes(bytes(rgb.planes[0]), (rgb.width, rgb.height), "RGB"))
                elif isinstance(frame, av.AudioFrame):
                    for sound in resampler.resample(frame):
                        audio.append(bytes(sound.planes[0])[:sound.samples * 4])
    except (av.error.FFmpegError, OSError, ValueError, pg.error, EOFError) as exc:
        errors.append(exc)


def view(process, size, screenshot=None):
    """Only the newest decoded frame is displayed, even after a network stall."""
    frames, audio, errors = deque(maxlen=1), deque(maxlen=8), []
    decoder = threading.Thread(target=decode, args=(process.stdout, frames, audio, errors), daemon=True)
    decoder.start()
    clock = pg.time.Clock()
    channel = None
    if not screenshot:
        pg.display.init()
        pg.display.set_caption("A-Life  |  Google Colab")
        window = pg.display.set_mode(size, pg.SCALED | pg.RESIZABLE)
        try:
            pg.mixer.init(48000, -16, 2, 1024, allowedchanges=0)
            channel = pg.mixer.Channel(0)
        except pg.error as exc:
            print(f"Local audio unavailable: {exc}")

    def send(line):
        if process.poll() is None:
            process.stdin.write((line + "\n").encode("ascii"))
            process.stdin.flush()

    held = set()
    shown = 0
    capture = None
    try:
        while decoder.is_alive() or frames:
            clock.tick(120)
            if frames:
                frame = frames.pop()
                shown += 1
                if screenshot:
                    # Xvfb can send blank frames before startup and after window close.
                    if shown % 10 == 0 and max(pg.transform.average_color(frame)[:3]) > 5:
                        capture = frame
                else:
                    window.blit(frame, (0, 0))
                    pg.display.flip()
            if screenshot:
                continue
            if channel and audio and channel.get_queue() is None:
                channel.queue(pg.mixer.Sound(buffer=audio.popleft()))
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    send("quit")
                    pg.display.set_caption("A-Life  |  Closing Colab game…")
                elif event.type == pg.MOUSEMOTION:
                    send(f"move {event.pos[0]} {event.pos[1]}")
                elif event.type == pg.MOUSEWHEEL:
                    button = 4 if event.y > 0 else 5
                    for _ in range(abs(event.y)):
                        send(f"button {button} 1\nbutton {button} 0")
                elif event.type in (pg.KEYDOWN, pg.KEYUP, pg.MOUSEBUTTONDOWN, pg.MOUSEBUTTONUP):
                    if hasattr(event, "key"):
                        symbol = keysym(event.key)
                        if not symbol or " " in symbol or not symbol.isascii():
                            continue
                        command = f"key {symbol}"
                    else:
                        send(f"move {event.pos[0]} {event.pos[1]}")
                        command = f"button {event.button}"
                    down = event.type in (pg.KEYDOWN, pg.MOUSEBUTTONDOWN)
                    (held.add if down else held.discard)(command)
                    send(f"{command} {int(down)}")
                elif event.type == pg.WINDOWFOCUSLOST:
                    for command in held:
                        send(f"{command} 0")
                    held.clear()
        if errors:
            raise errors[0]
        if not shown:
            raise RuntimeError("Received no game video")
        if screenshot:
            if capture is None:
                raise RuntimeError("No visible game frames in the Colab video")
            pg.image.save(capture, str(screenshot))
            print(f"Received {shown} frames. Capture: {screenshot}")
    finally:
        pg.quit()
