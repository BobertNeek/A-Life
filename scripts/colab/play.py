# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["av==19.1.0", "pygame-ce==2.5.8"]
# ///
"""Build and play the production game in disposable Google Colab sessions."""

import argparse
import gzip
import hashlib
import os
import secrets
import shutil
import subprocess as sp
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from viewer import view

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "A-Life" / "Colab"
CACHE = ROOT / "target" / "colab"
SOURCES = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo", "crates", "assets"]


def git(*args):
    return sp.check_output(["git", *args], cwd=ROOT)


def build_key(revision):
    trees = git("ls-tree", revision, "--", *SOURCES)
    return hashlib.sha256(b"rust-release-O1-v2\n" + trees).hexdigest()[:20]


@contextmanager
def session(key, gpu=None):
    name = "alife-" + secrets.token_hex(5)
    args = ["--gpu", gpu] if gpu else ["--high-mem"]
    if gpu == "T4":
        # Leave enough host CPU for the simulation and low-latency video encoder.
        args.append("--high-mem")
    if sp.run(["colab", "new", "-s", name, *args], check=False).returncode:
        raise SystemExit("Colab couldn't allocate a fresh runtime. Existing sessions were left alone.")
    try:
        # This VM belongs exclusively to this launch. Colab can retain the
        # previous SSH lease briefly after its process exits (HTTP 429).
        yield ["colab", "ssh", "-s", name, "-i", str(key), "--force", "--"]
    finally:
        print(f"Releasing {name}…", flush=True)
        if sp.run(["colab", "stop", "-s", name], check=False).returncode:
            raise RuntimeError(f"Could not confirm shutdown. Run colab stop -s {name}")


def send(ssh, bundle, command):
    print(f"Sending {bundle.stat().st_size / 1e6:.1f} MB to Colab…", flush=True)
    with bundle.open("rb") as f:
        sp.run([*ssh, f"set -e; tar xf -; mkdir -p alife; tar xzf game.tar.gz -C alife; {command}"],
               stdin=f, check=True)


def receive(ssh, command, destination):
    # Only publish complete files. A failed transfer leaves old backups intact.
    partial = destination.with_suffix(".partial")
    for attempt in range(3):
        try:
            with partial.open("wb") as out:
                sp.run([*ssh, command], stdout=out, stdin=sp.DEVNULL, check=True)
            with gzip.open(partial) as f:
                if not f.read(1):
                    raise EOFError("Empty archive from Colab")
                while f.read(1024 * 1024):
                    pass
            partial.replace(destination)
            return
        except (sp.CalledProcessError, EOFError, gzip.BadGzipFile):
            if attempt == 2:
                raise
            # Colab sometimes takes a few seconds to release the previous SSH connection.
            time.sleep(5 * (attempt + 1))


def pack(work, binary=None, profile=None):
    with tarfile.open(work / "upload.tar", "w") as archive:
        archive.add(work / "game.tar.gz", "game.tar.gz")
        for name in ("runtime.sh", "stream.py"):
            path = work / name
            path.write_bytes((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
            archive.add(path, name)
        if binary:
            archive.add(binary, "game.gz")
        if profile:
            archive.add(profile, "profile.tar.gz")
    return work / "upload.tar"


def play(args, work):
    revision = git("rev-parse", "HEAD").decode().strip()
    binary = CACHE / f"{build_key(revision)}.gz"
    print(f"A-Life {revision[:8]} | {args.gpu} | {args.resolution}", flush=True)
    if args.build_only and binary.exists():
        print(f"Already built: {binary}")
        return
    key = work / "session"
    sp.run(["ssh-keygen", "-q", "-t", "ed25519", "-f", str(key), "-N", ""], check=True)
    # The production manifest checks the Hearthling .blend and references README.md.
    git("archive", "--format=tar.gz", "-1", "-o", str(work / "game.tar.gz"),
        revision, "--", *SOURCES, "README.md")
    if not binary.exists():
        print("Compiling on a separate high-memory CPU runtime…", flush=True)
        upload = pack(work)
        with session(key) as ssh:
            send(ssh, upload, "bash runtime.sh build; cd alife; "
                 "./target/release/alife_game_app validate-production-assets")
            receive(ssh, "gzip -1c alife/target/release/alife_game_app", binary)
    if args.build_only:
        return

    profile = None if args.smoke else max(DATA.glob("player-*.tar.gz"), default=None)
    if profile:
        print(f"Resuming {profile.name}")
    upload = pack(work, binary, profile)
    with session(key, args.gpu) as ssh:
        send(ssh, upload, "mkdir -p alife/target/release; "
             "gzip -dc game.gz > alife/target/release/alife_game_app; "
             "chmod +x alife/target/release/alife_game_app; "
             "if test -f profile.tar.gz; then tar xzf profile.tar.gz -C alife; fi; "
             "bash runtime.sh setup")
        mode = "smoke" if args.smoke else "play"
        command = f"bash runtime.sh play {args.resolution} {mode}"
        print("Starting A-Life. Keep this console open while playing.", flush=True)
        size = tuple(map(int, args.resolution.split("x")))
        with sp.Popen([*ssh, command], stdin=sp.PIPE, stdout=sp.PIPE, bufsize=0) as game:
            view(game, size, CACHE / "smoke.png" if args.smoke else None)
            if game.wait() != 0:
                raise RuntimeError(f"Game exited with status {game.returncode}")
        if not args.smoke:
            dest = DATA / f"player-{time.time_ns()}.tar.gz"
            receive(ssh, "cd alife && tar czf - player", dest)
            print(f"Cloud game saved to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=["T4", "L4", "G4"], default="T4")
    parser.add_argument("--resolution", choices=["1280x720", "1920x1080"], default="1280x720")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Use a disposable world and capture video silently")
    mode.add_argument("--build-only", action="store_true", help="Cache the Linux game without starting a GPU")
    args = parser.parse_args()
    for tool in ("colab", "git", "ssh", "ssh-keygen"):
        if not shutil.which(tool):
            parser.error(f"{tool} must be on PATH")
    DATA.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="alife-") as tmp:
            play(args, Path(tmp))
    except (sp.CalledProcessError, RuntimeError, OSError, EOFError) as exc:
        raise SystemExit(f"Colab game failed: {exc}") from exc
