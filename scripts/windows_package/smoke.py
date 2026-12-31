"""Launch a verified local Windows ZIP in a fresh, isolated directory with no visible windows."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from verify import ART, EXE, FIXTURE, FOUNDER, RUNNER, digest, read, require, verify


def isolated_environment(profile: Path) -> dict[str, str]:
    system = Path(os.environ["SystemRoot"]) / "System32"
    local = profile / "AppData/Local"
    roaming = profile / "AppData/Roaming"
    local.mkdir(parents=True)
    roaming.mkdir()
    # No developer PATH, inherited skin library, credentials or player profile.
    keys = ("SystemRoot", "SystemDrive", "windir", "ComSpec", "TEMP", "TMP", "ProgramFiles", "ProgramFiles(x86)",
            "ProgramW6432", "ProgramData", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PATHEXT")
    env = {key: os.environ[key] for key in keys if key in os.environ}
    env.update(
        PATH=os.pathsep.join(map(str, (system, system.parent, system / "WindowsPowerShell/v1.0"))),
        LOCALAPPDATA=str(local), APPDATA=str(roaming), USERPROFILE=str(profile), HOME=str(profile),
        HOMEDRIVE=profile.drive, HOMEPATH=str(profile)[len(profile.drive):],
        ALIFE_GPU_BACKEND="vulkan", WGPU_BACKEND="vulkan", ALIFE_SLM_PRIOR="off",
        ALIFE_SLM_PRIOR_BACKEND="off", ALIFE_NO_AUDIO="1", ALIFE_CAPTURE_AUDIO="0", ALIFE_BACKGROUND_RENDER="1",
    )
    return env


def checkpoint(path: Path) -> dict:
    raw = path.read_bytes()
    save = json.loads(raw)
    headless = json.loads(path.with_suffix(".headless.json").read_bytes())
    require(headless["checkpoint_verified"] and Path(headless["checkpoint"]) == path, "Wrong checkpoint")
    require(headless["initial_tick"] < headless["final_tick"] == save["world"]["tick"], "No saved tick progress")
    require(save["config"]["brain_class"] == "Standard2048", "Expected the R86 class")
    foundation = read(f"{FOUNDER}/compiler-inputs.json")["n2048_candidate_asset"]["weights"]
    require(len(foundation) == 32768, "Unexpected R86 foundation shape")
    records = save["world"]["organism_records"]
    require(len(records) == len(save["creatures"]) == 4, "Expected two founding pairs")
    by_id = {creature["organism_id"]: creature["gpu_brain"] for creature in save["creatures"]}
    founders = []
    for record in records:
        genome = record["genome"]
        require(genome["n2048_foundation_candidate"]["weights"] == foundation, "R86 weights changed")
        scent = tuple(round(value, 3) for value in record["phenotype"]["kin_scent"])
        clan = {(0.88, 0.84, 0.16, 0.18): "Hearthkin", (0.16, 0.18, 0.88, 0.84): "Bramblekin"}[scent]
        brain = by_id[record["organism_id"]]
        require(brain and brain["exact_cognitive_state"], "Missing exact resident brain")
        founders.append({
            "organism": record["organism_id"], "genome": genome["id"], "lineage": genome["lineage_id"],
            "clan": clan, "sex": record["birth_appearance"]["birth_sex"],
        })
    for clan in ("Hearthkin", "Bramblekin"):
        members = [f for f in founders if f["clan"] == clan]
        require({f["sex"] for f in members} == {"male", "female"}, f"Unpaired {clan}")
        require(len({f["lineage"] for f in members}) == 1, f"Mixed lineage in {clan}")
    require(len({f["lineage"] for f in founders}) == 2, "Expected distinct lineages")
    return {
        "sha256": digest(raw), "id": save["save_id"], "founders": sorted(founders, key=lambda f: f["organism"]),
        "exact_state": {key: brain["exact_cognitive_state"]["digest"] for key, brain in by_id.items()},
        "initial_tick": headless["initial_tick"], "final_tick": headless["final_tick"],
    }


def smoke(archive: Path, dest: Path, render: bool) -> dict:
    require(os.name == "nt", "Requires Windows and a hardware Vulkan GPU")
    receipt = verify(archive)
    dest.mkdir(parents=True, exist_ok=False)
    package = dest / "Qualia Private"
    with zipfile.ZipFile(archive) as z:
        z.extractall(package)
    env = isolated_environment(dest / "Disposable Profile")
    launcher = Path(env["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    common = [str(launcher), "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-ExecutionPolicy",
              "Bypass", "-File", str(package / RUNNER), "-GraphicsBackend", "vulkan", "-RequireGpu"]
    data = package / "target/artifacts/fvr05"
    world = data / "phase3-new-game-240824.json"

    def run(label: str, command: list[str], *, reject: str = "") -> str:
        print(f"Running {label}", flush=True)
        result = subprocess.run(command, cwd=dest, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW, check=False)
        log = dest / f"{label}.log"
        log.write_bytes(result.stdout)
        output = result.stdout.decode(errors="replace")
        if reject:
            require(result.returncode != 0 and reject in output, f"Expected rejection. See {log}")
        else:
            require(result.returncode == 0, f"Exit code {result.returncode}. See {log}")
            if command[0] != str(package / EXE):
                require("gpu_prereq_ready=true" in output and "api=vulkan" in output.lower(),
                        f"Vulkan GPU admission missing. See {log}")
        return output

    validated = run("assets", [str(package / EXE), "validate-production-assets"])
    require(str(package) in validated, "Assets were validated outside the extracted tree")
    shader_count = receipt["wesl"] + receipt["wgsl"]
    require(f"Packaged runtime shaders={shader_count} editable_skin=Nova" in validated, "Bundle or skin check missing")
    new = ["-NewGame", "-Seed", "240824"]
    timing = ["-RunMode", "headless-max", "-SmokeSeconds", "3"]
    run("preflight", common + new + ["-Preflight"])
    require(not world.exists() and not (package / FIXTURE / "gpu-brain").exists(), "Preview published a save")
    shader = package / ART / "shaders/living_clay.wesl"
    missing = shader.with_suffix(".held")
    shader.rename(missing)
    try:
        run("missing-shader", common + new + ["-Preflight"], reject="Incomplete package")
        shader.write_bytes(b"// test damaged shader\n")
        run("damaged-shader", common + new + ["-Preflight"], reject="Package checksum mismatch")
    finally:
        missing.replace(shader)
    started = run("new-game", common + new + timing)
    require("population=4 " in started, "Launcher did not select the founding pairs")
    shutil.copyfile(world.with_suffix(".headless.json"), dest / "new-game.headless.json")
    first = checkpoint(world)
    require(first["initial_tick"] == 0, "New game did not start at tick zero")
    # Exercise the actual double-click entry point, including its quoting and
    # choice of save when the directory also contains a .headless.json receipt.
    settings = package / "config/player_settings.json"
    previous = settings.read_bytes() if settings.exists() else None
    preferences = json.loads(previous) if previous else {"schema": "alife.player_settings.v1", "schema_version": 1}
    preferences.setdefault("graphics", {})["world_scale_profile"] = "Balanced1080p"
    settings.parent.mkdir(exist_ok=True)
    settings.write_text(json.dumps(preferences), encoding="utf-8")
    try:
        resumed = run("resume", [env["ComSpec"], "/d", "/c", str(package / "Play Qualia.cmd"),
                                 "-GraphicsBackend", "vulkan", "-RequireGpu", *timing])
        require("profile=Balanced1080p population=4 " in resumed, "Launcher ignored the saved graphics profile")
        explicit = run("profile-override", common + ["-ResumeSeed", "240824", "-Profile", "MinSpecComfort1080p",
                                                     "-Preflight"])
        require("profile=MinSpecComfort1080p population=4 " in explicit, "Explicit profile did not take precedence")
    finally:
        if previous is None:
            settings.unlink(missing_ok=True)
        else:
            settings.write_bytes(previous)
    shutil.copyfile(world.with_suffix(".headless.json"), dest / "resume.headless.json")
    second = checkpoint(world)
    require(second["initial_tick"] == first["final_tick"], "Relaunch did not resume the saved tick")
    require((first["id"], first["founders"]) == (second["id"], second["founders"]), "Relaunch changed residents")
    require(first["exact_state"] != second["exact_state"], "Cognitive state did not advance")
    run("missing-world", common + ["-ResumeSeed", "240825", *timing], reject="No Island with seed")
    other = data / "phase3-new-game-240825.json"
    shutil.copyfile(world, other)
    try:
        run("wrong-seed", common + ["-ResumeSeed", "240825", *timing], reject="matching exact GPU checkpoint")
        require(digest(other.read_bytes()) == second["sha256"], "Refused restore rewrote the mismatched save")
    finally:
        other.unlink()
    require(digest(world.read_bytes()) == second["sha256"], "Failed restore changed the Island")
    run("demo-preflight", common + ["-Preflight"])
    receipt.update(new_game=first, resume=second, package=str(package))
    receipt["validated_card"] = "Nova"
    receipt["profiles"] = {"saved": "Balanced1080p", "override": "MinSpecComfort1080p"}
    receipt["rejected"] = ["missing shader", "corrupt shader", "missing save", "wrong seed"]
    if render:
        # Timed + measured + background selects the engine's invisible review
        # window and disables AudioPlugin. Keep normal player audio untouched.
        metrics = dest / "vulkan-render.json"
        env.update(ALIFE_RENDER_BENCHMARK_PATH=str(metrics), ALIFE_RENDER_BENCHMARK_PACED="1",
                   ALIFE_GRAPHICS_CAPTURE_DIR=str(dest / "frames"), ALIFE_GRAPHICS_CAPTURE_START_SECONDS="10",
                   ALIFE_GRAPHICS_CAPTURE_INTERVAL_SECONDS="20", ALIFE_GRAPHICS_CAPTURE_MAX_FRAMES="5")
        run("render", common + ["-ResumeSeed", "240824", "-RunMode", "1x", "-SmokeSeconds", "110"])
        report = json.loads(metrics.read_bytes())
        require(report["graphics_backend"] == "Vulkan" and not report["authority_error"], "Vulkan render failed")
        require(report["frame_count"] > 0 and report["committed_world_ticks"] > 0, "No live frames or ticks")
        require(report["authoritative_residents_at_startup"] == 4, "Renderer did not restore all four residents")
        receipt["render"] = {k: report[k] for k in ("adapter", "graphics_backend", "render_extent", "frame_count",
                                                   "committed_world_ticks", "authority_error")}
    require(not (dest / "target").exists(), "Launch wrote to the caller's working directory")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path, help="New directory for the disposable profile, game and evidence")
    parser.add_argument("--render", action="store_true", help="Also run a timed hidden Vulkan renderer check")
    args = parser.parse_args()
    result = smoke(args.archive.resolve(), args.destination.resolve(), args.render)
    evidence = args.destination / "verification.json"
    evidence.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(evidence)
