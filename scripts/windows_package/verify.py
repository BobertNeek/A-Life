"""Check a private Windows ZIP against the checkout that built it. Uses the standard library."""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import struct
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
APP = "crates/alife_game_app"
ART = f"{APP}/assets"
FIXTURE = "crates/alife_world/tests/fixtures/production_voxel"
FOUNDER = "assets/founders/standard-n2048-r86"
FONTS = "crates/bevy_ferracotta/src/editor/fonts"
RUNNER = "run_windows_production_voxel_package.ps1"
EXE = "alife_game_app.exe"
META = "package_metadata.json"
DEPENDENCIES = "WINDOWS_DEPENDENCIES.txt"
LAUNCH = {
    RUNNER: f"scripts/{RUNNER}",
    "Play Qualia.cmd": "scripts/windows_package/Play Qualia.cmd",
    "README_PACKAGE.md": "scripts/windows_package/README_PACKAGE.md",
}
SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{50,}"
    rb"|gh[pousr]_[A-Za-z0-9]{36,}|sk-(?:proj-)?[A-Za-z0-9_-]{40,}|AKIA[A-Z0-9]{16}"
)


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(path: str) -> dict:
    return json.loads((ROOT / path).read_bytes())


def shaper_portraits() -> set[str]:
    """Check the actual tray catalog independently of the packager and the asset manifest."""
    village = (ROOT / "crates/alife_world/src/headless/island_dressing/village.rs").read_text(encoding="utf-8")
    paths = set()
    for group in ("STRUCTURES", "FLORA"):
        decl = re.search(rf"pub const {group}:[^=;]+=\s*&\[(.*?)\];", village, re.S)
        require(decl, f"Missing Shaper catalog {group}")
        kinds = re.findall(r'"([a-z0-9_]+)"', decl[1])
        require(kinds and len(kinds) == decl[1].count('"') // 2, f"Invalid Shaper entries in {group}")
        paths.update(f"{ART}/care/shaper/{kind}.png" for kind in kinds)
    return paths


def expected_files() -> tuple[set[str], set[str], set[str]]:
    """Reconstruct the allowlist independently of the ZIP's own inventory."""
    art_path = f"{ART}/production_voxel_v1/production_asset_manifest.json"
    bundle_path = f"{APP}/app_bundle_manifest.json"
    notices = {
        f"{ART}/production_voxel_v1/models/ATTRIBUTION.md",
        f"{ART}/production_voxel_v1/models/GENEFORGE_LICENSE_RECEIPT.md",
        f"{FONTS}/FiraSans-License.txt",
        DEPENDENCIES,
        art_path,
    }
    notices.update(f"crates/{crate}/LICENSE-{kind}" for crate in ("ferracotta", "ferracotta_core", "bevy_ferracotta")
                   for kind in ("MIT", "APACHE"))
    files = {
        *LAUNCH, *shaper_portraits(), META, EXE, bundle_path, f"{APP}/environment_manifest.json",
        f"{ART}/landscape/island-v2/first-light.png", "crates/ferracotta/assets/creatures/Nova.png",
    }
    for item in read(art_path)["entries"]:
        files.add(item["local_path"])
        notices.add(item["license_ref"])
    for stem in ("studio", "egg_incubator_cradle"):
        require(f"{ART}/landscape/island-v2/props/{stem}.glb" in files, f"Unregistered building {stem}")
    for row in read(f"{ART}/landscape/island-v2/props-v2.json"):
        require(f"{ART}/{row['asset']}" in files, f"Unregistered Island model {row['asset']}")
    bundle = read(bundle_path)
    for entry in bundle["entries"]:
        if not entry["required"]:
            continue
        path = entry["relative_path"]
        require(path.startswith(f"{FIXTURE}/"), f"Unexpected scenario input {path}")
        files.add(path)
        if entry["kind"] == "asset-manifest":
            for asset in read(path)["entries"]:
                if asset["presence"] == "Required":
                    files.add(f"{FIXTURE}/{asset['relative_path']}")
    shaders = {entry["relative_path"] for entry in bundle["shader_assets"] if entry["required"]}
    on_disk = {
        src.relative_to(ROOT).as_posix()
        for pattern in ("crates/alife_gpu_backend/shaders/*.wgsl", f"{ART}/shaders/*.wesl")
        for src in ROOT.glob(pattern) if src.name != "training_rollout.wgsl"
    }
    require(shaders == on_disk, f"Gameplay shader inventory differs by {shaders ^ on_disk}")
    require(f"{ART}/shaders/living_clay.wesl" in shaders, "Missing clay shader")
    return files | notices | shaders, notices, shaders


def glb_dependencies(path: str, data: bytes) -> list[str]:
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", data)
    require((magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON"), f"Invalid GLB {path}")
    doc = json.loads(data[20:20 + length])
    result = []
    for group in ("images", "buffers"):
        for item in doc.get(group, ()):
            uri = item.get("uri")
            if uri and not uri.startswith("data:"):
                result.append(posixpath.normpath(posixpath.join(posixpath.dirname(path), unquote(uri))))
    return result


def check_embedded(meta: dict, exe: bytes) -> dict:
    founder = read(f"{FOUNDER}/manifest.json")
    require(meta["default_founder"] == founder["candidate_id"] == "standard-n2048-r86", "Unexpected founder")
    require(meta["founder_checkpoint_sha256"] == founder["source_checkpoint_sha256"], "Wrong R86 provenance")
    pins = {f"{FOUNDER}/{name}": pin for name, pin in founder["files"].items()}
    inputs = {*pins, f"{ART}/creatures/kilnkin.json", f"{FONTS}/FiraSans-Regular.ttf", f"{FONTS}/FiraSans-Bold.ttf"}
    recorded = {entry["path"]: entry for entry in meta["embedded_assets"]}
    require(set(recorded) == inputs, "Incomplete embedded asset inventory")
    result = {}
    for path in sorted(inputs):
        data = (ROOT / path).read_bytes()
        offset = exe.find(data)
        require(offset >= 0, f"Binary does not embed exact checkout bytes for {path}")
        entry = recorded[path]
        require((entry["bytes"], entry["sha256"]) == (len(data), digest(data)), f"Embedded digest mismatch {path}")
        if path in pins:
            require(b"\r" not in data, f"Expected LF for {path}")
            require(all(entry[key] == value for key, value in pins[path].items()), f"Incorrect R86 pin {path}")
            require(entry["blake3"].encode() in exe, f"Missing BLAKE3 pin in executable for {path}")
        result[path] = {"offset": offset, "sha256": entry["sha256"], "bytes": len(data)}
    return result


def check_gpu_shaders(exe: bytes, sources: dict[str, bytes]) -> dict[str, str]:
    # The closed-loop pipeline compiles these include_str! sources into the
    # binary. A previous executable can have the right founder but stale WGSL.
    missing = sorted(path for path, src in sources.items() if not src or src not in exe)
    require(not missing, f"Rebuild the executable. Embedded GPU shaders differ from the ZIP: {missing}")
    return {path: digest(src) for path, src in sorted(sources.items())}


def verify(archive: Path) -> dict:
    files, notices, shaders = expected_files()
    refs = []
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(p.casefold() for p in names)), "Duplicate Windows ZIP paths")
        for name in names:
            path = PurePosixPath(name)
            require(not path.is_absolute() and "\\" not in name and ":" not in name and ".." not in path.parts,
                    f"Unsafe ZIP path {name}")
        require(set(names) == files, f"Unexpected or omitted ZIP entries {set(names) ^ files}")
        meta = json.loads(z.read(META))
        require(set(meta["packaged_paths"]) == files, "Metadata does not cover the ZIP")
        require(set(meta["sha256"]) == files - {META}, "Missing or extraneous checksums")
        require(set(meta["license_bundle"]) == notices, "Incomplete notice list")
        require(meta["default_brain_policy"] == "gpu-required", "Unexpected brain policy")
        require(meta["features"] == "production-voxel-frontend", "Unexpected Cargo features")
        for path in names:
            data = z.read(path)
            require(not SECRET.search(data), f"Possible credential in {path}")
            if path != META:
                require(digest(data) == meta["sha256"][path], f"ZIP checksum mismatch {path}")
            if path == EXE:
                embedded = check_embedded(meta, data)
                compute = check_gpu_shaders(data, {p: z.read(p) for p in shaders if p.endswith(".wgsl")})
            elif path in {META, DEPENDENCIES}:
                require(not re.search(rb"[A-Za-z]:[\\/]", data), f"Local path in {path}")
            else:
                require(data == (ROOT / LAUNCH.get(path, path)).read_bytes(), f"Checkout mismatch {path}")
            if path.endswith(".glb"):
                refs.extend(glb_dependencies(path, data))
        require(set(refs) <= files, f"Unresolved external model assets {set(refs) - files}")
        deps = z.read(DEPENDENCIES).decode("utf-8-sig").splitlines()[3:]
        require(any(dep.startswith("bevy_ferracotta ") for dep in deps), "Studio dependency missing")
        require(not any(dep.startswith("alife_training ") for dep in deps), "Offline training dependency")
    with archive.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "archive": str(archive), "sha256": sha256, "bytes": archive.stat().st_size, "files": len(names),
        "commit": meta["commit"], "working_tree_dirty": meta["working_tree_dirty"],
        "build_skipped": meta["build_skipped"], "exe_sha256": meta["sha256"][EXE], "embedded": embedded,
        "embedded_compute_shaders": compute,
        "shaper_portraits": sum(path.startswith(f"{ART}/care/shaper/") for path in names),
        "glb_models": sum(path.endswith(".glb") for path in names), "model_references": len(refs),
        "distinct_external_assets": len(set(refs)), "missing_assets": [], "credential_pattern_matches": [],
        "wesl": sum(path.endswith(".wesl") for path in shaders), "wgsl": sum(path.endswith(".wgsl") for path in shaders),
        "notices": sorted(notices), "dependency_declarations": len(deps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(verify(parser.parse_args().archive.resolve()), indent=2))
