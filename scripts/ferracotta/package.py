"""Extract a standalone Ferracotta workspace. Requires Python 3.11+ and Cargo."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CRATES = ("ferracotta_core", "bevy_ferracotta", "ferracotta")
LICENSES = ("LICENSE-MIT", "LICENSE-APACHE")


def toml(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def copy(src, dst):
    if not src.is_file() or src.is_symlink() or not src.resolve().is_relative_to(ROOT):
        raise ValueError(f"Expected regular source file inside checkout: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def standalone(dst, offline):
    copy(HERE / "Cargo.toml.in", dst / "Cargo.toml")
    version = toml(dst / "Cargo.toml")["workspace"]["package"]["version"]
    for name in ("README.md", "CLI.md", "studio.png", "import.png", "kilnivore.png", "cinders.fedit"):
        copy(HERE / name, dst / name)
    # Studio docs move from scripts/ferracotta to the root of the export.
    for name in ("README.md", "CLI.md"):
        doc = dst / name
        doc.write_text(doc.read_text(encoding="utf-8").replace("](../../crates/", "](crates/"),
                       encoding="utf-8", newline="\n")
    copy(HERE / "gitignore.in", dst / ".gitignore")
    for name in ("rustfmt.toml", "rust-toolchain.toml"):
        copy(ROOT / name, dst / name)
    for name in CRATES:
        folder = Path("crates") / name
        crate = ROOT / folder
        package = toml(crate / "Cargo.toml")["package"]
        if (package["name"] != name or package["license"] != "MIT OR Apache-2.0"
                or package["version"] != version):
            raise ValueError(f"Check package metadata on {name}")
        for f in ("Cargo.toml", "README.md", *LICENSES):
            copy(crate / f, dst / folder / f)
        for f in LICENSES:
            if (dst / f).exists() and (dst / f).read_bytes() != (crate / f).read_bytes():
                raise ValueError(f"Different {f} texts")
            copy(crate / f, dst / f)
        if name == "bevy_ferracotta":
            for f in ("FiraSans-Bold.ttf", "FiraSans-Regular.ttf", "FiraSans-License.txt"):
                fonts = Path("src/editor/fonts")
                copy(crate / fonts / f, dst / folder / fonts / f)
        if name == "ferracotta":
            for f in ("build.rs", "icons/studio.ico", "icons/terminal.ico", "assets/parts.json"):
                copy(crate / f, dst / folder / f)
            for sample in ("Bramble", "Caldera", "Forest", "Nova", "Ochre", "Pip", "Riptide"):
                card = Path("assets/creatures") / f"{sample}.png"
                copy(crate / card, dst / folder / card)
        for location, extensions in (("src", {".rs", ".wesl", ".py"}), ("examples", {".rs"}), ("tests", {".rs"})):
            for src in sorted((crate / location).rglob("*")):
                if src.suffix in extensions and not any(p.startswith(".") for p in src.relative_to(crate).parts):
                    copy(src, dst / src.relative_to(ROOT))

    # The exported workspace has a separate lock. Check it strictly to
    # prevent a packaging run from silently changing release dependencies.
    copy(HERE / "Cargo.lock", dst / "Cargo.lock")
    cargo = ["cargo"] + (["--offline"] if offline else [])
    subprocess.run([*cargo, "tree", "--locked", "--workspace", "--depth", "0"], cwd=dst, check=True)
    metadata = json.loads(subprocess.check_output(
        [*cargo, "metadata", "--format-version", "1", "--locked", "--no-deps"], cwd=dst
    ))
    if sorted(p["name"] for p in metadata["packages"]) != sorted(CRATES):
        raise ValueError("Unexpected workspace members")
    for package in metadata["packages"]:
        if package.get("publish") != []:
            raise ValueError(f"Source export must disable registry publication for {package['name']}")
        for dep in package["dependencies"]:
            if dep.get("path") and not Path(dep["path"]).resolve().is_relative_to(dst.resolve()):
                raise ValueError(f"Dependency outside workspace: {dep['name']}")
    local = {p["name"] for p in toml(dst / "Cargo.lock")["package"] if "source" not in p}
    if local != set(CRATES):
        raise ValueError(f"Unexpected local dependencies: {local}")
    if (dst / "target").exists():
        raise ValueError("Unexpected Cargo build directory in source export")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use the local Cargo cache only")
    parser.add_argument("--output", type=Path, default=ROOT / "dist", help="Parent for the workspace and ZIP")
    args = parser.parse_args()
    version = toml(ROOT / "crates" / CRATES[1] / "Cargo.toml")["package"]["version"]
    tag = f"ferracotta-{version}"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dst, archive = out / tag, out / (tag + ".zip")
    if dst.exists() or archive.exists():
        parser.error(f"Choose a new --output folder. Refusing to overwrite {tag}")
    with tempfile.TemporaryDirectory(dir=out, prefix=".ferracotta-source-") as temp:
        base = Path(temp) / tag
        standalone(base, args.offline)
        files = [f for f in sorted(base.rglob("*")) if f.is_file()]
        zipped = Path(temp) / archive.name
        with zipfile.ZipFile(zipped, "x", zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
            for path in files:
                # Stable paths, permissions and times prevent local metadata leaks.
                info = zipfile.ZipInfo((Path(tag) / path.relative_to(base)).as_posix())
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                bundle.writestr(info, path.read_bytes())
        with zipfile.ZipFile(zipped) as bundle:
            if bundle.testzip() or len(bundle.namelist()) != len(files):
                raise RuntimeError("Archive integrity check failed")
        base.rename(dst)
        zipped.rename(archive)
    print(f"Workspace: {dst}\nArchive: {archive}\nFiles: {len(files)}")
    print("SHA256:", hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
