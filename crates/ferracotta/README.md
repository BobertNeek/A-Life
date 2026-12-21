# Ferracotta Studio

A free, open-source Spore-style 3D creature creator and CLI built with Rust and Bevy. Sculpt a smooth-min SDF spine, snap on limbs and parts, paint coats with volumetric shell fur, and let procedural IK walk your creation around. Save the whole five-stage family inside an editable PNG creature card or export a rigged glTF/GLB with Walk and Greet animations.

Install [Ferracotta 0.2.0](https://crates.io/crates/ferracotta/0.2.0) with Rust 1.100.1 and [Bevy's system dependencies](https://github.com/bevyengine/bevy/blob/v0.20.1/docs/linux_dependencies.md). This installs Studio and the CLI.

```sh
cargo install --locked --version '=0.2.0' ferracotta
ferracotta-studio
```

To remove both launchers, run `cargo uninstall ferracotta`. Keep your creature library.

[Desktop downloads](https://github.com/BobertNeek/Ferracotta/releases/latest) have their own release schedule. Check the version on the download page. See [installation and removal](https://github.com/BobertNeek/Ferracotta/blob/main/docs/studio.md#install-studio) and the [Code signing policy](https://github.com/BobertNeek/Ferracotta/blob/main/docs/code-signing.md).

The same install ships the `ferracotta` command-line tool for scripting edits, inspecting blueprints, and batch exports:

```sh
ferracotta --starter glider --export glider.png
ferracotta glider.png --inspect
ferracotta glider.png --export glider.glb
```

Everything runs locally. Sculpting, painting, procedural animation, and rigged GLB export work out of the box with no Blender installed. Install Blender only if you want to import 3D models (`.blend`, `.glb`, `.gltf`, `.obj`, `.fbx`) or export native `.blend` files.

[Controls & Blender](https://github.com/BobertNeek/Ferracotta/blob/main/docs/studio.md) · [CLI reference](https://github.com/BobertNeek/Ferracotta/blob/main/CLI.md) · [Embed in a Bevy game](https://github.com/BobertNeek/Ferracotta/blob/main/docs/embedding.md) · [Bevy plugin](https://github.com/BobertNeek/Ferracotta/tree/main/crates/bevy_ferracotta)
