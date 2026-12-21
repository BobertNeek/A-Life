# ferracotta_core

Pure-Rust, engine-agnostic core for Spore-style 3D creature creation: smooth-min SDF spines, Surface Nets surface extraction, modular procedural parts, 5 linked life-stage forms, genetic breeding, procedural inverse kinematics (IK), and rigged glTF/GLB export. Use this crate when you want to generate, mutate, validate, or export creatures headless with no window or GPU. For live Bevy rendering and the interactive editor, use [`bevy_ferracotta`](https://github.com/BobertNeek/Ferracotta/tree/main/crates/bevy_ferracotta).

If you construct parts with Rust struct literals, see the
[0.2 migration notes](https://github.com/BobertNeek/Ferracotta/blob/main/docs/migrating-to-0.2.md).
Add the core library with `cargo add ferracotta_core@0.2.0`.

```rust
use ferracotta_core::{bake_body_mesh, export_glb, CreatureBlueprint, MeshConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut family = CreatureBlueprint::preset_biped();
    family.coat.primary_rgb = [126, 76, 54];
    family.auto_generate_variants();
    family.validate()?;
    let text = family.to_json_pretty()?;
    let loaded = CreatureBlueprint::from_json(&text)?;

    let body = bake_body_mesh(&loaded, MeshConfig::HIGH_QUALITY);
    assert!(!body.indices.is_empty());
    let glb = export_glb(&loaded).map_err(std::io::Error::other)?;
    assert_eq!(&glb[..4], b"glTF");
    Ok(())
}
```

### Authoring conventions

- Coordinates are right handed with Y up. A creature faces −Z, bilateral reflection negates X and an accessory points away from its socket along local +Z. Distances are in local model units and angles use radians.
- Schema version 1 uses a base form and optional baby, male, pregnant and elder overrides. A variant cannot contain another family. Use `generate_form` for a fresh procedural variation. Read `variants` for an authored override.
- Keep stable attachment IDs when changing order. The validator bounds the editable spine to 2–12 nodes, each chain to 1–4 segments and each form to 32 authored attachments. A mirrored pair occupies one slot. The bounds for imported geometry and paint are `MAX_SOURCE_VERTICES` and `MAX_STAMPS`.
- `SourceMesh` stores evaluated triangles, optional colors and a body rest spine. Call `fit_contacts` after replacing vertices. A changed spine deforms the rest mesh. Imported accessories use local coordinates. Converted files carry their own geometry.
- `bake_body_mesh` returns only the torso. It has a position, normal, sRGB color, UV, up to four joint indices and weights per vertex. Use `solve_creature_pose` with the same blueprint to resolve limbs and `resolve_limb_joint_points` for mounted accessories. Use `export_glb` to assemble an entire skinned model.
- `digest` identifies a document. `visual_digest` omits the name and inactive variants. The Bevy renderer has narrower shape and pigment caches. Digests are cache keys, not signatures.
- `crossover_and_mutate` uses a seed, resamples different spine lengths and remaps attachments. These operations generate visual variation. Optional heuristic measurements do not drive the editor or any simulation.

### Parts and scripted edits

`CreatureBlueprint::default()` builds Kilnivore. Use `STARTERS` and `CreatureBlueprint::starter` to discover the other body plans. `PartBlueprint` describes a reusable component that can contain a procedural chain or an embedded mesh. Capture the selected geometry with `PartBlueprint::selected`. A part's library key ignores its classification and placement.

`ImportPlan` carries a mesh digest, an import mode, labeled groups and one group index per triangle. Validate an edited plan against the original before converting it. `PartTag` stores a display label, anatomical category, type and mirror preference. A region on a connected body shares its boundary with the torso. Extracting a region into a reusable part makes an independent copy.

`edit::guide()` returns the versioned operation vocabulary and an executable example. `edit::apply` validates the input and applies an entire program to a copy. Supply a read-only resolver for custom keys. A success returns the edited family, selected form, aliases and parts to archive. A failed operation leaves the input untouched.

Run `cargo test -p ferracotta_core` from the workspace. `cargo run -p ferracotta_core --example export -- sample.glb` creates a new model. Add a JSON input filename after the output filename to export an existing blueprint.

Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
