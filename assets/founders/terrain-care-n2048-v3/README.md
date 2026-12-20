# Terrain care N2048 founder v3

This experimental founder binds the [v2 weights](../terrain-care-n2048-v2/) to
the current inherited action decoder. All 32,768 weights retain their exact
bits and synapse addresses. The 2,048 neurons, routing and plasticity layout
stay the same. The refresh rebuilt metadata only. No training or promotion
took place. New Game still defaults to Nano512.

Start a new game from the repository root with this explicit founder.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_production_voxel_frontend.ps1 -NewGame -Population 1 -Founder 'n2048:assets/founders/terrain-care-n2048-v3/trained.alife-foundation'
```

[The refresh receipt](founder-refresh.json) records the source and target
digests and the change from policy revision 530 to 531. The source contains
weights only. The optimizer reset in [the adaptation record](adaptation.json)
describes the source history. This package has no optimizer or value state to
resume. Keep full checkpoints for continuing training.

Reproduce the files in a new output directory with the existing refresh tool.

```powershell
cargo run --locked -p alife_game_app --features foundation-training --bin train_n2048_care -- --refresh-terrain-founder assets/founders/terrain-care-n2048-v2 target/terrain-care-n2048-v3
```
