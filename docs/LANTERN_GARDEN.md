# Qualia: the Lantern Garden

Wordless player UX and nursery presentation direction for the ordinary game: the Hand intimacy of *Black & White* meets the tactile nursery of *Creatures 3 / Docking Station* in a cozy soft-sci-fi world.

## Hard rules

- **Visual-only teaching:** Communicate with silhouettes, motion, light, and pictograms. Visible text belongs only to actual creature speech bubbles and single-word main-menu buttons. Screen-reader labels remain intact; developer overlays and textual lineage tools require `--developer-overlay`.
- **Preserve the Hearthling & simulation truth:** Keep the approved mammalian Hearthling mesh/rig intact. Presentation reads `HeadlessWorld` snapshots only and never alters brains, biochemistry, weights, training, or action legality. Queued care is never presented as a creature response; unknown evidence stays `Unknown`.

## Player loops & instruments

- **Hand & 7-control care dock:** Select a creature (`PageUp`/`PageDown`, `Tab`/`Shift+Tab`, `N` urgent, `Home` snap) and zoom into a three-quarter portrait (keeps entry angle so turns stay legible). Care controls: `E` place/offer food, `C` (or right-click) pet, `J` offer orbital rattle / roll selected ball, `K` praise, `V` scold, `B` slap, `Enter` speech composer (`F1` recalls first-touch invitation; `F2` names creature). Holding a button never queues repeated pets; blocked explicit placements are never silently relocated.
- **Familiarity:** Records consumed player care per individual, decays over simulated time, persists across save/load, and tints existing rest presentation—**not** a neural input or hormone.
- **Kinship family album (`Y` or crest branch icon):** Read-only snapshot of the organism registry showing a shared porcelain cameo, five-bar crest, founder seed, missing-record mark, and deceased memorial sprig. A recorded parent genome links to an individual only when exactly one older resident record matches. Navigate with `Tab`/`Shift+Tab`, arrows, `Enter`/`Space`, `Backspace`, `Escape`.
- **Lantern pear orchard & garden survey (`U` sow / `F6` survey):** Plant up to 12 beds via the seed pouch (jade ring marks valid soil; `U` confirms). Watch 4 growth silhouettes; optional single watering after first leaves; picking drops a real loose food object and starts the next cycle; offering moves that same object near a selected creature without forcing eating. Growth/water/harvest use simulation ticks and persist in world saves. **Garden** (`F6`) switches between all planted beds.
- **Field signs & fieldglass (`Z`):** Selected Hearthling leaves up to 36 alternating transient footprints along observed ground travel (tick-aged; breaks on teleports/carries/reloads). Fieldglass (`Z`) eases the camera toward a real food/toy gift (or its carrier) with a split optical ring (and empty husk visual for consumed food without claiming who ate).
- **Rattle play (`J` / right-drag):** Hovering a loose orbital rattle displays pearl aim guides toward its fixed chime table. Tap secondary button to nudge toward the table, drag to aim elsewhere, or select the ball and press `J`. Rolls up to 6 m on simulation ticks respecting terrain/water/solids (shove state persists across save/load); chime contact emits 3 optical mint rings (not evidence of creature play).
- **Field camera (`F5` / **Photos**):** Dedicated 640×360 16:9 lens (excludes HUD/Hand/guides, never accesses OS camera) saving PNGs off-thread into player-local `field-photographs` beside UI settings (newest 48 shown; non-overwriting; no save schema impact). Indicator: pale dash (developing), jade circle (saved), coral square (failed).
- **Grounded landmarks, groundlight & understory:** Physical obstacles render as celadon **waykeepers** and hazards as **emberstones** driven directly by authoritative body coordinates/radii/opacity. Resting-depth optical centers and slope-aligned contact prints ground loose keepsakes/waystones (single-pass AA on non-minimum profiles). The nursery understory mesh (`15,584` tris, one `1536²` texture) conforms to the island clearing without casting shadows or blocking picking, while a coarse island mesh streams ahead of detailed chunks.

![Hearthling approaching the Hand in the island nursery](media/lantern-garden/portrait.png)
![Applied care glyph with loose fruit and rattle](media/lantern-garden/applied-care.png)
![Waykeeper behind rattle and emberstone beside Hearthling](media/grounded-landmarks/emberstone-clearing.png)
![Field camera print shelf reopened in a fresh process](media/field-camera/shelf.png)

## Asset rebuild & GPU QA examples

Rebuild editable assets under `crates/alife_game_app/assets/care/` (update `production_asset_manifest.json` digests whenever a shipping GLB changes):

| Subsystem | Rebuild command |
| --- | --- |
| Care keepsakes | `blender --background --python scripts/build_care_keepsakes.py` |
| Kinship cameo & signs | `blender --background --python scripts/render_hearthling_cameo.py` and `python scripts/build_kinship_signs.py` |
| Lantern orchard & signs | `blender --background --python scripts/build_lantern_orchard.py` and `python scripts/build_orchard_signs.py` |
| Garden survey plates | `blender --background --python scripts/render_garden_specimens.py` |
| Nursery understory | `python scripts/paint_nursery_floor.py` then `blender --background --factory-startup --python-exit-code 1 --python scripts/build_nursery_understory.py` |
| Sanctuary landmarks | `blender --background --factory-startup --python-exit-code 1 --python scripts/build_sanctuary_landmarks.py` |

Verification & GPU playthrough examples (Windows MSVC debug builds require a 16 MiB stack: `cargo rustc --locked -p alife_game_app --features production-voxel-frontend --example NAME -- -C link-arg=/STACK:16777216`, then run from repo root):

```powershell
cargo run --locked -p alife_game_app --features production-voxel-frontend --bin alife_game_app -- validate-production-assets
cargo test --locked -p alife_world --test canonical_new_game player_familiarity
cargo test --locked -p alife_game_app --features production-voxel-frontend --lib production_voxel_renderer
cargo test --locked -p alife_game_app --features production-voxel-frontend --lib production_conversation_lineage_ui
python -m unittest scripts/test_nursery_understory.py scripts/test_sanctuary_landmarks.py
```

Available GPU smoke examples (`crates/alife_game_app/examples/`): `lantern_garden_playtest`, `orchard_watch`, `orchard_resume`, `garden_survey_walk`, `field_signs_walk`, `field_camera_walk`, `rattle_walk`, `landmark_walk`, `groundlight_study`.

**Open work:** Human first-time playtesting, physical assistive-device audit, wider island art beyond the nursery clearing, and long-session playthroughs with born descendants.
