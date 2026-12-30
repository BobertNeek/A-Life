# Qualia: the Lantern Garden

The Lantern Garden pairs the Hand interactions of *Black & White* with the tactile nursery of *Creatures 3 / Docking Station* in a cozy soft-sci-fi world.

## Presentation

- **Keep on-screen text extremely minimal.** Let silhouettes, motion, light and icons show what’s happening. Use a short label when a control is unclear or a brief reason when an action fails. Avoid repeated descriptions and popups that narrate what the player can already see. Keep extra detail available on request.
- **Speech and accessibility.** Keep creature speech bubbles and full screen-reader labels. Developer overlays and textual lineage tools require `--developer-overlay`.
- **Preserve the Hearthling & simulation truth:** Keep the approved mammalian Hearthling mesh/rig intact. Presentation reads `HeadlessWorld` snapshots only and never alters brains, biochemistry, weights, training, or action legality. Queued care is never presented as a creature response; unknown evidence stays `Unknown`.

## Player loops & instruments

- **Hand** — Hold right on a creature to lead it at its walking pace. Shift + right-click lifts it. Hold left on a loose item to pick it up. Press `X` to store it or open the drawer with an empty hand. Storing a clay ball pauses its awakening.
- **Care dock** — Select a creature with `Tab` or `Shift+Tab`, then press `Home` for a portrait. Use `E` for food, `C` or a left-button stroke to pet, `J` for a toy, `K` to praise, `V` to scold, `Enter` for speech and `U` for the orchard. `B` slaps the targeted creature and can hurt it even in its sleep. The dock hides inside the Studio and Kiln.
- **Familiarity:** Records consumed player care per individual, decays over simulated time, persists across save/load, and tints existing rest presentation—**not** a neural input or hormone.
- **Kinship family album (`Y` or crest branch icon):** Read-only snapshot of the organism registry showing a shared porcelain cameo, five-bar crest, founder seed, missing-record mark, and deceased memorial sprig. A recorded parent genome links to an individual only when exactly one older resident record matches. Navigate with `Tab`/`Shift+Tab`, arrows, `Enter`/`Space`, `Backspace`, `Escape`.
- **Lantern pear orchard & garden survey (`U` sow / `F6` survey):** Plant wherever the soil is suitable and there is room for the bed. A jade ring marks soil where `U` can plant. Watch for the first leaves, then water once. Picking starts the next cycle. Offer that same pear to a nearby creature or put it in the satchel. Creatures decide whether to eat. Growth, watering and harvest use simulation ticks and persist in world saves. In **Garden** (`F6`), **Next Ready** marks the next bed you can water or pick. **Visit Bed** takes you there.
- **Field signs & fieldglass (`Z`):** Selected Hearthling leaves up to 36 alternating transient footprints along observed ground travel (tick-aged; breaks on teleports/carries/reloads). Fieldglass (`Z`) eases the camera toward a real food/toy gift (or its carrier) with a split optical ring (and empty husk visual for consumed food without claiming who ate).
- **Rattle play (`J` / right-drag):** Hovering a loose orbital rattle displays pearl aim guides toward its fixed chime table. Tap secondary button to nudge toward the table, drag to aim elsewhere, or select the ball and press `J`. Rolls up to 6 m on simulation ticks respecting terrain/water/solids (shove state persists across save/load); chime contact emits 3 optical mint rings (not evidence of creature play).
- **Field camera (`F5` / **Photos**):** Dedicated 640×360 16:9 lens (excludes HUD/Hand/guides, never accesses OS camera) saving PNGs off-thread into player-local `field-photographs` beside UI settings (newest 48 shown; non-overwriting; no save schema impact). Indicator: pale dash (developing), jade circle (saved), coral square (failed).
- **Grounded landmarks, groundlight & understory:** Physical obstacles render as celadon **waykeepers** and hazards as **emberstones** driven directly by authoritative body coordinates/radii/opacity. Resting-depth optical centers and slope-aligned contact prints ground loose keepsakes/waystones (single-pass AA on non-minimum profiles). The nursery understory mesh (`15,584` tris, one `1536²` texture) conforms to the island clearing without casting shadows or blocking picking, while a coarse island mesh streams ahead of detailed chunks.

## Earlier Hearthling builds

These images document the original nursery before the Kilnkin, clay hand and ceramic controls.

![Hearthling approaching the Hand in the island nursery](media/lantern-garden/portrait.png)
![Applied care glyph with loose fruit and rattle](media/lantern-garden/applied-care.png)
![Waykeeper behind rattle and emberstone beside Hearthling](media/grounded-landmarks/emberstone-clearing.png)
![Field camera print shelf reopened in a fresh process](media/field-camera/shelf.png)

## Verification and asset rebuilds

```powershell
cargo test --locked -p alife_world --test integration canonical_new_game::player_familiarity
cargo test --locked -p alife_game_app --features production-voxel-frontend --lib -- production_voxel_renderer:: production_conversation_lineage_ui::
python -B scripts/test_hearthling_skin_bounds.py
```

The offline Blender recipes, authoring tests, and scripted GPU walks are
[archived at revision 340e9017](../README.md#reproducing-older-builds).
Use that revision's guide with its matching builders. Update the production
asset manifest digests whenever a shipping GLB changes.

**Open work:** Human first-time playtesting, physical assistive-device audit, wider island art beyond the nursery clearing, and long-session playthroughs with born descendants.
