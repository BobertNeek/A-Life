# Island end of life and restart

Run the opt-in production regression on a hardware GPU. It uses a temporary
profile, an isolated asset root and a private copy of the test executable.
The production Bevy shell runs without a window, audio or the interactive
tick worker. No installed player world or settings are needed.

```powershell
$env:TEMP = 'E:\Dev\tmp'
$env:TMP = $env:TEMP
$env:CARGO_TARGET_DIR = 'E:\Dev\cargo-target\qualia-night-app'
$env:RUST_MIN_STACK = '16777216'
cargo test --locked -j 2 -p alife_game_app --features production-voxel-frontend --lib new_game_turnover_and_fresh_process_memorials -- --ignored --nocapture --test-threads=1
```

Each phase starts a separate process and must emit a success marker.

1. Start New Game with public seed 21419 and the default four certified R86
   Standard2048 founders. Verify both pairs' scents and the inherited weights.
   Let the GPU simulation produce descendants and praise the children through
   the ordinary care API. If no two offspring have learned each other's scent
   after 31 ticks, use the player Hand to set one down near another. The
   32nd live tick must record the encounter in both directions. Save through
   the game.
2. Reopen the checkpoint. Compare the complete saved creatures, referenced
   assets, world, relationship evidence and learned scent history. Project
   each founder's organs through late and terminal wear using the production
   ageing curve. The fixture accelerates body wear only. The next live ticks
   must perform death, archive publication and retirement. Verify the
   surviving roster and every surviving pair's encounter history, reload
   with the menu, visit the family tree and select
   a memorial with the Family shortcut. Rewind to the earlier living cohort
   and return. Damage only the disposable archive's derived SQLite index.
3. Reopen after turnover. Check the rebuilt archive, immutable birth and life
   links, acquired state and further sealed GPU actions. Reject truncated
   JSON and a damaged authority artifact while retaining the running state.
   Exercise a direct save with the earlier ID-only stones, return to the
   current save and publish a later checkpoint.

The archive keeps the genetic record and life statistics under the ordinary
capture policy. Viewing a memorial does not grant clone eligibility. A legacy
stone resolves only when the run has one unambiguous matching life.

This is automated lifecycle evidence. Natural lifespan, rendered appearance,
sound and human input acceptance require separate checks.
