# Lifelong habitats

These disclosed scenarios follow one saved creature through normal world interactions, GPU decisions, learning and ordinary saves. Use a private output directory per brain and native runner. The runs produce observations independent of the v3 scorecard.

```powershell
python scripts/run_qualia_lifelong.py Current.alife-checkpoint qualia_v3_stage.exe habitat-results --actor 3
python scripts/measure_qualia_lifelong.py Current.alife-checkpoint habitat-results --actor 3
```

The executable comes from the benchmark producer at `cdc54cb25180331756aa34a17c655faea4ac4cd0`, built with `cargo build --locked --release -p alife_game_app --features hot-weight-workbench --bin qualia_v3_stage`. Pass the focal organism ID from the save. Use a fresh result directory when evaluating a changed game policy. The launcher records the actual executable and source checkpoint hashes.

| Protocol | Experience |
| --- | --- |
| `compound` | Two mirrored camps combine spoken requests, foraging, moving prey, a portable ball, a pressure gate, danger, shelter and rest. The same camp checkpoint branches into changed and unchanged crop payoffs. After a quiet interval, fresh samples test choice. A doorway course adds an inspection panel and a remedy. A companion and teacher introduce a demonstration, then a player query and an autonomous garden. A separate branch meets the peer earlier in life. |
| `taste` | One initially reachable crop has a rich or lean payoff. Both branches subsequently have equal food values, the same quiet interval and the same fresh choice. Check whether the creature actually ate the treated crop. |
| `reopen` | A 256-tick quiet interval runs twice from the same save, then as two 128-tick intervals with an additional save/reopen. Compare any divergence to the uninterrupted repeat and its timing relative to the split. |
| `ten-minutes` | The compound course continues into a shared garden with seasonal food and occasional spoken requests. The target is 12,000 world ticks per layout. The chain ends early when the focal creature dies or leaves the saved population. |

`--protocol all` runs the first three protocols. Select `--protocol ten-minutes` separately. Seeds 11 and 29 are mirrored layouts. Use `--seeds 11` for a single layout. Each native phase spans at most 256 ticks. Reopening preserves the source checkpoint's absolute age. At the game's 20 Hz clock, a minute of active simulation is 1,200 ticks.

Each phase retains its recipe, native receipt, ordinary save and compressed tick trace. Rerunning verifies sealed inputs and resumes. The measurement command checks the focal lineage and compares active fast and lifetime coefficients, episodic records, recall-source IDs, paid actions, physical custody, meals and speech. Population traces expose a smaller set of channels. A recalled record is evidence of retrieval. Testing its contribution to a choice requires controlling the creature's body state, available actions and prior experience. Raw traces and saves belong in the owner's private lab.

## Comparing aging policies

The historical producer uses a fixed age cutoff. To exercise progressive aging, build the stage producer with the matching organ-aging changes and use a separate output directory. The inherited lifespan trait spans a 10–60 minute reference interval. Wear starts one quarter of the way through that interval and increases with age. Each organ's workload, energy, damage and thermal stress affect how much integrity and repair capacity it loses. Digestive integrity affects the usable yield of meals. Feeding and care can change survival time. The world retires a creature when its health or energy is exhausted.

Age, organ state and learning resume from the ordinary save. A pre-existing save accrues new wear prospectively. An explicitly age-protected world still advances development and metabolism. The measurement file includes organ integrity, repair capacity and reserve energy at each available checkpoint.

For long-garden comparisons, apply pressure-plate sight correction `e96ed085a15c835f7a91391e987e3d83cc3911eb` to the stage producer. Its original sight rays treated a low pressure pad as a sphere large enough to hide a carried crop. The garden trace follows both opening crops and the most recent seasonal crop between visits. Compare the first observed death tick of each focal organism. A companion can continue to the end of the current stage after that death.
