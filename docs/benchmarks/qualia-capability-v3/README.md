# Qualia Creature Capability Benchmark v3

Run the disclosed 36-point supplement with the [native trial instructions](NATIVE_TRIALS.md).
See [advanced tests](ADVANCED_TESTS.md) for the whole-rubric inventory, the native reroute rehearsal, and the Tier B/C observation requirements.

Qualia v3 assigns **100 points across 12 domains and 59 case families** to a persistent, embodied creature. The frozen 29-case v1 card supplies 10 points of regression evidence. The remaining 90 test what the creature can do with new layouts, conflicting needs, lived experience, other creatures and future brain mechanisms.

| Domain | Points | Tier A | Tier B | Tier C |
|---|---:|---:|---:|---:|
| 1. Core Foundation | 10 | 10 | 0 | 0 |
| 2. Compositional Receptive Language | 10 | 7 | 0 | 3 |
| 3. Grounded Expressive Language | 9 | 6 | 0 | 3 |
| 4. Natural Woodland and 3D Terrain Navigation | 9 | 7.25 | 1.75 | 0 |
| 5. Hunting, Tools and Novel Motor Composition | 8 | 4.75 | 0 | 3.25 |
| 6. Biological Drives and Homeostatic Conflict | 7 | 6 | 0 | 1 |
| 7. Danger, Self-Defense and Few-Shot Avoidance | 8 | 3.5 | 4.5 | 0 |
| 8. Working Memory, Interruption Recovery and Episodic Recall | 9 | 7 | 2 | 0 |
| 9. Reversal, Concepts and Continual Retention | 8 | 0 | 8 | 0 |
| 10. Curiosity, World Modeling and Bounded Planning | 7 | 0 | 3 | 4 |
| 11. Social, Observational and Cultural Learning | 7 | 0 | 5 | 2 |
| 12. Development, Capacity and SLM Independence | 8 | 0 | 3.75 | 4.25 |
| **Total** | **100** | **51.5** | **28** | **20.5** |

- **Tier A** exercises gameplay mechanisms already present in the source. The frozen suite and three flat scene families fit existing native profiles. The other 36 points need scenario and observer adapters before native qualification. See the implementation plan for each prerequisite.
- **Tier B** reserves permanent points for near-term production hooks including in-life reversal, sleep consolidation, observation, structure, growth and paired semantic-prior comparisons.
- **Tier C** reserves permanent points for future language, planning, tool and remedy causality, specialized brain regions and local learning, culture, heredity, portability and efficiency.

The **Master** view keeps the 100-point denominator through every activation. Explicitly unimplemented B/C cases contribute no points. The **Active** view uses the fixed 51.5-point Tier A denominator. Both require complete evidence for their active cases.

| R44 projection | Conservative | Expected | Optimistic |
|---|---:|---:|---:|
| Master at Tier A launch, out of 100 | 10.208 | 11.208 | 12.646 |
| Active, converted from 51.5 to 100 | 19.822 | 21.764 | 24.555 |
| Master with all tiers qualified, out of 100 | 10.458 | 11.958 | 16.771 |

The disclosed R44 receipt is the measured input for the 9.833-point v1 anchor. All new-case values are projections for an unchanged R44. The current package qualifies neither the projected scores nor a native R45 run. A 15.5-point qualification screen may begin with exact Currents that pass admission and pinned binaries. Publish the Active score after all 51.5 points have qualified paired evidence.

## Validate locally

From the repository root:

```powershell
python docs/benchmarks/qualia-capability-v3/validate_benchmark.py
```

The validator uses the Python standard library and leaves the workspace unchanged. It checks exact totals, rung ordering, pair definitions, architecture coverage and both projected ceilings.

- [Specification and per-case calibration](SPEC.md)
- [Manifest](qualia-capability-v3.json)
- [Tier A native implementation plan](TIER_A_IMPLEMENTATION_PLAN.md)
- [Tier B and Tier C engine hooks](TIER_B_ENGINE_HOOKS.md)
