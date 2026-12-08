# Island renderer benchmark

NVIDIA GeForce RTX 3050 8 GB, Vulkan, Intel Core i7-3770K, Windows 10. Both runs used the optimized Bevy game at 1920 × 1080 with the MinSpecComfort1080p profile, the same Nursery camera, 1× playback, and immediate presentation. Sampling began 20 seconds after the terrain and inland-water meshes were ready. Frame times come from Bevy’s render schedule after submission and presentation.

| Live residents | Sample seconds | Rendered frames | Average FPS | p95 frame time | Committed world ticks | Mean 3D draw groups | Mean mesh instances |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 25.000 | 1,462 | 58.48 | 38.42 ms | 500 | 170.80 | 1,532.07 |
| 50 | 25.036 | 112 | 4.47 | 284.25 ms | 112 | 185.75 | 1,939.69 |

The draw-group count uses Bevy’s opaque and alpha-mask render bins and sorted transparent items for the main 3D pass. The 50-resident fixture used one 64-slot neural allocation with 50 occupied slots. All residents advanced on the regular GPU-authoritative gameplay path. The native capture at world tick 210 recorded 11 creatures at LOD0, 29 at LOD1, and 10 at LOD2.

The six-resident run met its frame-rate target. The 50-resident run missed the 20 FPS target. A separate 60-second instrumented run averaged 227.48 ms per frame inside the synchronous live tick stage. The renderer, presentation, and uninstrumented remainder together averaged 10.48 ms per frame. GPU inference and plasticity timestamps accounted for 2.73 ms per frame. The synchronous live tick is the measured frame-rate limit at this population.

## Native captures

- [Daytime Nursery](01_nursery_shaders_day.png)
- [Nighttime Nursery and bloom](02_nursery_bloom_night.png)
- [Mist Falls and whitewater](03_waterfall_river_water_shader.png)
- [Sunlit Meadow at dusk](04_dusk_meadow_clouds_haze.png)
- [Live 50-resident Nursery](05_50_creatures_perf_view.png)

## Checks

- Quick repository check and core boundary check passed.
- Focused renderer suite passed 276 tests.
- New Game lifecycle suite passed 4 tests.
- World library suite passed 390 tests with 3 ignored.
