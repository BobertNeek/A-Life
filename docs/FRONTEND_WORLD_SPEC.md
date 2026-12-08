# A-Life — Exhaustive Frontend & Island World Design Specification

> **Document role:** Complete, zero-ambiguity design specification for the playable game frontend (`alife_game_app`) and physical island world (`alife_world`), written so an implementation agent (Astra) can build the entire game systematically without making ad-hoc or weak gameplay decisions.
>
> **Strict scope boundary (EXCLUDED from this spec):** Creature neural networks, WGSL cognition, RL training, internal biochemistry, hormone math, and genetics internals are **explicitly excluded**. Those remain owned by `alife_core` / `alife_gpu_backend` / `alife_runtime`. This document specifies **only** the frontend, visual/audio presentation, player UX, physical island simulation, ecology, flora, fauna, foods, interactive objects, world-facing bodily needs, and game loops.

---

## 0. Honest Triage of Existing Code & Assets (Keep vs. Replace)

Do **not** treat earlier prototype art or UI decisions in the repo as sacred. Follow this explicit keep/replace contract:

### KEEP & BUILD UPON
1. **The Hearthling (`assets/creatures/hearthling/hearthling.glb`):** Warm, expressive, adorable mammalian creature design (fox ears, bright eyes, bushy tipped tail, readable silhouette). Keep the core character design and expand its life-stage proportions, expressions, animations, coat variety, and distance LODs.
2. **Authoritative World & Core Contracts (`alife_world`):** Single-truth world simulation, physical 2-step pickup-then-eat (`Eat`), swept-sphere clearance, deterministic `autonomous_critters.rs`, tick-persisted garden beds (`OrchardBed`), `ExactResume` atomic save/load, AccessKit accessibility hooks, and `reveal_creatures` camera-canopy hiding.
3. **Footprints (`field_signs.rs`):** Charming, readable ground pawprints that make creatures feel physically present. Keep and match to terrain surfaces.
4. **Core Feature Ideas (Redesigned Cleanly):** The tactile **Hand** cursor (`wizard-god-hand.glb`), **Photo Camera (`F5`)**, **Kinship Family Tree (`Y`)**, and **Garden Planting**.

### REPLACE / THROW OUT (Do NOT Preserve These Prototype Mistakes)
1. **Replace `island-v1.bin` with a brand-new handcrafted `island-v2.bin`:** The existing `island-v1.bin` is a flat, featureless olive pancake split by a straight ruler-cut canyon with repetitive spiky `abs(sin)` sawtooth mountain fins. Replace it with an organic, richly contoured, handcrafted paradise island (Section 3).
2. **Replace the dogmatic "zero-text cryptic dark-teal HUD":** The existing top-left dark-teal rectangle with 7 unlabeled monochrome icons (`apple / bolt / eye / neutral-face / moon / thumb / heart` + random bars) forces players to guess hieroglyphics and blocks the viewport. Replace with a **warm, compact, legible parchment/wood UI** using crisp icons **paired with clear 1–2 word labels & hover tooltips** (still zero walls of tutorial prose!).
3. **Replace bizarre plastic/abstract props with grounded, natural, timeless designs:**
   - **Throw out** `ceramic-waystone.glb` (looks like melted white fried eggs on grass) → replace with natural **mossy river stepping stones & carved stone trail cairns**.
   - **Throw out** `orbital-rattle.glb` (plastic neon-blue sci-fi ring around a pumpkin) → replace with joyful tactile toys (**Stitched Ball, Wooden Bell-Wheel, Woven Doll, Toy Drum, Rope Swing, Floating Leaf-Boat**).
   - **Throw out** `waykeeper.glb` (pastel shark fin) → replace with **natural mossy boulders, weathered stone arches, and carved sanctuary boundary stones**.
   - **Throw out** dull muddy `emberstone.glb` → replace with unmistakably hot **Glowing Magma-Seam Hearth/Volcanic Stones** (real pulsing orange-red embers + rising heat shimmer + faint smoke wisps).
   - **Throw out** weird vertical `orchard-fruit.glb` → replace with unmistakable, appetizing natural foods (apples, pears, berries, carrots/roots, melons, acorns, mushrooms, critters).
   - **Drop over-engineered gimmicks** like `OrchardCourt` (`aisle`/`landing`/`rims`), `Fieldglass (Z)` empty-husk telescope mode, and `wick_pot` boilerplate unless refactored into simple, intuitive natural interactions.
4. **Replace the bare flat olive ground look:** Never ship sparse stick-bushes on a blurry green floor. Every region must have layered wind-swaying grass, wildflowers, ferns, ground litter, dappled tree shadows, smooth terrain texture blending, and warm golden sunlight + atmospheric depth.

### Strictly Forbidden Gameplay & UX Anti-Patterns
- **NO** text walls, multi-paragraph tutorial popups, quest logs, "objective trackers", XP bars, level-up popups, skill trees, currency/gold shops, crafting spreadsheets, or mobile-game timers.
- **NO** permanent corner minimap box cluttering gameplay (use the toggleable **Illustrated Island Map `M`**).
- **NO** dishonest UI: queued care is never displayed as confirmed creature agreement; blocked placements never silently teleport to another tile; unknown stats display honestly as `—`.
- **NO** magic instant full-heal / instant feed / visibility-to-eating shortcuts that bypass physical objects or world reach.
- **NO** color-only differentiation for safe vs. toxic food or hazards (always pair color with distinct silhouette, posture, and particle/sound cues for colorblind clarity).
- **NO** invisible walls (every impassable cliff, deep ocean edge, or bramble barrier must look physically impassable).
- **NO** hostile animals or lethal hazards spawning inside the Sanctuary Nursery.
- **NO** decorative fake food/toys on the ground that aren't real `alife_world` objects.

---

## 1. Complete Game Loop

### 1.1 Title Screen, Saves & New Sanctuary Setup
- **Live Title Backdrop:** On launch, the camera orbits gently over the sunlit Sanctuary Valley (live rendered island with swaying trees, sparkling river, and drifting clouds).
- **Clean Menu Rail (warm parchment/timber theme, clear single-word buttons):**
  - **Continue** — Immediately loads the most recent save (hidden if none exist).
  - **Worlds** — Visual Save-Slot Shelf (up to 6 worlds). Each card shows: latest Photo Camera snapshot (or valley preview), World Day, living Hearthling count, cameo portraits of residents, and Load / Duplicate / Delete buttons. Failed loads show a clear warning and **never** corrupt or overwrite live state.
  - **New World** — Simple, visual sanctuary setup:
    - World Seed (randomize icon or custom seed)
    - Starting Hearthlings (`1–6`, default `3`)
    - Founder Line selector (Built-in Founders OR any player-created **Promoted Breeds** from previous worlds!)
    - Aging mode toggle (`Natural Lifespan` default, or `Ageless Sanctuary` opt-in)
  - **Settings** — Clean tabbed panel:
    - *Graphics:* Quality (`Low` / `Medium` / `High`), Resolution, Fullscreen/Windowed, VSync, Anti-Aliasing, Foliage Density.
    - *Audio:* Master, Ambience, Creatures, Foley sliders + Mute on Unfocus.
    - *Controls:* Full keybind remapping, camera pan/orbit/zoom speed, invert orbit, Autopause on focus loss.
    - *Accessibility:* High-contrast interaction outlines, off-screen urgent call visual captions, reduced camera motion, UI scale (`90%–130%`).
  - **Quit** — Clean exit (prompts quick-save if unsaved progress exists).

### 1.2 Second-to-Second & Minute-to-Minute Core Care Loop
Inspired by the tactile magic of ***Black & White*** + ***Creatures 3***:
1. **Observe & Read Body Language:** Glide across the island or jump between creatures (`Tab`/`Shift+Tab`, `N` most urgent, `Home` return to Nursery). Read what a Hearthling needs from its **ears, posture, gait, coat, and voice**—confirmed by a clean compact inspector card when clicked.
2. **Direct Tactile Hand Interaction (World-First, Not Menu-First):**
   - **Pick Up & Carry (`Left-Click + Hold`):** Grab any loose fruit, root, nut, mushroom, toy, stick, reed bundle, salve-moss, nest cushion, lantern, or egg directly off the world or pick ripe fruit straight from trees/bushes/garden beds! Move it smoothly through 3D space (with a soft drop shadow + valid green / blocked red placement ring on the ground) and release to set down, or flick slightly while releasing to **gently roll/toss** a ball or fruit!
   - **Carry a Hearthling (`Left-Click + Hold` on creature for `0.4 s`):** Gently scoop a creature up in the Hand (cute dangling/tucked carry pose) to rescue it from trouble or introduce it to a new meadow, then set it down only on valid flat ground.
   - **Pet & Comfort (`Right-Click + Stroke` on creature, or `C`):** Physically rub/stroke the Hand gently over the Hearthling's head/back—soft purr, happy ear wiggle, warm comfort glow. Also acts as gentle affection/reassurance!
   - **Praise (`K`) & Scold (`V`):** Expressive Hand gestures (warm encouraging beckon/pat with soft chime vs. firm finger-wag with low tone) paired with clear hover tooltips in the compact bottom action bar.
   - **Gentle Tap / Boundary Slap (`B`):** Light crisp swat when actively discouraging dangerous behavior (e.g., poking glowing volcanic coals or eating toxic mushrooms). Holding any button never spams repeated doses.
   - **Speak & Teach (`Enter`):** Open the clean floating speech bar right above the bottom dock. Type words (or click quick-word chips) while pointing at or holding an object—the Hand emits a visible **expanding ground sound-ring** showing the exact audible radius so the player intuitively sees who can hear them!
   - **Name Creature (`F2`):** Click the creature's name tag or press `F2` to name/rename any Hearthling.
   - **Garden & Place (`U` or Hand Pouch):** Sow garden plots, water them with the Hand watering can, harvest ripe crops, and place cozy shelters/lanterns/toys anywhere on valid ground.
3. **Watch Autonomous Life Unfold:** The player is a **gardener and gentle guide**, never a puppetmaster. Step back, adjust time speed (`Space` Pause, `1x`, `2x`, `4x`), and watch Hearthlings forage, drink, play with toys, chase critters, explore valleys, teach or mimic peers, curl up in nests at dusk, and build a living community.

### 1.3 Diurnal (Day / Night) & Weather Loop
One full island day = **16 real-time minutes at `1×` speed** (`19,200` ticks at `20 Hz`, configurable):
- **Dawn (`05:30–08:30`):** Soft warm peach-gold sun rising over the eastern sea; morning mist lifts from the river valley; dew refreshes grass and tops up Dew-Bowls; birdsong swells; fireflies fade.
- **Day (`08:30–16:30`):** Bright warm golden sunlight, clear turquoise water, butterflies/dragonflies/critters active, cool shade under broadleaf trees, warm basking rocks.
- **Golden Hour / Dusk (`16:30–19:30`):** Rich amber sunlight stretching long shadows; **Stone Hearth & Camp Lanterns** flicker warmly to life; ripe **Glow-Pears** emit soft golden halo; river frogs start singing; creatures naturally gravitate toward shelter and peers.
- **Night (`19:30–05:30`):** Luminous silver-indigo moonlight (always cleanly readable—never pitch black!), fireflies drift through meadows and riverbanks, stars reflect in the central lake, ambient air cools across highlands—making cozy nests and warm hearthlight genuinely inviting.
- **Deterministic, Save-Persisted Weather (4 States, Telegraphed Naturally):**
  - **Sunny / Clear (~55%):** Warm, drying, bright visibility.
  - **Breezy / Windy (~20%):** Visible swaying grass/trees, drifting blossoms/leaves, gulls riding gusts; chills exposed ridges unless behind windbreaks/pines.
  - **Gentle Rain (~18%):** Clouds darken and gulls swoop lower 60 seconds prior; visible soft rain streaks, puddle shimmer, water ripples; **automatically waters all garden plots**, refills Dew-Bowls, wets exposed coats (encouraging shelter under trees, hollow logs, or nursery roofs), and causes fresh mushrooms to sprout in the woods afterward!
  - **Valley Mist (~7%):** Soft drifting morning fog in river/lagoon valleys that burns off with the rising sun.

### 1.4 Organic Island Exploration & Sanctuary Building Loop
- **Zero artificial gates or locked regions.** The entire `900 m × 900 m` island is open from Day 1.
- **Natural geographic gradient:**
  - **Heartland Sanctuary (Nursery Clearing, Orchard Terrace, Emerald Lake, Silver-Run Shallows):** Safe, warm, abundant varied foods, shallow freshwater, zero dangerous animals.
  - **Mid-Island Wilds (Whispering Woods, Sunlit Meadow, Fern & Mushroom Ravine, South Sandy Bay, East Reed Marsh):** Richer food variety, natural obstacle/detour terrain (brambles, river bridges, boulders), playful toys/puzzles, mobile prey critters, and honest toxic mushrooms.
  - **Outer Highlands (Amber Fruit Terraces, Pine Ridge, Steaming Hot Springs, Volcanic Ember Basin, Eagle Crest Summit & Sea Cliffs):** Dramatic verticality, cold alpine gusts, glowing volcanic hazards, high-calorie nuts/figs/alpine berries, healing thermal pools, and territorial highland boars/wasps.
- **Outpost Stewardship:** Players can turn any scenic clearing on the island into a lived-in mini-sanctuary by placing a **Cozy Nest Bed**, a **Hearth Lantern**, a **Dew-Bowl**, a **Toy / Chime**, and planting **Garden Beds**—naturally drawing Hearthling families outward across generations.

### 1.5 Generational Lifecycle & Legacy Loop
1. **Courtship & Physical Egg:** Adult Hearthlings who meet within physical reach can produce a warm, speckled **Hearthling Egg** on the ground. Players or parents can gently carry it to a **Woven Nest** or the warm **Nursery Incubator Hearth**. Gentle wobbling, warm pulse, and hairline shell cracks telegraph hatching.
2. **Baby → Child → Adolescent → Adult → Elder:**
   - **Baby/Child:** ~60% scale, oversized floppy ears, rounder face, bouncy trot, high playful chirps, stays close to warmth/parents.
   - **Adolescent:** ~85% scale, lanky energetic stride, bold curiosity.
   - **Adult:** Full stature, rich coat markings, full carrying strength, breeding capable.
   - **Elder:** Gentle silvering on muzzle and ear tips, unhurried wise gait, longer warm naps by the hearth.
3. **Passing & Memorial:** On natural death (or untimely demise), a quiet **Memorial Blossom Stone** appears at that spot (non-blocking, saved in world), the life archive seals permanently, and the individual's page in the **Kinship Family Tree (`Y`)** receives a golden memorial leaf.
4. **Breed Promotion (`Sanctuary Shrine` or `Kinship Tree`):** Any standout adult or archived elder can be promoted into a **Named Founder Breed** (`DurableLearnedFounder`), saved with its portrait cameo so players can start future worlds with their proudest lineage!

---

## 2. Everything the Creature's Body Needs (World & Frontend Contract Only)

> *Specifies ONLY physical world supplies, environmental stressors, and visible body-language / HUD cues—strictly excluding internal brain or chemistry implementation.*

| Bodily Need | Physical World Supplies & Remedies | Environmental Stressors | Visible Body Language & Clear Feedback |
| :--- | :--- | :--- | :--- |
| **1. Hunger (Nutrition)** | 14 physical foods (fruits, roots, seeds/nuts, melons, mushrooms, live prey critters); genuine 2-step pickup-then-eat animation with bite crumbs & crunch sound. | Time, climbing, carrying heavy items, shivering in cold. | Drooping ears, slightly hunched walk, ground-sniffing head dips, soft tummy/hunger chirp; perked ears & happy munching chew when fed. |
| **2. Thirst (Hydration)** | Freshwater rivers, Emerald Lake, Gorge pools, rain puddles, Dew-Bowls, juicy fruits (Lantern Pear, Honey-Melon, Lotus Bulb). **Ocean saltwater causes clear head-shake recoil** (non-hydrating). | Warm sun-baked slopes, prolonged running, dry ridges. | Panting/lip-licking, lingering at water's edge; kneeling lap animation with water ripples when drinking. |
| **3. Sleep & Rest (Fatigue)** | Dry flat ground (basic rest), **Woven Nest Beds / Moss Cushions / Hollow-Tree Den / Nursery Roofed Alcove** (deep, warm, sheltered rest). | Long treks, steep climbs, rain/noise waking them prematurely. | Wide yawn, heavy half-closed eyes, slow blinking, curling into a fluffy sleeping ball with gentle breathing & tiny soft Zzz/dream wisps; startled jump-up if poked or hurt. |
| **4. Warmth & Cooling (Thermal)** | **Warmth:** Sunlit basking slabs, Hearth & Camp Lanterns, Geothermal Hot Springs, cozy nests, Alpine Star-Berries. **Cooling:** Broadleaf tree shade, river/lake wading, waterfall mist. | Night chill, highland wind, rain soak, standing too close to glowing volcanic coals. | **Cold:** Tucked shoulders, visible shiver tremors, puffed fur. **Hot:** Open-mouth pant, sprawled flop in tree shade. **Burn:** Crisp recoil hop + tiny ember spark. |
| **5. Safety & Healing (Health)** | Rest in clean warm nest, eating **Salve-Moss**, soaking in shallow **Geothermal Hot Springs**, gentle Hand petting (comfort). *No instant magic heal buttons.* | Glowing volcanic coals, thorny brambles, toxic puff-shrooms, rotten food, steep scree tumbles, Bristle-Boar bumps, Wasp stings. | Slight favoring limp, cautious flinch near recent hazard, muted dull coat sheen, curled recovery rest; gradually regains lively bounce as healed. |
| **6. Cleanliness & Coat Comfort** | Drying by fire/sun, rinsing in clean freshwater shallows, cute self-grooming paw-wipe animation, gentle Hand brushing/petting (`C`). | Rain soak, mud/marsh wading. | Darker glossy wet fur + vigorous full-body dog-shake sending water droplets flying; brown mud specks on paws/belly after marsh play. |
| **7. Play & Enrichment** | Stitched Ball, Wooden Bell-Wheel, Woven Doll, Toy Drum, Wind-Chimes, Balance Logs, Rope Swing, Floating Leaf-Boat, Stepping-Stone Music Plates, chasing critters. | Bare empty terrain with nothing to interact with. | Playful pounce-bow, hopping chase, tail flicks, joyful trills, resonant chimes/bounces on contact. |
| **8. Social Affection & Companionship** | Hand petting/praise, talking (`Enter`), peer nuzzling/huddling/mutual grooming, playing together, staying near family. | Prolonged isolation, harsh scolds/slaps. | Leaning warmly into the Hand, soft contented purr/trill, cozy curled huddle with peers, warm hearth-tint aura when resting near trusted caregiver; ears pinned back & step away on scold/slap. |
| **9. Physical Carrying & Handling** | Picking up and carrying foods, toys, sticks, nesting reeds, salve-moss, eggs (single-item physical hold + clean compound swap). | Attempting to grab fixed rocks, out-of-reach targets, or player-held items. | Clear mouth/two-paw carry pose, visible weight lean on melons/eggs, gentle set-down animation. |
| **10. Growth & Aging Dignity** | Continuous visual growth (`Egg → Baby → Child → Adolescent → Adult → Elder → Memorial`). | Passage of simulated life & environmental wear. | Distinct size/ear/face proportions per stage, silvering coat tips in elderhood, peaceful passing into a Memorial Blossom Stone. |

---

## 3. Redesigned Handcrafted Island Map (`island-v2.bin`) & All 14 Locations

**Replace `island-v1.bin` completely.** Sculpt a brand-new, organically eroded **`900 m × 900 m`** island (`X ∈ [-450, +450]`, `Z ∈ [-450, +450]`, `water_level = 0.0`, max elevation `~145 m`) so every single square meter feels dense, intentional, cozy, and playable—with **zero knife-cut trenches**, **zero spiky `abs(sin)` fins**, **zero empty green pancakes**, and **100% natural, navigable slopes** linking every biome!

### 3.1 ASCII Master Map (`island-v2.bin`, North = `-Z`, South = `+Z`, West = `-X`, East = `+X`)

```text
                       NORTH OCEAN (Z = -450)
                  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
              ~~~~   [14b] SEA-STACK CLIFFS       ~~~~
            ~~~         (0, -370)  40m               ~~~
          ~~~     .--===++++++++++++++++===--.         ~~~
         ~~     .-=++  [14a] EAGLE CREST      ++=-.      ~~
        ~~     -=++     SUMMIT (20, -290) 145m   ++=-     ~~
       ~~     -=+ [12] PINE HIGHLANDS   [13] HOT   +=-     ~~
      ~~     -=+   (-210, -170) 85m     SPRINGS &   +=-     ~~
     ~~     --=          \              EMBER BASIN  ==--    ~~
     ~~     --=           \            (110, -200)   ==--    ~~
    ~~     .--=     [10] MIST FALLS        75m        =--    ~~
    ~~     :--=      & GORGE (0, -135)    /           =--:   ~~
    ~~     :--=            ||            /  [11] AMBER ==:   ~~
    ~~     :-- [8] SUNLIT  ||           /    FRUIT     ==:   ~~
    ~~     :--  MEADOW    (===) [4a]   /    TERRACES   --:   ~~
    ~~     :-- (-240,-10) (LAKE) EMERALD   (230, -60)  --:   ~~
    ~~     ::--   32m     (===) (0,-40)       48m      --:   ~~
     ~~     ::--    \      ||                         --:   ~~
     ~~     ::-- [7] BRAMBLE &  [2] ORCHARD  [9] EAST  ::   ~~
     ~~     ::--  MUSHROOM  ||   TERRACE      REED     ::   ~~
     ~~      ::-- RAVINE    ||  (110, 80)    MARSH     ::   ~~
      ~~     ::-- (-140,90) ||    16m       (260, 75)  ::   ~~
      ~~      :: [6] WHISPER||               4m        ::   ~~
      ~~       :: ING WOODS ||===[4b] WOODEN           ::   ~~
       ~~      :: (-210,180)||   BRIDGE & FORD        ::    ~~
        ~~     ::   22m     ||   (15, 130)            ::    ~~
        ~~      ::          ||  [1] SANCTUARY        ::     ~~
         ~~~    [5] TIDEPOOL||    NURSERY (95, 185) ::      ~~
          ~~~    COVE (-180 ||       10m           ::      ~~~
            ~~~   275) 6m   ||     /              ::     ~~~
              ~~~~       ...||..../   [3] SOUTH BAY     ~~~
                 ~~~~~~~~~~~||~~~/   GOLDEN BEACH     ~~~~
                      ~~~~~~||~~~    (90, 310) 2m  ~~~~
                            ~~~~~~~~~~~~~~~~~~~~~~~~
                        SOUTH OCEAN (Z = +450)
```

### 3.2 All 14 Named Island Locations (Exact Coordinates, Details & Gameplay Purpose)

#### 1. The Sanctuary Nursery *(Home Clearing)*
- **Coords / Elev:** `(95, 185)`, `Y ≈ 10 m` (cozy sun-dappled sheltered amphitheater, radius `~42 m`).
- **Look & Feel:** Soft warm clover-and-grass turf, dappled Hearth-Oak shade around the rim, worn dirt footpaths, warm stone accents—inviting the second the game loads!
- **Signature Landmarks:**
  - **The Hearth Pavilion** (open-sided timber-and-thatch rain shelter with a softly crackling **Warm Stone Hearth**, 2 cozy **Woven Nest Beds**, and the glowing **Egg Incubator Cradle**).
  - **The Nursery Toy Ring** (smooth flat play patch with a **Stitched Ball**, **Wooden Bell-Wheel**, and **Toy Drum**).
  - **The Lineage Shrine** (mossy carved stone arch serving as the physical world anchor for the **Kinship Family Tree** & **Breed Promotion**).
  - **Shallow Pebble Brook** branching from the Silver-Run River right along the west edge of the clearing (safe drinking & splashing!).
- **Flora, Food & Fauna:** 3 shade **Hearth-Oaks**, 2 **Berry Bushes**, a **Nursery Fruit Basket / starter Lantern Pear tree**, slow beginner **Dew-Beetles**, **Butterflies**, dusk **Fireflies**. **Strictly zero hazards and zero hostile fauna.**

#### 2. Sunbeam Orchard Terrace
- **Coords / Elev:** `(110, 80)`, `Y ≈ 16 m` (gentle sun-facing grassy terrace just north of the Nursery).
- **Look & Feel:** Warm sunlit fertile loam framed by low dry-stone garden edging and wooden fence posts.
- **Signature Landmarks:** Up to **12 structured Wooden Garden Beds** (for planting Lantern Pears, Sweet-Roots, or Honey-Melons!), a wooden **Rain Barrel / Watering Cistern**, a **Seed Crate**, and a sunny resting bench rock.
- **Flora, Food & Fauna:** Player-tended crops (4 clear growth stages), wildflower pollinator borders, **Sun-Butterflies & Honey-Bees** (harmless pollinators!).
- **Purpose:** Cozy gardening heart of the sanctuary; supplies abundant home-grown food right next to the Nursery.

#### 3. South Bay & Golden Crescent Beach
- **Coords / Elev:** `(90, 310)`, `Y ≈ 0–4 m` (wide sheltered sandy crescent bay south of the Nursery).
- **Look & Feel:** Warm pale-gold dry sand sloping into glossy wet tidal sand and crystal turquoise gentle surf; bleached driftwood logs; palm/coastal cypress framing the headlands.
- **Signature Landmarks:** **Driftwood Balance Log**, **Wooden Pier / Toy Boat Launch** where Silver-Run River meets the bay, sun-warmed flat beach rocks, swaying **Shell Wind-Chimes**.
- **Flora, Food & Fauna:** **Coastal Wind-Cypress**, beach grass, washed-up **Kelp Pods**, scuttling **Tide-Crabs**, gliding **Coastal Gulls**. Deep ocean (`depth > 0.6 m`) has clear foam wave line and salty non-drinkable water.
- **Purpose:** Wide open beach playground, ball rolling, first saltwater vs. freshwater contrast, crab chasing, and postcard views.

#### 4. Emerald Lake (`4a`) & Silver-Run River / Wooden Bridge (`4b`)
- **Coords / Elev:**
  - `4a` **Emerald Lake:** `(0, -40)`, `Y ≈ 18 m` (tranquil crystal-clear freshwater basin fed by Mist Falls!).
  - `4b` **Silver-Run River & Crossing:** Winding gently from `(0, -40)` south through `(15, 130)` down to `(45, 320)`, `Y ≈ 18 m → 0 m`.
- **Look & Feel:** Sparkling animated clear freshwater flowing over colorful smooth pebbles; mossy grass banks; weeping willows dipping fronds into the surface.
- **Signature Landmarks:** A charming low **Arched Timber Footbridge** at `(15, 130)` AND a shallow **Mossy Stepping-Stone Ford** near `(25, 220)` (giving creatures two distinct, unmistakable ways to cross east↔west without swimming!), plus tethered **Floating Leaf-Boats**.
- **Flora, Food & Fauna:** **Weeping River-Willows**, **Silver-Bark Birches**, **Marsh Reeds**, **Pond-Frogs**, **Dragonflies**, shy **River-Otters**, dusk **Fireflies**.
- **Purpose:** Island's freshwater artery, east–west bridge crossing, drinking & rinsing hub, and lush scenic spine.

#### 5. Southwest Tidepool Cove & Sea-Stacks
- **Coords / Elev:** `(-180, 275)`, `Y ≈ 0–12 m`.
- **Look & Feel:** Sheltered rocky cove with three shallow jewel-toned basalt tidepools, wet dark sea-stone, smooth sun-warmed basking slabs, dramatic offshore rock arches.
- **Flora, Food & Fauna:** **Coastal Shrubs**, **Salve-Moss** in shaded sea-spray crevices, abundant **Tide-Crabs**, **Coastal Gulls**.
- **Purpose:** Scenic western coastal foraging cove, protein-rich crab hunting, warm basking rocks, and photography vista.

#### 6. The Whispering Woods & Ancient Mother-Tree
- **Coords / Elev:** `(-210, 180)`, `Y ≈ 22 m` (lush mossy woodland across the river bridge from the Nursery).
- **Look & Feel:** Tall canopy of broadleaf oaks & maples casting warm dappled sunbeams onto soft emerald moss, ferns, and golden leaf litter.
- **Signature Landmarks:** The monumental **Ancient Mother-Tree** at `(-200, 165)`—a giant gnarled oak with a wide, cozy, moss-carpeted **Hollow Root Den** (rain-proof, wind-proof natural communal shelter for 4+ Hearthlings!), mossy **Hollow-Log Tunnel**, and **Hanging Rope Swing**.
- **Flora, Food & Fauna:** **Broadleaf Hearth-Oaks** (dropping **Acorns/Hazelnuts**), **Autumn Maples**, **Ferns**, **Sweet-Root Tufts**, **Berry Bushes**, post-rain **Golden Chantrelles**, **Dew-Beetles**, **Moss-Tortoises**, flitting **Forest Songbirds**.
- **Purpose:** Magical woodland adventure right across the bridge; natural rain shelter, rich foraging, and prime second-sanctuary site.

#### 7. Bramble & Mushroom Ravine
- **Coords / Elev:** `(-140, 90)`, `Y ≈ 18–26 m` (cool shaded hollow tucked between Whispering Woods and Emerald Lake).
- **Look & Feel:** Rich damp humus, thick velvety moss, towering ferns, winding natural corridors of **Dark Thorny Bramble Vines** encircling a sun-shafted **Mushroom Glade**.
- **Flora, Food & Fauna:** Abundant **Golden Chantrelles** (safe savory food), **Salve-Moss Cushions** (soothing healer), AND unmistakable **Purple-Spotted Venom Puff-Shrooms** (distinct bulbous silhouette + drifting pale spore haze + acrid smell!).
- **Hazards:** **Thorny Brambles** (physical detour walls + mild scratch on contact) and **Toxic Puff-Shrooms** (honest taste/smell aversion lesson!).
- **Purpose:** The island's natural "detour & food discernment" garden—high-reward medicinal moss & mushrooms guarded by readable natural obstacles.

#### 8. The Sunlit Meadow & Music-Stone Bluff
- **Coords / Elev:** `(-240, -10)`, `Y ≈ 32 m` (broad open sun-drenched wildflower plateau overlooking the western sea).
- **Look & Feel:** Rolling knee-high swaying grass ablaze with yellow, white, and lavender wildflowers, warm flat sun-stones, wide sky.
- **Signature Landmarks:** **The Singing Stone Circle** (5 flat recessed musical pressure-plate stones that chime a pentatonic scale when stepped on OR weighted with a carried ball/stone!), a breezy **Wind-Chime Arch**, and one grand lone shade tree at the meadow center.
- **Flora, Food & Fauna:** **Meadow Seed-Grass** (dense **Seed-Pods**), **Honey-Melon Vines**, wildflowers, bouncy **Meadow-Hoppers**, **Sun-Butterflies**, grazing **Moss-Tortoises**, **Field Rabbits/Bunnies** (shy fast herbivore!).
- **Purpose:** Joyful open-field running, ball-chasing, hopper-catching, musical curiosity play, and social gathering plateau.

#### 9. East Reed Marsh & Lotus Lagoon
- **Coords / Elev:** `(260, 75)`, `Y ≈ 4 m` (calm emerald freshwater backwater & wetland flat on the east coast).
- **Look & Feel:** Mirror-still shallow pools dotted with giant blooming pink/ivory lotus pads, tall swaying cattails/reeds, glossy mud flats, overhanging willows.
- **Signature Landmarks:** Low weathered **Stepping-Log Causeway** crossing the marsh pools, dense **Reed-Harvest Spit** (carryable nesting stalks).
- **Flora, Food & Fauna:** **Weeping River-Willows**, **Cattails & Reeds**, crisp hydrating **Lotus Bulbs**, **Salve-Moss**, **Pond-Frogs**, **Dragonflies**, **River-Otters**, dusk **Fireflies**. Mud slows walking slightly and muddies paws (prompting cute rinsing/grooming!).
- **Purpose:** Hydration oasis, mud/grooming playground, nesting-reed source, and serene eastern wetland.

#### 10. Mist Falls & Singing Gorge
- **Coords / Elev:** `(0, -135)`, `Y ≈ 25–65 m` (dramatic terraced stone gorge pouring cold mountain snowmelt into Emerald Lake).
- **Look & Feel:** Roaring multi-tier **Waterfall** throwing cool shimmering mist (with an afternoon rainbow!), wet mossy dark basalt cliffs, carved **Mossy Switchback Steps** (guaranteed smooth walkable trail connecting lowlands to the highlands!).
- **Flora, Food & Fauna:** Hanging **Ferns**, **Silver-Bark Birches**, **Salve-Moss**, darting **Dragonflies**, swooping **Cliff Swallows**. One clearly visible **Wild Wasp Hive** tucked under a side overhang off the main path (loud buzz telegraph!).
- **Purpose:** Breathtaking vertical gateway linking the gentle southern valleys to the rugged northern highlands.

#### 11. Amber Fruit Terraces *(East Foothills)*
- **Coords / Elev:** `(230, -60)`, `Y ≈ 48 m` (warm sun-baked stepped hillsides catching full southern/eastern sun).
- **Look & Feel:** Terraced warm golden-ochre earth, dry sunlit stone ledges, aromatic Mediterranean-style warmth.
- **Signature Landmarks:** Ancient sunlit **Stone Fruit Terraces**, scattered dark **Glowing Volcanic Emberstones** (pulsing orange cracks + shimmering heat!) mixed among the richest fruit groves.
- **Flora, Food & Fauna:** **Sun-Fig Trees** (rich ripe figs!), **Wild Citrus / Golden Peach Trees**, **Sunberry Bushes**, **Meadow-Hoppers**, **Sun-Butterflies**, one **Wild Wasp Hive** near an upper fig bough.
- **Purpose:** Warmest, richest wild fruit larder on the island—rewards careful routing around hot emberstones and seeking shade at midday.

#### 12. West Pine Highlands & Windbreak Crags
- **Coords / Elev:** `(-210, -170)`, `Y ≈ 85 m` (crisp wind-swept mountain shoulder).
- **Look & Feel:** Tall dark-green **Highland Pines & Cedars**, fragrant brown pine-needle floor, pale granite boulders, gravelly scree slopes, crisp mountain gusts.
- **Signature Landmarks:** Sheltered **Granite Overhang Alcoves** (true windbreaks blocking cold gusts!), natural mossy rock overlooks.
- **Flora, Food & Fauna:** **Highland Pines** (dropping high-calorie **Pine-Nuts**), hardy **Sweet-Roots**, nimble **Meadow-Hoppers**, and **1–2 territorial Bristle-Boars** patrolling well-marked pine clearings (clear pawing/snorting telegraph before any bump!).
- **Purpose:** Rugged northern wilderness testing cold-shelter seeking, stamina, high-calorie foraging, and territorial wildlife awareness.

#### 13. Geothermal Hot Springs & Volcanic Ember Basin
- **Coords / Elev:** `(110, -200)`, `Y ≈ 75 m` (high volcanic bench tucked below Eagle Crest).
- **Look & Feel:** Striking contrast of crisp alpine chill, pale cream-turquoise travertine terraces, **steaming crystal-blue shallow thermal pools**, and dark obsidian-basalt rims crisscrossed by glowing orange **Volcanic Ember Vents**.
- **Flora, Food & Fauna:** Lush heat-loving **Salve-Moss** ringing the warm pools, hardy pines on the outer rim, rising white steam plumes.
- **Gameplay Mechanics:** Wading/resting in the shallow **Hot Springs** warms chilled Hearthlings AND gently accelerates healing of minor injuries; touching the glowing **Ember Vents** causes immediate burn recoil.
- **Purpose:** Iconic high-altitude healing spa + thermal hazard contrast.

#### 14. Eagle Crest Summit (`14a`) & North Sea-Stack Cliffs (`14b`)
- **Coords / Elev:**
  - `14a` **Eagle Crest Summit:** `(20, -290)`, `Y ≈ 145 m` (organic eroded volcanic peak with snow-dusted lichen shelves—smooth natural skyline, ZERO artificial fins!).
  - `14b` **North Sea-Stack Cliffs:** `(0, -370)`, `Y ≈ 40 m` (dramatic northern cliff overlooking crashing ocean waves & sea stacks).
- **Signature Landmarks:** **The Ancient Celestial Sundial Ring** atop Eagle Crest (weathered carved stone ring casting a real moving sun shadow across the summit flagstones!), panoramic 360° vista of the entire island.
- **Flora, Food & Fauna:** **Alpine Lichen**, rare glowing blue-silver **Alpine Star-Berries** (warming energy burst!), stunted **Wind-Cypress** on lower ledges, soaring **Gulls & Mountain Swallows**.
- **Hazards:** Biting cold alpine wind (encourages descending to the Hot Springs or building a Hearth Lantern outpost) and clearly rimmed cliff edges.
- **Purpose:** Crowning island landmark, rare alpine food source, and breathtaking Photo Camera destination.

---

## 4. Landscape Materials, Visual Richness & Ground Detail Standards

### 4.1 Visual Richness Bar (Never Ship an Empty Green Plane!)
- **Lighting & Sky:** Warm golden directional sun following the real diurnal arc, soft turquoise-to-warm-cream horizon sky gradient, gentle atmospheric distance haze (makes the island feel vast and painterly), soft contact shadows under every creature/object/stone, warm glowing point lights on hearths/lanterns/emberstones at dusk & night.
- **Ground Density:** At creature eye height (`~0.9 m`), the player should NEVER see bare flat texture polygons. Every meadow/woodland/nursery area blends rich ground pigment + micro-normal detail + instanced wind-swaying grass tufts, clover, wildflowers, ferns, pebbles, fallen leaves, and root flares.
- **Single-Pass Terrain Performance:** Keep the efficient single-pass terrain material strategy (heightfield-aligned 3-LOD chunk meshes + catchment-based macro pigment + tiled close micro-detail normal/roughness) so `50 @ 20 FPS` holds easily on RTX 3050.

### 4.2 Complete Ground Surface Catalog (16 Materials)
Each surface carries distinct **albedo/normal**, **footstep audio**, **footprint appearance**, **traction**, and **thermal feel**:
1. **Nursery Clover Turf** (soft warm green, hushed thud, clear prints)
2. **Lush Meadow Grass** (bright sunlit emerald, crisp grass swish)
3. **Wildflower Carpet** (blossom-flecked meadow, drifting pollen motes)
4. **Velvet Forest Moss** (deep cool jade, silent steps, plush resting feel)
5. **Autumn Leaf Litter** (warm ochre/russet under trees, crispy leaf crunch)
6. **Wet Marsh Mud / Silt** (glossy dark brown, squelch foley, `-15%` walk speed, muddies paws)
7. **Dry Golden Sand** (warm beach sand, soft shuffle, crisp prints, warm underfoot)
8. **Wet Tidal Sand** (darker glossy shore band, wet pat, prints fade quickly)
9. **Riverbed Pebbles** (smooth multi-tone stones, splashy gravel crunch)
10. **Worn Dirt Footpath & Flagstones** (clear natural trails linking all 14 locations)
11. **Sun-Warmed Flat Stone** (dark warm slate/granite that holds midday warmth for basking)
12. **Pine-Needle Forest Floor** (rich cinnamon-brown highland ground, soft crisp steps)
13. **Loose Mountain Scree** (pale angular stones on steep ridges, gravel slide, extra climb effort)
14. **Mineral Travertine** (pale turquoise-cream terraced rock around Hot Springs, warm wet sheen)
15. **Alpine Lichen & Frost Dusting** (granite + mint lichen + light snow patches above `115 m`, crunchy cold)
16. **Freshwater vs. Saltwater** (sparkling flowing clear-teal river/lake/springs—safe to drink/wade `depth ≤ 0.55 m`; deeper sapphire ocean with animated white surf foam—salty, impassable past `depth > 0.6 m`).

---

## 5. Complete Botanical Catalog (Trees, Shrubs & Crops)

### 5.1 Trees (9 Distinct Species — All Tall Trees Use `Canopy` Camera-Reveal)
1. **Lantern Pear Tree** *(Nursery, Orchard Terrace, Player Beds)* — Graceful golden-blossomed fruit tree bearing plump glowing amber **Lantern Pears** (soft warm glow at dusk!).
2. **Broadleaf Hearth-Oak** *(Nursery Rim, Whispering Woods, Meadow)* — Wide lush green canopy providing midday cooling shade & rain shelter; drops **Hearth-Acorns / Hazelnuts**.
3. **Autumn Amber Maple** *(Whispering Woods, Foothill Edges)* — Warm russet-gold canopy adding vivid seasonal color contrast to green woods; sheds drifting leaves in breezes.
4. **Silver-Bark Birch** *(Emerald Lake, Silver-Run River, Gorge)* — Slender white-silver trunks with shimmering leaves that visibly telegraph wind direction & speed.
5. **Highland Pine & Cedar** *(West Pine Highlands, Gorge Upper, Hot Springs Rim)* — Tall dark-green tiered conifers acting as true cold-wind breaks; drops calorie-dense **Pine-Nuts**.
6. **Sun-Fig Tree** *(Amber Fruit Terraces)* — Gnarled sun-loving branches bearing plump warm purple-gold **Sun-Figs**.
7. **Golden Peach / Citrus Tree** *(Amber Fruit Terraces)* — Compact fragrant sunny tree bearing juicy **Sun-Peaches**.
8. **Weeping River-Willow** *(Emerald Lake, Silver-Run River, East Reed Marsh)* — Long trailing fronds brushing water; long-distance visual signpost for **safe freshwater**; sheds carryable **Nesting Twigs**.
9. **Coastal Wind-Cypress** *(South Bay, Tidepool Cove, North Cliffs)* — Sculpted breeze-bent trunks framing beaches and marking cliff edges.
- *(Plus the unique monumental **Ancient Mother-Tree** at `(-200, 165)` with its walkable hollow rain-proof root den!)*

### 5.2 Shrubs, Crops & Ground Flora (11 Distinct Types)
1. **Player Garden Bed** — Wooden-edged soil bed supporting **Lantern Pear**, **Sweet-Root**, or **Honey-Melon** (`Seed → Sprout → Bloom → Ripe`, waterable by Hand or Rain).
2. **Sunberry Bush** — Lush green bush dotted with ruby berries; visually empties when picked and regrows.
3. **Sweet-Root Tuft** — Feathery green-and-orange carrot-like tops marking pullable **Sweet-Roots**.
4. **Honey-Melon Vine** — Trailing leafy vines in Sunlit Meadow & Orchard bearing round striped golden **Honey-Melons**.
5. **Meadow Seed-Grass** — Swaying tall golden grain plumes yielding dense **Meadow Seed-Pods**.
6. **Thorny Bramble Thicket** — Dark tangled vines with pale visible thorns; physical detour obstacle + mild scratch on contact.
7. **Salve-Moss Cushion** — Plump glowing sage-mint spongy cushions in shaded damp hollows & around Hot Springs; yields healing **Salve-Moss Sprigs**.
8. **Golden Chantrelle Cluster** — Warm fluted golden-ochre edible mushrooms sprouting in woodland shade (boosted after rain).
9. **Venom Puff-Shroom** — Tall bulbous purple-spotted mushroom emitting subtle pale spore puffs & acrid scent; unmistakably distinct silhouette from Chantrelles; mild toxin if eaten.
10. **Cattails, Marsh Reeds & Lotus Pads** — Tall swaying reeds (carryable nesting material) + floating pink/ivory lotus blooms with crisp edible **Lotus Bulbs**.
11. **Biome Groundcover** — Layered instanced **Meadow Grass**, **Woodland Ferns**, **Clover & Wildflowers**, **Coastal Shrubs**, and **Alpine Lichen**.

---

## 6. Complete Food Catalog (14 Distinct Physical Foods)

Every food is a genuine `alife_world` entity with grounded physical appearance, smell, taste, nutrition, hydration, effect, and spoilage→compost→regrowth lifecycle (**no hidden desirability scores**):

| # | Food | Category | Source / Biomes | Recognizable Silhouette & Scent | Nutritional & Physical Effect | Shelf Life & Carry |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Lantern Pear** | Fruit | Garden Beds & Nursery Tree | Plump glowing golden pear; sweet floral scent. | Nutrition `0.55`, **+Hydration**, mild cozy warmth. | Fresh 2 days → spoils; carryable. |
| 2 | **Sunberry Cluster** | Fruit | Berry Bushes (Nursery, Woods, Foothills) | Bright ruby berry bunch; sweet tart scent. | Nutrition `0.35`, **+Hydration**, light quick snack. | Regrows on bush; spoils 1.5 days; carryable. |
| 3 | **Sun-Fig** | Fruit | Sun-Fig Trees (Amber Terraces) | Plump plum-gold teardrop; rich honey scent. | Nutrition `0.70`, **+Hydration**, rich energy. | Drops naturally; spoils 1.5 days; carryable. |
| 4 | **Golden Peach** | Fruit | Citrus/Peach Trees (Amber Terraces) | Fuzzy rosy-gold round fruit; bright juicy scent. | Nutrition `0.60`, **High Hydration** + refreshing cool. | Spoils 1.5 days; rolls slightly; carryable. |
| 5 | **Honey-Melon** | Fruit | Meadow & Garden Vines | Large striped golden melon (2–3 bites / shareable!). | Nutrition `0.85` (multi-bite!), **High Hydration**. | Heavy carry pose; spoils 2.5 days. |
| 6 | **Sweet-Root** | Root | Woodland, Riverbanks, Garden | Tapered orange carrot-like tuber with green tuft; earthy sweet scent. | Nutrition `0.65`, hearty filling meal. | Long shelf life (4 days); carryable. |
| 7 | **Lotus Bulb** | Root | East Reed Marsh & Lagoon | Crisp ivory segmented aquatic bulb; fresh watery scent. | Nutrition `0.50`, **High Hydration**. | Fresh 2.5 days; carryable. |
| 8 | **Meadow Seed-Pod** | Seed | Sunlit Meadow Seed-Grass | Compact golden-brown cluster; nutty scent. | Nutrition `0.85` (very dense calories), dry. | Lasts 8+ days (ideal to stash/carry!). |
| 9 | **Hearth-Acorn / Pine-Nut** | Nut | Hearth-Oaks & Highland Pines | Glossy chestnut acorn / striped pine-nut; rich nutty scent. | Nutrition `0.80`, dense cold-weather fuel. | Lasts 8+ days; carryable. |
| 10 | **Golden Chantrelle** | Fungus | Whispering Woods & Bramble Ravine | Warm golden fluted trumpet cap; savory woodland scent. | Nutrition `0.50`, safe savory food (blooms after rain!). | Fresh 2 days; carryable. |
| 11 | **Salve-Moss Sprig** | Medicinal | Bramble Ravine, Tidepool Cove, Hot Springs | Soft glowing sage-mint mossy tuft; cool minty-bitter scent. | Nutrition `0.15`, **accelerates healing of minor wounds/burns**. | Fresh 4 days; carryable to hurt peers! |
| 12 | **Alpine Star-Berry** | Rare Fruit | Eagle Crest Summit | Silver-blue star-faceted berry; crisp pine-sweet scent. | Nutrition `0.60`, **warming vigor boost** against cold. | Rare slow regrow; fresh 3 days; carryable. |
| 13 | **Live Edible Critters** *(Dew-Beetle, Meadow-Hopper, Tide-Crab)* | Live Prey | Woods/Nursery, Meadow, Beaches/Cove | Animated moving bugs & crabs; earthy/briny scent. | Nutrition `0.75–0.90` (high protein!), requires live pursuit & grab! | Deterministic fleeing critter AI; carryable once caught. |
| 14 | **Spoiled Food & Venom Puff-Shroom** | Spoiled / Toxic | Aged uneaten food / Bramble Ravine | Shriveled grey-brown rot with buzzing gnats, OR tall purple-spotted cap puffing pale spores; acrid smell. | Nutrition `0.15`, **mild stomach upset/pain** (physically edible—honest negative consequence!). | Eventually composts/vanishes. |

---

## 7. Complete Wildlife & Animal Catalog (12 Non-Hearthling Species)

All wildlife runs on **lightweight deterministic `alife_world` state machines** (zero neural brains, zero access to Hearthling thoughts/weights, bounded per-biome caps for `50 @ 20 FPS`, full save/load persistence):

### A. Edible Mobile Prey Critters *(builds on `autonomous_critters.rs`)*
1. **Dew-Beetle** *(Nursery Rim, Whispering Woods)* — Plump iridescent bronze-jade beetle. Wanders slowly, nibbles fallen crumbs, scuttles away gently (`0.04 m/tick`) when a Hearthling gets close. Easy starter prey.
2. **Meadow-Hopper** *(Sunlit Meadow, Amber Terraces, Pine Highlands)* — Slender springy emerald-gold cricket. Hops in playful arcs with summer chirps; bursts away (`0.08 m/tick`) when startled.
3. **Tide-Crab** *(South Bay, SW Tidepool Cove)* — Bright coral-orange sideways scuttler (`0.06 m/tick`). Patrols wet sand & tidepools; flees toward rocks/surf when approached.

### B. Ambient Biome Indicators & Sky/Water Life *(Non-Blocking Living World)*
4. **Sun-Butterfly & Lantern-Moth** *(Nursery, Orchard, Meadow, Terraces)* — Flutters over blooming flowers & ripe fruit trees; visually marks fertile blooming plants.
5. **Pond-Frog** *(Emerald Lake, Silver-Run River, East Marsh)* — Sits on stones & lily pads, croaks gently at dusk, plops into water with splash ripples if approached. Marks freshwater.
6. **Reed-Dragonfly** *(River, Lake, Marsh, Gorge)* — Shimmering turquoise darting flier hovering over clear freshwater.
7. **Forest Songbird & Coastal Gull / Mountain Swallow** *(Woods canopy, Beaches, North Cliffs, Summit)* — Flitting canopy birds & soaring coastal gliders; swoop lower 60 s before rain (organic weather sign!).
8. **Dusk Fireflies** *(Nursery, Lake, River, Mother-Tree — dusk/night only)* — Warm drifting golden sparks lighting meadows at night.

### C. Neutral Interactive Neighbors *(Enrichment, Non-Edible, Harmless)*
9. **Moss-Tortoise** *(Whispering Woods, Sunlit Meadow)* — Gentle slow mossy-shelled tortoise grazing fallen berries. Tucks into its smooth dome shell for 10 seconds if startled (becoming a temporary smooth round obstacle!).
10. **River-Otter** *(Emerald Lake, Silver-Run River, East Marsh)* — Sleek playful swimmer; dives with a splash when approached and occasionally leaves a smooth river pebble or nesting reed on the bank.
11. **Meadow Bunny** *(Sunlit Meadow, Woodland Edge)* — Shy fluffy wild rabbit that nibbles clover and bounds swiftly into thickets when approached—adds joyful wildlife life without being aggressive.

### D. Mild Outer-Biome Territorial Hazards *(NEVER in Nursery or Orchard!)*
12. **Bristle-Boar** *(West Pine Highlands — max 2 on island)* & **Wild Wasp Hive** *(Mist Falls side-ledge & upper Amber Terraces — max 2 on island)*:
    - **Fair, Unmistakable Telegraphing:** Never ambushes invisibly and never kills in one hit.
      - *Bristle-Boar:* Patrols its pine clearing; at `6 m` stops, lowers tusks, puffs bristles, paws dirt, and snorts loudly for `2.5 s` before giving a single knockback bump (`mild pain`) if ignored. Never leaves its territory.
      - *Wild Wasp Hive:* Clearly visible hanging comb surrounded by buzzing golden specks (`3.5 m` warning buzz; loud sharp buzz at `2.5 m`; mild sting if lingering inside `1.8 m`).

---

## 8. Interactive Objects, Toys, Tools & Sanctuary Structures (16 Persisted Items)

Every item below looks **natural, warm, and tactile** (zero plastic sci-fi rings or fried-egg stones) and persists cleanly in `WorldSaveState`:

### Joyful Toys & Curiosity Objects
1. **Stitched Leather/Woven Ball** *(Mobile Rolling Toy)* — Classic colorful hand-stitched ball; bounces, rolls downhill, floats on shallow water, flickable by the Hand (`J` or drag-release!).
2. **Wooden Bell-Wheel** *(Mobile Musical Toy)* — Carved timber hoop with a warm brass bell inside; chimes softly as it rolls across grass or sand.
3. **Woven Plush Doll** *(Mobile Comfort Toy)* — Soft little knitted/woven buddy Hearthlings can carry around, bat playfully, or curl up next to when sleeping!
4. **Hollow-Log Toy Drum** *(Fixed Activity Toy)* — Small carved nursery drum on low wooden legs; emits warm resonant drumbeats + subtle sound rings when tapped by a Hearthling or the Hand.
5. **Hanging Wind-Chime Arch** *(Fixed Sanctuary Prop)* — Wooden arch with bamboo/bronze chimes; sways in breeze and sings cheerfully when walked under or batted.
6. **Hanging Rope Swing** *(Fixed Woodland Prop)* — Suspended from a low bough near the Nursery & Ancient Mother-Tree; swings gently when bumped or nudged.
7. **Floating Leaf / Bark Boat** *(Water Toy)* — Small curved bark boat that drifts down Silver-Run River from Emerald Lake to South Bay where Hearthlings can chase or bat it ashore.
8. **Singing Stepping-Stone Circle** *(Causal Puzzle Prop — Sunlit Meadow & Orchard)* — 5 recessed mossy stone plates that chime musical notes when stepped on OR weighted with a carried ball/stone!

### Care, Shelter, Gardening & World Tools
9. **Woven Nest Bed** *(Placeable Soft Bed, up to 10)* — Thick cozy woven-reed and moss cushion; visibly compresses when a Hearthling curls inside; boosts sleep restfulness and warmth.
10. **Hearth & Camp Lantern** *(Placeable Warmth Beacon, up to 10)* — Warm forged-iron & amber-glass lantern on a low timber post; lights automatically at dusk and creates a `6 m` warm dry microclimate.
11. **Carved Stone Dew-Bowl** *(Placeable Water Basin, up to 10)* — Shallow mossy basin that fills automatically during rain or via the Hand watering can; brings freshwater to dry foothills/highlands.
12. **Egg Incubator Hearth** *(Nursery Pavilion Anchor)* — Warm lined stone cradle keeping Hearthling eggs cozy, dry, and safe until hatching.
13. **Garden Bed & Hand Watering Can / Seed Pouch** *(Up to 16 beds island-wide)* — Plant **Lantern Pears**, **Sweet-Roots**, or **Honey-Melons** on valid soil (`U`), water once to accelerate growth, and physically pick ripe produce straight into the world or Hand.
14. **Glowing Volcanic Emberstone** *(Thermal Hazard — Outer Biomes)* — Dark volcanic basalt cracked with pulsing orange-red embers, rising heat shimmer, and faint smoke. Small loose ones can be lifted by the Hand to clear walkways (brief sizzling-finger recoil!).
15. **Trail Cairn / Wooden Signpost** *(Player Navigation Markers)* — Placeable mossy stacked-stone cairns so players can mark favorite groves, crossings, or outposts.
16. **Lineage Shrine & Memorial Blossom Stones** — Mossy carved Nursery arch opening the **Kinship Family Tree (`Y`)** & **Breed Promotion** ritual; individual quiet flowering stones marking where elders passed.

---

## 9. Frontend UX, Controls, Map, Audio, Performance & Accessibility

### 9.1 Warm, Clean, Human-Readable UI (End the Cryptic Icon Guessing!)
- **Visual Style:** Warm cream-parchment cards, soft dark-walnut ink, rounded timber borders, sunlit sage/amber accents—cohesive with a cozy natural biosphere.
- **Viewport Clarity:** Keep **>88% of the screen pure unobstructed world** during normal play!
- **Clear Micro-Labels & Hover Tooltips:** Every button and meter uses a crisp icon **plus a clear 1–2 word tooltip on hover** (and crisp 1-word labels inside panels/menus/map legend). Zero paragraphs of tutorial prose, zero cryptic hieroglyphics!

### 9.2 HUD Layout
- **Bottom Center — Slim Care & Tool Bar (Collapsible):**
  - Compact row of clear icon buttons (with hotkey badge + hover label):
    - `Hand / Grab` (default), `Pet (C)`, `Feed / Basket (E)`, `Ball / Toy (J)`, `Praise (K)`, `Scold (V)`, `Tap (B)`, `Talk (Enter)`, `Plant / Water (U)`.
  - Clicking `Feed` lets you pick from Nursery Basket staples (`Pear`, `Root`, `Seed`) or grab directly from trees/beds in the world!
- **Bottom Left — Compact Selected Creature Card (ONLY visible when a creature is selected):**
  - Live portrait medallion + **Name** (click or `F2` to edit) + **Life Stage** (`Baby` / `Child` / `Adult` / `Elder`) & **Age**.
  - **6 clean, colorblind-safe labeled mini-bars** (icon + clear bar + 1-word tooltip): **Hunger, Thirst, Energy, Warmth, Health, Mood**. Unmeasured values honestly display `—`.
  - Quick icons: `Follow (F)`, `Talk (Enter)`, `Family Tree (Y)`, `Prev/Next Creature (Tab)`.
- **Top Right — Minimal Sanctuary Strip:**
  - Time & Weather pill (`Day 3`, Sun/Moon dial, Weather icon, Pause `Space`, `1x`, `2x`, `4x`)
  - `Map (M)` · `Family (Y)` · `Garden (F6)` · `Camera (F5)` · `Menu (Esc)`
- **Top Left — Gentle Urgent Alert Pill (Hidden unless needed!):**
  - Only appears if a creature is urgently hungry, freezing, hurt, or an egg is hatching—shows that creature's tiny portrait + need icon; clicking (or pressing `N`) glides smoothly straight to them!

### 9.3 The Interactive Illustrated Island Map (`M`)
- Opens a full, gorgeous **hand-illustrated parchment topographic map** of the `900 m × 900 m` island showing:
  - Elevation contours, beaches, Emerald Lake, Silver-Run River, Wooden Bridge, trails, and all **14 named location labels**.
  - Live pins for every **Hearthling** (with tiny portrait + gentle pulse if urgent), **Eggs**, **Garden Beds** (showing ripe glow!), **Placed Shelters/Lanterns**, and **Memorial Stones**.
  - Filter toggles (Creatures / Gardens / Landmarks / Shelters).
  - **Click anywhere on the map** to smoothly glide the camera there; **click any Hearthling pin** to select and frame them!

### 9.4 Camera, Speech Bubbles & Cozy Audio
- **Camera:** Smooth damped `WASD`/edge/middle-drag pan, `Q/E` or right-drag empty ground orbit, scroll zoom from intimate `2 m` nose-to-Hand portrait up to `280 m` scenic island overview (always clamped smoothly above terrain & water). Selecting a creature frames a flattering three-quarter portrait preserving entry azimuth; `F` toggles soft follow.
- **Spatial Speech Bubbles:** Warm cream rounded bubbles anchored above the speaking Hearthling (or Hand), displaying **raw creature tokens** cleanly + optional compact muted human gloss toggle underneath (never fabricating creature thought). Speaking emits a **soft expanding acoustic ring on the ground** showing true audible hearing distance!
- **Spatial Audio Landscape:**
  - Layered seamless biome ambience (nursery breeze & distant chimes, babbling river, crashing ocean surf, woodland birds, roaring Mist Falls, gusting pine ridge, night frogs & crickets).
  - Procedural soft musical creature vocalizations pitched gently by age/size.
  - Surface-matched footsteps across all 16 materials, food crunches, water lapping, rolling bells/drums, soft rain patter, cozy hearth crackle, parchment map/album page rustle, and mechanical camera shutter click.

### 9.5 Performance (`50 Creatures @ 20 FPS`) & Accessibility
- **Performance Target (`i7-3770K` / `32 GB` / `RTX 3050 8 GB` @ `1080p`):**
  - Distance-based Hearthling mesh LOD (`LOD0` full rig `< 25 m`, `LOD1` simplified `< 85 m`, `LOD2` clean silhouette `> 85 m`).
  - GPU-instanced grass/flowers/ferns with smooth distance fade; bounded particle & critter budgets; single-pass terrain chunk streaming; honest `Unavailable` notice on missing GPU (never fake CPU fallback).
- **Accessibility:**
  - Complete AccessKit labels & roles on every button, meter, map pin, and menu control.
  - 100% keyboard-navigable overlays (Menu, Map, Kinship Tree, Garden Survey, Photo Album, Speech Composer).
  - Colorblind-safe shapes/silhouettes + particle cues on all foods/hazards, high-contrast outlines toggle, optional off-screen call captions, reduced camera motion toggle.

---

## 10. Phased Implementation & Visual Quality Checklist for Astra

Build in order. Every phase must pass `scripts/check.ps1`, `scripts/check_core_boundaries.ps1`, save/load round-trip tests, **and** a live rendered visual inspection (no bare green planes, no cryptic UI, no floating props).

### Phase 1 — Sculpt `island-v2.bin` & Complete 14-Zone Natural World
- [ ] Replace `island-v1.bin` with handcrafted organic `900 m × 900 m` `island-v2.bin` (crescent south bay, central Emerald Lake, winding Silver-Run River, natural foothills, eroded Eagle Crest peak—ZERO knife-cut trenches or `abs(sin)` fins) and bake matching single-pass 3-LOD terrain + geology maps.
- [ ] Author all **14 `TerrainZone` regions** with microclimate properties (warmth, wind exposure, humidity, freshwater vs. saltwater tagging) and walkable footpaths, Wooden Bridge, Stepping-Stone Ford, and Gorge Switchbacks.
- [ ] Build/replace natural art assets: **9 tree species** (incl. Ancient Mother-Tree hollow den), **11 flora/crop types**, mossy boulders, wooden bridges, Hearth Pavilion, Lineage Shrine, and **dense instanced ground cover** across all 16 ground materials (retiring fried-egg `ceramic-waystone`, shark-fin `waykeeper`, and dull `emberstone`).

### Phase 2 — Full Food Catalog, Bodily-Need World Interface & Tactile Props
- [ ] Implement all **14 physical foods** with natural recognizable meshes, grounded sensory properties, spoilage→compost→regrowth cycles, and multi-bite Honey-Melon support.
- [ ] Wire freshwater drinking spots (river, lake, rain puddles, Dew-Bowls) vs. saltwater recoil, Hot Springs warmth/healing pools, and shelter/shade/windbreak microclimates.
- [ ] Build all **16 persisted interactive objects** (Stitched Ball, Bell-Wheel, Woven Doll, Toy Drum, Wind-Chime Arch, Rope Swing, Floating Leaf-Boat, Singing Stepping-Stones, Woven Nest Bed, Hearth/Camp Lantern, Dew-Bowl, Egg Incubator Hearth, Garden Beds, Glowing Volcanic Emberstones, Trail Cairns, Lineage Shrine / Memorial Stones).

### Phase 3 — Diurnal Cycle, Weather & 12-Species Living Ecosystem
- [ ] Implement the 16-minute **Day/Night cycle** (dynamic sun/moon lighting, golden hour, auto-lit lanterns & dusk fireflies, night cooling) and **4 save-persisted weather states** (Clear, Breeze, Soft Rain auto-watering gardens + wetting coats + post-rain mushrooms, Valley Mist).
- [ ] Implement all **12 deterministic wildlife species** (`Dew-Beetle`, `Meadow-Hopper`, `Tide-Crab`, `Butterflies/Moths`, `Pond-Frog`, `Dragonfly`, `Songbirds/Gulls`, `Fireflies`, `Moss-Tortoise`, `River-Otter`, `Meadow Bunny`, and outer-biome-only telegraphed `Bristle-Boar` & `Wild Wasp Hive`) with zone caps and save/load continuity.

### Phase 4 — Warm Human-Readable UI, Direct Hand, Illustrated Map & Lifecycle Polish
- [ ] Replace the cryptic dark-teal wordless HUD with the **warm parchment/wood UI** (slim bottom Care/Tool bar with hover tooltips, compact collapsible Selected Creature Card with 6 clear labeled meters, subtle Top-Left Urgent Pill, Top-Right Time/Weather/Instruments strip, and upgraded World Slot Shelf & New World setup).
- [ ] Polish **Direct Tactile Hand** (click-hold-carry/roll loose objects, pick ripe fruit straight from trees/beds, gentle creature scooping, stroke-to-pet, clear green/red ground placement ring, spatial speech audible radius ring).
- [ ] Build the **Illustrated Island Map (`M`)** with all 14 zones, live creature/egg/garden/shelter pins, filters, and click-to-glide navigation.
- [ ] Polish Hearthling bodily-state animations & life-stage visuals (hunger/thirst/sleep/shiver/pant/wet-shake/mud-paws/limp, Egg rocking/hatching, Baby→Elder proportions & silvering, Memorial Blossom Stones, and in-world **Breed Promotion** via Kinship Family Tree `Y`).

### Phase 5 — Cozy Spatial Audio, `50 @ 20 FPS` Performance & Accessibility Hardening
- [ ] Add layered spatial biome ambience, procedural age-pitched creature vocalizations, and surface-matched foley across all 16 ground materials.
- [ ] Implement distance-based Hearthling `LOD0/1/2` and tune foliage/particle culling; measure and verify **50 creatures @ 20 FPS** on `i7-3770K` / `RTX 3050 8 GB` @ `1080p`.
- [ ] Verify full AccessKit labels, keyboard-only navigation on all panels/map/album, colorblind silhouette/particle readability, and full multi-generation autonomous playtest + atomic save/load soak.
