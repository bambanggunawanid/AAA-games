# Duskline, chapter two: characters, gear, crowds and the aliens

Adds to `docs/CONTRACTS.md`, which stays valid (world frame, model rules, working rules of section 9). Shared data and types are already in
the code and are the contract: `src/game/roster.ts`, `src/net/types.ts`, `src/game/types.ts`, `src/ui/types.ts`, `src/audio/types.ts`.
**Do not change those files**; if something in them cannot work, say so in your report.

Style: a playful, good looking downhill game in low golden sun. Cartoon fighting, no blood. Alien things glow violet, cyan and green against the
gold of the coast; human gear looks bolted together in a garage. Names, shapes and emblems are our own: nothing that recalls a real brand, film or game.

## 1. The game in short

* **Characters** (`CHARACTERS`): six humans, two aliens; each with stats, one skill and an own look. Aliens ride hoverboards only and can be chosen once the aliens were beaten.
* **Gear**: 0 longboard, 1 wheel shoes, 2 jet board, 3 hoverboard. Every human may take 0, 1 or 2.
* **Energy** 0..1 fills with style points (close passes, slides, drafts, overtakes, air) and energy crates. At 1 the skill can be used and energy drops to 0.
* **Shove**: elbow whoever rides beside. Two good shoves make the next ones stronger (hip check), a crash takes that away.
* **Race** (mode 0): as before. With `skills` on there are skills, shoves and energy crates; with `rockets` on also rocket crates (needs the unlock on the host's side).
* **Against the aliens** (mode 1): the `bots` are aliens on hoverboards with 3 hit points. Rocket and drone crates lie on the road, the launcher is unlocked here from the
  first crate. Aliens shoot slow, visible plasma that can be dodged; over two stretches of road the mothership burns marked spots. The humans win if one of them reaches the beach before the first alien
  or if every alien is blown off the road; otherwise the aliens win. A win unlocks rockets for normal races and both aliens as characters. Players who ride as an alien fight for the aliens.
* **Online** all of it works the same: everything about aliens, crates, plasma and the mothership is a pure function of race seed, race clock, the list `order` of riders and the list `knocks`.

Keys: E or K skill, Q or J shove, X or L rocket. Gamepad: B skill, X shove, LB rocket. Touch: three round buttons.

## 2. Models

Same rules as `docs/CONTRACTS.md` 5 (glTF, Y up, front +Z, `_LOD0..`, `dk_shader`, `dk_tint` with base colour alpha as mask). New `dk_shader` values:

* `glow`: unlit light source; base colour texture or factor is its colour, custom property `dk_glow` its strength (1 = as bright as sunlit paper, usual 4 to 12).
* `crowd`: cloth-like people that the vertex shader makes cheer. COLOR_0: **R** weight of the right arm (0 at the shoulder and everywhere else, 1 from the elbow on), **G** the same for the
  left arm, **B** ambient occlusion, **A** 1. Arms turn about the shoulders at `(-0.19, 1.42, 0)` right and `(0.19, 1.42, 0)` left (person faces +Z, 1.75 m tall), so model the arms half raised.

Textures: base WebP, normal JPEG, ORM JPEG, but keep them small: only a character's top is 2048, everything else on a character 1024 or less; props 1024 or less, one atlas per file where possible.

| file | nodes | notes, triangles LOD0 / LOD1 / LOD2 |
|---|---|---|
| `rider_c.glb` Big Otto, `rider_d.glb` Pip, `rider_e.glb` Vance, `rider_f.glb` Nova | `<file>_LOD0..2`, armature `rig` | same skeleton, bone names and rest pose rules as rider_a (`art/blender/rider.py`), material names `skin, shirt, pants, shoes, helmet, hair, gloves, glasses` (tint by name). 40k / 12k / 3.5k, under 6 MB each |
| `alien_a.glb` Zix, `alien_b.glb` Brugg | `<file>_LOD0..2`, armature `rig` | same bone names (missing fingers simply absent), materials `skin, shirt` (suit), `pants, shoes, helmet` (collar, crest, armour), `eyes` (glow). 35k / 10k / 3k, under 5 MB each |
| `hover.glb` | `hover_a_LOD0..1`, `hover_b_LOD0..1`, empties `glow_f`, `glow_r` | hoverboards of Zix and Brugg, about 1.05 x 0.34 m. Origin on the ground below the middle, deck top at y = 0.34, underside at about 0.22. `glow` strips and emitters. 9k / 1.5k |
| `ufo.glb` | `ufo_LOD0..1`, `ufo_ring_LOD0..1` | mothership 26 m across, origin at the middle of its underside, ring turns about Y, beam emitter in the middle below. 25k / 5k |
| `gear.glb` | `skate_l`, `skate_r`, `jetboard`, `launcher`, `rocket`, `drone`, `drone_rotor`, `crate_rocket`, `crate_drone`, `crate_energy`, each `_LOD0..1` | see 3 |
| `event.glb` | `balloon_a..d`, `plane`, `propeller`, `banner`, `barrier`, `flag_a`, `flag_b`, `bleachers`, `podium`, `tent`, `speakers`, `bunting`, each `_LOD0..1` | see 4 |
| `crowd.glb` | `fan_a..h_LOD0..2` | eight people of every kind, `crowd` shader, one 2048 atlas. 2.4k / 700 / 180 |
| `rider_anim.glb` | the old 11 clips and those of section 5 | skeleton `rig` |

## 3. Gear

* `skate_l`, `skate_r` (mirror images): wheel frames strapped **under the rider's own shoe** (heel cup, two straps with buckles, metal frame, four 76 mm wheels in line). Model frame = rest pose:
  origin on the sole plane exactly below the ankle joint, +Z to the toes, sole at y = 0, wheels touch the road at **y = -0.095**. The shoe reaches from z = -0.08 to 0.21 and is 0.11 wide (check against rider_a and rider_d).
* `jetboard`: replaces the node `deck` of `board.glb` in the same frame (origin on the ground between the wheels, deck top at 0.118; trucks and wheels are still drawn from `board.glb`): a longboard deck with two
  jet pods behind the rear foot, fuel tank, hoses, a scorched tail. Empties `jet_l`, `jet_r` at the nozzle mouths (about x = +-0.075, y = 0.13, z = -0.55; flames go to -Z).
* `launcher`: shoulder tube 0.95 m long, garage-built (pipe, wing nuts, foam pad, a sight), origin at the grip of the right hand, barrel along +Z, empty `muzzle` at the front opening. Front grip for the left hand 0.30 m ahead of the origin.
* `rocket`: 0.46 m long, 0.08 m thick, origin in the middle, nose +Z, a little hand painted. `drone`: quadcopter 0.55 m across with a small cannon below, origin in the middle, front +Z, empties `rotor_0..3`; `drone_rotor`: one rotor, origin at its hub.
* `crate_*`: floating pickups 0.75 m across, readable from 80 m at speed: a wooden or metal case with a big emblem on four sides (rocket orange, drone cyan, energy yellow) and a `glow` rim. Origin in the middle.

## 4. The event beside the road

* `balloon_a..d`: hot air balloons 22 m tall, envelope 17 m wide, wicker basket, four very different paint jobs in the game's colours. Origin at the floor of the basket, empty `burner` at the flame. 6k / 1k.
* `plane`: a small one-engine propeller plane, 9.5 m span, origin at the centre of mass, nose +Z, empty `prop` where `propeller` sits and `tow` at the tail. `propeller`: spins about Z. `banner`: cloth 14 x 1.7 m towed behind,
  origin in the middle of its front edge, runs to -Z, both sides printed "DUSKLINE COAST RACE" (readable from both sides), COLOR_0.R = wave weight (0 at the front edge .. 1 at the end), shader `foliage`-free `standard`.
* `barrier`: crowd barrier 2.2 m along X, 1.1 m high, printed cover on the road side (+Z). `flag_a`, `flag_b`: feather flags 4 m, COLOR_0.R flutter, shader `cloth`. `bunting`: 10 m of pennants along X between two 3 m poles.
* `bleachers`: 8 m along X, front +Z, five rows; the floor of row k (0..4) is at y = 0.35 + 0.38 k and reaches from z = -0.20 - 0.75 k back 0.75 m. `podium` with 1, 2, 3; `tent` 3 x 3 m with a printed roof; `speakers`: a stack 2.4 m tall.

**Placement** (`art/world/crowd.py` writes `public/assets/world/crowd.json`): the format of `instances.json` plus `"clusters": [{ "s", "x", "y", "z", "n" }]` for sound. About 420 fans and everything of
`barrier, flag_*, bunting, bleachers, podium, tent, speakers`. The crowd: thickest at the finish (both sides from s = 4170 to 4330 with bleachers, podium in the parking lot), start (s = 0 to 60), the hairpins, the overlook, both ends of the bridge,
Cypress Point, and small groups elsewhere. Barriers stand at least 2.6 m outside the asphalt edge or behind the guard rail; people behind them or at least 4.5 m outside; nobody on the road, in the air, in a rock,
in a tree or on a slope steeper than 30 degrees; all face the road, slightly up it. Heights from the terrain, never sunk or floating more than 3 cm.

## 5. Clips to add to `rider_anim.glb` (`art/blender/rider_poses.py`), 30 fps

Board clips keep their frame (soles at y = 0 = deck top). On wheel shoes the soles are also at y = 0, **the road is at y = -0.095**, feet about 0.22 m apart and pointing to +Z.

* Wheel shoes: `sk_glide` (loop 2 s), `sk_stride` (loop 1.0 s, both legs push in turn, arms swing, left foot pushes from phase 0.05 to 0.45, right from 0.55 to 0.95), `sk_tuck` (loop 1 s, low, one hand behind the back, one in front),
  `sk_carve_l`, `sk_carve_r` (loop 1 s, inside foot ahead), `sk_stop_l`, `sk_stop_r` (hockey stop, both feet turned 80 degrees to the left / right of travel, hips low, chest stays forward), `sk_brake` (upright, arms wide, one heel dug in), `sk_idle` (loop 3 s).
* Hoverboard (soles on the deck, y = 0): `hv_cruise` (loop 2 s, sideways, loose and gliding, arms low and wide), `hv_tuck` (loop 1 s, crouched, one hand on the nose), `hv_drift` (loop 1 s, leaning back against the turn).
* Whole body, on any gear: `leap` (loop 1 s, knees pulled up, one hand down at the board, the other up), `struck` (loop 0.8 s, arms flailing, off balance), `stomp` (0.7 s: up, then slam down with a fist on the deck).
* Upper body only (spine_02 and up; the engine takes nothing else from them): `aim` (loop 1 s, launcher on the right shoulder, barrel exactly along +Z of the model frame **although the board stance is sideways**, right hand at the grip, left hand 0.30 m ahead),
  `fire` (0.45 s recoil from `aim`), `shove_l`, `shove_r` (0.45 s, quick elbow and shoulder to the rider's left / right of travel), `cast` (0.7 s, hand thrown forward, fingers spread), `signal` (0.6 s, two fingers up, then pointing ahead).
* `style_0` .. `style_7` (loop 3 s): how each character stands on the character screen and after the finish, on the ground beside the board like `idle`: Dax easy, thumbs in the pockets; Mika braid thrown back, hand on hip; Otto arms crossed, rocking;
  Pip bouncing on the toes, waving; Vance helmet high, slow nod, hands on hips; Nova salute; Zix head tilting, fingers tapping; Brugg beating the chest, slow.

## 6. Physics of the gear and stats (src/game)

Rider 3/3/3/3 on a longboard feels and times exactly as before chapter two (existing tests keep passing). Per point away from 3: speed 2.5 % drag, grip 2.5 % grip, push 10 % stride, balance 14 % on wobble and on what shoves do.

* **Wheel shoes**: strides up to 11 m/s with `tuck` held (0.62 s a stride, stronger), quicker lean, grip x 1.04; no board slide: `slide` is a hockey stop that brakes harder and turns less, no glove, no smoke of long slides but the same slide points for a clean stop; tuck drag 0.31, wobble from 23 m/s. `crouch` drives the tuck.
* **Jet board**: `tuck` above 6 m/s burns fuel: +2.6 m/s2 for 2.5 s from full, refills in 7 s while not burning; heavier in the lean, grip x 0.96. Flag `Jet` while burning.
* **Hoverboard**: no rolling drag, gravel and grass cost nothing and never throw anybody off, cracks are not felt; grip x 0.86 everywhere, `slide` is a wide drift that brakes less; floats, so no close look at the wheels is needed. Rails, rocks, trees, cars stop it like everybody.
* Speeds stay in the known range (top about 28 to 31 m/s); no gear is best everywhere. A decent driver finishes within 6 % on each gear.
