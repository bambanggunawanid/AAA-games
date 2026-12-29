# Duskline: technical contracts

Duskline is a downhill longboard race on a coast road in low evening sun, played in the browser with friends.
Renderer: raw WebGPU (no engine), TypeScript, Vite. Assets: Blender 5.3 scripts. This file is what every part builds against.
If something here is impossible, change your own part to fit and say so in your report. Do not change this file.

## 1. World frame

* Right-handed, **Y up, metres**. `+x` east, `-x` west (the sea), `+z` south, `-z` north. Sea level `y = 0`.
* Near world: square `[-2048, 2048]` in x and z. Far world: square `[-16384, 16384]`, same centre.
* Direction **to the sun** (constant): `SUN` in `src/engine/evening.ts`, elevation 5.5 degrees, over the sea (west, a little south: x -0.951, z 0.309 of its level part). The moon stands there at night.
  After a change of the height run `art/world/evening.py`: `sunvis.png` and the shade in `light.png` are baked for it.
* Moving along unit tangent `t`, **right = t x up**. Lateral offset `d > 0` is to the rider's right.
* Traffic drives on the right (US): riders use `d > 0`, oncoming cars use `d < 0`.

## 2. Track: `public/assets/world/track.json`

```jsonc
{
  "version": 1,
  "step": 1,                 // metres between samples along the road, arc length
  "count": 4460,             // samples; s = index * step
  "start": 30, "finish": 4290,
  "sections": [{ "name": "The Oaks", "s0": 60, "s1": 420 }],
  "cols": {                  // one array per column, `count` long
    "x": [], "y": [], "z": [],   // centre line on the asphalt surface, 3 decimals
    "hwl": [], "hwr": [],        // asphalt half width left / right of the centre line, metres (about 3.9)
    "bank": [],                  // radians, positive = right edge LOWER than the left edge
    "line": [],                  // racing line offset d, metres
    "vmax": [],                  // fastest speed (m/s) that holds this bend without sliding, capped at 34
    "flags": []                  // bit field, see below
  },
  "bridge": { "s0": 0, "s1": 0, "x": 0, "y": 0, "z": 0, "yaw": 0, "pitch": 0 }  // start of deck, see 5.
}
```

Flags: `1` guard rail left, `2` guard rail right, `4` bridge, `8` rock cut left, `16` rock cut right, `32` tree canopy,
`64` sea drop left, `128` sea drop right, `256` hairpin.

Yaw everywhere: rotation about +Y, `forward = (sin(yaw), 0, cos(yaw))` for a model whose front is `+Z`.

### Road corridor (the engine meshes it from the track, so terrain must agree with it)

`hw` is the asphalt half width on that side; surface height at lateral offset d is `y - d * tan(bank)`.

| zone | |d| | who draws it | height map must hold |
|---|---|---|---|
| asphalt | 0 .. hw | road mesh | road plane minus 0.35 m (hidden under the mesh) |
| shoulder | hw .. hw+2.2 | road mesh (gravel, falls 5%) | shoulder plane minus 0.35 m |
| blend | hw+2.2 .. hw+6 | road mesh eases onto the terrain | natural ground meeting the shoulder edge, bumps under 0.15 m |
| slope | beyond hw+6 | terrain, rocks, plants | cut bank (up to 65 degrees) or fill slope (up to 38 degrees) |

On `bridge` samples there is no shoulder or blend zone: the ground falls away below the deck.
Centre lines of neighbouring passes stay at least 34 m apart.

## 3. Terrain rasters (`public/assets/world/`)

Texel (i, j) of an N x N raster covers `x = -half + (i + 0.5) * size / N`, `z = -half + (j + 0.5) * size / N`; row 0 is north (`-z`).

| file | format | contents |
|---|---|---|
| `height.png` | 2048 x 2048, **16-bit grey** | near world, 2 m per texel, `h = v / 65535 * (max - min) + min` from `world.json` |
| `far_height.png` | 1024 x 1024, 16-bit grey | far world, 32 m per texel, must join the near map without a step |
| `sunvis.png` | 2048 x 2048, 8-bit grey | baked sun visibility of the terrain itself, soft edges |
| `control.png` | 1024 x 1024 RGBA | R grass density/height, G scrub, B bare dirt, A exposed rock |
| `light.png` | 1024 x 1024 RGBA | R sky visibility, G tree shadow/occlusion, B sand (beach), A green tint (creeks, shaded slopes) |
| `shade-sun.bin`, `shade-moon.bin` | pages, see `src/engine/shade.ts` | share of the light that reaches the ground past hills and everything that stands still, 6 cm a texel beside the road and coarser farther out, and the light in the air above it at seven heights. Only the light way reads them, and does without. Made by `tools/bake-shade.mjs`: **run it again when the land, the instances, a tree, a house or the height of the sun changes** |
| `world.json` | | `{ "near": {"min","max"}, "far": {"min","max"}, "seaLevel": 0, "coast": [[x,z],...], "landmarks": [...] }` |
| `sight.png` | 1024 wide, 8-bit grey, no picture of anything | which things, land, road, grass and sea can be seen from where on the road (`src/engine/sight.ts`), made by `tools/bake-sight.mjs`: **run it again when heights, road, things or the shape of a model change**; `--check` says whether it fits. Without the file, or with one for other things, everything is drawn |

## 4. Instances: `public/assets/world/instances.json`

```jsonc
{ "types": ["oak_a", "..."], "count": 0,
  "pos": [],    // x, y, z in centimetres, integers, 3 per instance
  "quat": [],   // x, y, z, w times 32767, integers, 4 per instance
  "scale": [],  // times 1000
  "type": [],   // index into types
  "tint": [] }  // 0xRRGGBB, multiplies the base colour, 0xffffff = unchanged
```

Grass is **not** in here: the engine scatters it from `control.png`. Sort instances by type.

## 5. Models: `public/assets/models/*.glb`

glTF 2.0 binary, Y up, metres, front faces **+Z**, up **+Y** (Blender: front faces -Y; use `art/lib/dk.py`, it exports correctly).
Every render mesh is a node named `<asset>_LOD<n>`, LOD0 finest. Plain LOD meshes have identity transforms.
Origin is on the ground at the centre unless the table says otherwise.

Vertex data: POSITION, NORMAL, TEXCOORD_0, TANGENT when normal mapped, COLOR_0 where stated, JOINTS_0/WEIGHTS_0 (4) for skins, max 64 joints.

Materials: metallic-roughness with these custom properties (exported as `extras`):

* `dk_shader`: `standard` | `foliage` | `glass` | `paint` | `skin` | `cloth` | `rock`
* `dk_tint = 1`: the instance tint multiplies the base colour, masked by **base colour alpha** (1 = tinted, 0 = keep). Paint such surfaces light and neutral.

Textures: base colour WebP (sRGB), normal JPEG 4:4:4 (OpenGL, +Y), ORM JPEG 4:4:4 (R occlusion, G roughness, B metallic). Max 2048.
Foliage: base colour alpha is a cut-out (cutoff 0.5), **ORM.B is translucency** (0 opaque .. 1 thin leaf), COLOR_0 = R leaf flutter, G branch sway
(0 at the trunk), B ambient occlusion inside the crown, A random phase. Colour under transparent texels is dilated.

| file | nodes | notes, triangle budget LOD0 / LOD1 / LOD2 |
|---|---|---|
| `rider_a.glb`, `rider_b.glb` | `rider_a_LOD0..2` (skinned), armature `rig` | origin = **top of the deck, centre**; see 6. 45k / 14k / 4k |
| `board.glb` | `deck_LOD0..1`, `truck_front`, `truck_rear`, `wheel_fl/fr/rl/rr`, empty `mount` | origin on the ground between the wheels; `mount` marks the deck top; pivots at king pin and wheel hub. 14k / 2.5k |
| `wagon.glb`, `pickup.glb`, `van.glb` | `<name>_LOD0..2`, `wheel_fl/fr/rl/rr` | wheel pivots at the hub, spin about X. Paint is `paint` with `dk_tint`. 35k / 10k / 2k |
| `oak_a.glb`, `oak_b.glb`, `oak_c.glb`, `cypress_a.glb`, `cypress_b.glb` | `<name>_LOD0..3` | materials `bark`, `leaves`. 22k / 8k / 1.6k, LOD3 = crossed cards from a baked render, under 24 triangles |
| `shrubs.glb` | `shrub_sage`, `shrub_coyote`, `shrub_chamise`, `shrub_toyon`, `shrub_dry`, `agave_a` | 2.5k / 700 / 60 |
| `grass.glb` | `grass_tall_a`, `grass_tall_b`, `grass_short_a`, `grass_oat_a`, `flower_poppy`, `flower_mustard`, `flower_lupine`, `thistle_dry` | tuft about 0.5 m wide. 420 / 120 / 16 |
| `rocks.glb` | `rock_a..f` (about 1 m), `outcrop_a..b` (about 4 m), `cliff_a..d` (cut face about 8 m wide, 5 m tall, 3 m deep, back side open, front +Z), `pebbles_a` | 4k (cliffs 9k) / 25% / 6% |
| `seastacks.glb` | `seastack_a..c` | 12 to 30 m tall, base below sea level. 9k / 2k / 400 |
| `props.glb` | see the list below | |
| `bridge.glb` | `bridge_LOD0..1` | origin at the start of the deck on the centre line, deck runs 160 m along +Z at y = 0, concrete arch below |
| `arch.glb` | `arch_start_LOD0`, `arch_finish_LOD0` | spans the road (11 m clear width, 5.5 m clear height) |
| `village.glb` | `beach_shack`, `lifeguard_tower`, `picnic_table`, `surf_rack`, `bench`, `pier` | the finish by the beach |
| `gull.glb` | `gull_LOD0..1` | 1.2 m wingspan, COLOR_0.R = wing flap weight (0 body, 1 tip) |

`props.glb` nodes, each with `_LOD0` and, above 500 triangles, `_LOD1`: `pole` (wooden utility pole 9.5 m, cross arm, insulators),
`pole_transformer`, `sign_turn_l`, `sign_turn_r`, `sign_hairpin_l`, `sign_hairpin_r`, `sign_winding`, `sign_grade`, `sign_speed`, `chevron` (arrow points to the
rider's right; the generator mirrors it by using `chevron_l`), `chevron_l`, `guardrail` (4 m segment along +Z, steel W-beam with posts, face toward -X),
`guardrail_end`, `delineator`, `fence` (3 m, weathered posts and wire), `cone`, `haybale`, `mailbox`, `trash_can`, `boulder_sign` (carved wooden park sign).

Sign fronts face +Z. Wires between poles are drawn by the engine; insulator tops sit at `(-0.95, 9.1, 0)`, `(0, 9.55, 0)`, `(0.95, 9.1, 0)`.

## 6. Rider rig and poses

Skeleton `rig`: the MakeHuman/MPFB "game engine" bones, names kept:
`Root, pelvis, spine_01, spine_02, spine_03, neck_01, head, clavicle_l, upperarm_l, lowerarm_l, hand_l, <finger>_01..03_l, thigh_l, calf_l, foot_l, ball_l` and `_r`.

Board frame: board forward `+Z`, deck top at `y = 0`. The stance is **regular**: left foot forward (front bolts, about z = +0.30), right foot back
(z = -0.30), feet turned across the deck, chest facing the rider's right side of travel (`-X` in the model frame, since +X is left).
Heel side is `+X` (a left turn), toe side is `-X` (a right turn).

Actions exported in `rider_a.glb` (same bone names work on `rider_b`), 30 fps:
`idle` (standing beside or on the board, loop 3 s), `cruise` (loop 2 s), `tuck` (loop 1 s), `carve_heel`, `carve_toe`, `slide_heel` (left turn, hand down behind on the heel side),
`slide_toe` (right turn, rear knee dropped, hand down in front), `airbrake` (standing tall, arms wide), `push` (loop 0.9 s), `bail` (tumble, 1.2 s), `cheer` (loop 1.5 s).
Single poses may be a 2-key action. Nobody falls by a clip any more, see 10; `bail` is left for those who are too far away for a body of their own, and for spectators.

## 7. Tiling textures: `public/assets/tex/`

Per material `<name>_a.webp` (RGB sRGB base colour, **alpha = height**, 0.5 mean) and `<name>_n.jpg` (R, G = normal xy OpenGL, B = roughness), 4:4:4, seamless.
1024 x 1024 unless noted. Metres per tile: `asphalt` 2048, 3 m; `gravel` 2 m; `dirt` 3 m; `drygrass` 3 m (straw and thatch seen from above);
`scrub` 4 m (litter, twigs); `rock` 6 m (sandstone cut face, used triplanar); `sand` 3 m; `concrete` 3 m.
Also `cracks.webp` (2048, tiles 12 m along x 8 m across: R crack mask, G sealant line mask, B patch mask, A stains) and `bluenoise.png` (128 x 128, two independent channels R, G).

## 8. Budgets

Whole download under 60 MB. Rider files under 12 MB each, vehicles under 4 MB, trees under 3.5 MB, everything else smaller.
Frame at 1080p on a mid-range desktop GPU: 16 ms.

## 9. Working rules for parallel work

* Write only inside the folders your task names. Never run git. Never edit another part's files, `docs/`, or `package.json`.
* Python is `/opt/blenv/bin/python` (bpy 5.3.1, numpy, scipy, numba, scikit-image, Pillow). No GPU here: Cycles runs on 4 slow CPU cores shared by everyone.
* Run anything heavier than a few seconds through `tools/heavy.sh <cmd>`. Set `DK_LOCKS` and `DK_WORK` as your task says.
* Keep each command near a minute. Check shapes with `preview(..., engine="BLENDER_WORKBENCH")`, light with Cycles at 16 samples and 480 x 360 tiles.
* Scripts must rebuild their output from nothing (fixed seeds), so art can be regenerated.
* Everything is made here: no downloads, no third-party assets, except the CC0 MakeHuman body data the rider task names. No real brands or logos.
* Look at your own renders with the Read tool and be hard on them. Finished means it would pass in a commercial game, not that the script ran.

## 10. Falls

Whoever falls gets a body: thirteen rigid parts and the board, stepped with everything else at 120 Hz of the race clock. It begins in the pose of the last picture, among the same cars, rails and things,
and a car stays solid all the time. Nothing of it is a clip.

| file | what |
|---|---|
| `src/game/body.ts` | the solver: masses, joints and their limits, contacts, the board. `PART` names the parts: pelvis, chest, head, upper and fore arm left and right, thigh, calf and foot left and right; 13 = the board |
| `src/game/fall.ts` | what he does himself, the throw by a car (`LIMITS`: it aims at most 4.6 m high, give or take 0.25 m by chance, at most 25 m far, and never turns him faster than 8.5 rad/s), the recoil from firm things, coming to rest |
| `src/game/place.ts`, `src/game/shapes.ts` | what is there: ground, rails and parapets, `Solid`s, cars, and the real shape of cars, rocks and trees |
| `src/game/fallen.ts` | who is down (own rider, players, aliens that are out), how each kind of fall begins, which events tell of it; `rehearse`: falls that nobody sees, so that the first real one does not stutter |
| `src/game/others.ts` | other people as this client has them: led by their news, falling by themselves without. `createWatch`: road, cars and bodies for somebody who only looks on |
| `src/engine/parts.ts` | a character as a `Plan` (joints, balls, weight), and the bridge between bones and parts |
| `public/assets/world/cars.png` | distances to the outside of `wagon`, `van`, `pickup`, 8 cm a cell. Made from the models by `tools/bake-cars.mjs`: **run it again when one of them changes.** Without the file plain boxes stand in |
| `public/assets/world/nature.png` | the same for rocks, outcrops and trees without their leaves, 8 to 13 cm a cell, made by `tools/bake-nature.mjs`: **run it again when one of them changes.** Only bodies ask it (`Solid.form`), also about low stones that wheels roll over (`Solid.low`, `Hazards.under`). Whoever rides keeps out of plain cylinders, and without the file so does a body |
| `public/assets/world/coarse.png` | levels of the models for the light way, and simple bodies that throw the shadows of riders, boards and cars: lists of triangles between corners that the model files hold anyway, made by `tools/bake-coarse.mjs`: **run it again when a model changes** (a test says so). `coarse.ts` puts them in place of the levels of the file, `levels.ts` says which one is drawn from where. Tools that sort corners have to call `follow`. Without the file the light way draws the models as they are |

* **Frame.** World axes, metres. The turn of a part is its turn from the rest pose of its rig, `boneWorld * inverse(boneRest)`; its place is that of its joint. The board: origin on the road between the wheels, front +Z.
  A bone keeps its place on its part as it was when the fall began, so helmets, lamps, launchers and wheel shoes need nothing of their own. Something new that he wears and that sticks out needs balls in `Kit.plan` (`src/engine/riders.ts`).
  Hair that hangs down is a short chain that only follows (`Plan.tail`, `Pose.tail`): it lies on him, on the road and on cars, and moves nobody.
* **From the picture to the body and back.** `Riders.figure(id)` gives the pose as it was drawn last, `SessionOptions.figure` hands it to the simulation. `Session.fallen(id)` gives the body for this picture, `RiderView.body` draws it.
* **State.** While `RiderFlags.Crashed` is set, `x, y, z` of a `RiderNetState` lie 0.9 m below the middle of his body, or on the ground when he is lower than that, and `vx, vy, vz` is the speed of that middle; the posture is zero.
  Every client lets others fall by itself from that and leads the body to where its owner says it is; a jump in the speed that is told is a blow, and hits him there at once. When no news come for 250 ms he falls on without them, and does not hang where he was last heard of. The protocol has no field for it, and a client that knows nothing of bodies still draws a clip at the right place.
* **Cars** never brake or swerve for anybody, because their way follows from seed and clock alone. One that has hit somebody only ducks its nose and lights its brakes for the eye (`src/app/stage.ts`), and blows its horn a moment later.
* **Others on the road.** Rivals ride round somebody who is down (`manners.round`). Who lies where differs a little from client to client. For that second a rival may be drawn a metre farther aside on one screen than on another, and now and then he passes on the other side there, up to 5 m away.
  As soon as nobody lies there the screens agree again, and no result depends on it.
  The own rider who rides over somebody stumbles and loses speed, but does not fall for it.
* **Events.** `thud`: a body or a board hits something with `hard` m/s; `rasp`: it slides along something, told five times a second; `thrown`: a car has hit somebody. `id` is 'me', a player or 'bot<i>'.
  Their sound is put together in `src/app/rattle.ts`, their dust and sparks in `src/app/stage.ts`.
* **The lens** (`camera.ts`, `createLens` in `manners.ts`) goes round him slowly. It evades firm things and bushes to the nearest view that is clear, and passes the car that has hit him on the side to which he flies. Leaves that hang between it and the rider give way (`gives` in `wgsl/objects.ts`), because no view is free under a tree. In the light way of drawing, which knows no
  darkness where things touch, `Effects.shade` puts dark spots under whoever lies there, and `Effects.spare` keeps smoke from between the lens and him.
* **Afterwards.** Back on the road after lying still for 0.3 s, at the earliest after 1.2 s, at the latest after 4.2 s (`tuning.ts`). A new press of the key puts him back as soon as the 1.2 s are over.
* **Looking at it.** `tools/crash.mjs` takes film strips of the real game, `tools/falls.ts` draws single hits without a browser in seconds. `tools/together.mjs --fall 1` lets a car throw one of two riders in a room and compares both screens. `tests/game/fallen.test.ts` looks for drawn vertices inside of cars in whole races.
