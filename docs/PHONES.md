# A smooth and better picture on phones

The owner played the app on a phone: **not smooth, and the picture is not good enough**. The wish: draw only what the camera sees, like the big open-world games do, and let go of the road that is behind.
The two complaints are one: a picture that costs too much makes the game lower the resolution until everything is soft, and it is still not smooth.

## What a picture costs

`node tools/cost.mjs` counts it (light way, WebGL, step 1 of 0..3, day, middle over places along the road, one of them among the oaks where most stands):

| | before | aim | now |
|---|---|---|---|
| triangles | 900,000 (most 970,000) | below 200,000 | 219,000; with the richer steps of `quality.ts` 290,000 |
| calls to the driver | 1,340 (most 1,480) | below 500 | 320 (most 360) |
| draws | 260 | below 110 | 58 (most 66) |
| things drawn in one view, of all in range | 4,500 to 5,500 | | 1,200 |
| shader work, on a software scale | 2,134, road and land 2,400 when alone | | 1,151, road and land 751 |
| texture reads for one pixel of road | about 30, each up to 4 times for slanted views | below 8 | two of the rings, one of the shade, one of the grain |
| shadows | up to 34 m, 230,000 triangles in every picture | as far as one sees, below 25,000 | as far as one sees, about 1,000 |

What the table of sight still lets through although a hill hides it from this very eye (two of three things) can be seen from somewhere else on the same 16 m of road.
Nothing of this was measured on a phone: that is what the speed test in the settings is for.

**What a common phone can do** (Mali-G57 MC2, Adreno 619: 200 to 500 GFLOPS, 1600 x 720): about 250 simple operations and 25 to 40 filtered texture reads for a pixel at 60 pictures a second *if nothing were drawn twice*; 200,000 to 300,000 triangles; JavaScript four to six times slower than on a computer, so 1 ms here is 5 ms there, and a call to WebGL costs 1 to 3 µs in the page and more in the driver.

## The parts

All of them are built and joined. What follows is the plan they were built by, with notes on what became of it.

Every part is built by one helper in a work copy of its own. **Owner** means: nobody else restructures that file; small hooks in others' files are fine, on lines of their own, because all of it is merged afterwards.
Whatever file with baked data is missing, the game draws as it does today.

### S. Sight: only what can be seen
Hills hide nearly everything, and the lens is always near the road. So for every section of the road (16 m) a table says which things, which squares of land, which pieces of road, whether the sea can be seen from anywhere in it, in any direction.
`tools/bake-sight.mjs` makes `public/assets/world/sight.bin` (below 1.2 MB) out of the heights: rays over the heights from many places in the section (both sides of the road, as high as the lens really goes). Only land hides; houses and trees do not. A little too much is fine, too little is a hole in the picture.
`src/engine/sight.ts`: finds the section for the lens (−1 where the table does not hold: flights of the title, far beside or high above the road; then everything is drawn as today), keeps bits for things and land up to date with little work, and tells for what moves (riders, cars) whether a hill stands before it, by a ray.
Used by `gl/cull.ts`, `scene.ts` and `CULL` in `wgsl/objects.ts` (camera only, never for shadows), `terrain.ts` (`select`), `road.ts` (`draw`), `gl/meadow.ts` and the planting shader, `ocean.ts`, riders and cars. For all qualities, not only for phones.
*Proof:* with and without the table the picture is the same, pixel by pixel, at 60 or more places and directions, falls included. *Owner of* `gl/cull.ts`, `sight.ts`.

What was built: `world/sight.png` (a grey picture like `nature.png`, so that every place that serves the game serves it, too), two rooms above each piece of road (6 m beside the middle and 1.9 m above it; 16 m and 5.6 m), and the places from which the title is filmed.
Riders and cars are asked by the piece of road they are on, not by rays: that costs nothing and says the same in every picture.
**The table counts on how coarse the land is drawn**: corners of the light way as they were, and half as many (`SPLIT`, `QUADS`, `HALF` in `tools/bake-sight.mjs`). Who draws the land coarser than that, moves a thing, changes the shape of a model or the road bakes it again:
`node tools/bake-sight.mjs --check` says whether it still fits, and `node tools/sight.mjs --n 40` compares pictures with and without it.

### M. Fewer corners
In the light way: land with half as many corners each way (the heights are 2 m apart anyway), the road with fewer samples and strips far away, coarser models where the eye cannot tell (`RANGES`, riders, cars, wheels), shadows thrown by coarse models, no shadows of grass, wires and sea with fewer corners, solid things sorted so that near ones come first where that pays. Nothing may pop more than today. *Owner of* `terrain.ts` (mesh), `ocean.ts`, `extras.ts`, the detail levels in `riders.ts`, `stage.ts`, `scene.ts` (`RANGES`).

### G. Ground that is painted once
The sun, the land and the road do not change; only the lens moves. So the light way paints the ground into a few square pictures around the lens (3 cm, 10 cm, 32 cm, 1 m, 4 m a texel ...), each twice as far out or more, and paints only the strips that come into them while the lens moves (they wrap around). Painting uses the shader of the full way, with everything it knows: then it runs for some ten thousand texels in a picture instead of six hundred thousand pixels. Drawing the ground reads one or two of them, and lights them.
`src/engine/rings.ts`. First picture: colour, share of the sun (hills, and the baked shadows of D). Second one: normal, roughness, openness to the sky. Smaller levels and slanted views have to be sharp and calm: no shimmer, no visible edge between two rings, no hitch when the camera jumps. Close to the lens fine grain comes from one more read of the asphalt or gravel. Steep rock needs its own look, because it is seen from above in these pictures. Tyre marks and lamps work as before. Below 40 MB. For WebGL and WebGPU.
*Owner of* `rings.ts`, `surface.ts`, the shaders of `road.ts` and `terrain.ts`.

### D. Shadows of what stands still, baked
Sun and moon each stand in one place (`evening.ts`: the sun 5.5 degrees high, so a tree of 8 m throws a shadow of 80 m). `tools/bake-shade.mjs` works out once where trees, houses, rails, signs throw their shadows on and beside the road, sharp near what throws them and soft far from it, for sun and moon, and how high the shadow reaches above the ground, so that riders and cars dip into it. Pages of 32 m around the road, 12 cm a texel or so, and something coarser farther out; below 8 MB.
In the light way the two shadow maps then only hold what moves, small and cheap; shadows are seen as far as the eye reaches.
`src/engine/shade.ts`; the rings (G) know nothing of light, the ground is asked for its shade where it is drawn (`groundShade`), so nothing is painted anew when pages arrive or night falls. *Owner of* `shade.ts`, the shadow passes of `engine.ts` and `scene.ts`, `sunAt` in `surface.ts`.

### P. A steady pace
Today the light way needs up to 20 seconds to find its resolution, builds its pictures anew each time (a hitch), and wobbles. Aim: right within two seconds, no rebuilding (one picture of full size, of which a part is used), and rather an even 30 (or 40, 45) with a good picture than a wobbling 38 to 55. What was found is kept for this phone. Where fewer pixels are drawn than the screen has, they are brought up sharply (edge-aware, as FSR 1 does it), not smeared. Hitches: nothing heavy may happen while somebody rides (models that arrive late, shaders, grass that is planted anew).
*Owner of* `pace.ts`, `quality.ts`, `lite.ts`, `render()` in `engine.ts`.
*What others have to know:* `rhythm.ts` decides how often a picture is drawn, out of how many pixels, and which step of `STEPS` it is; `engine.due` asks it at every refresh. The pictures of the light way have the size of the most that can be needed, and `Lite.part` says how much of them is drawn: a shader that reads them goes by `frame.res`, not by the size of the texture.
Whoever has work while the game runs (a file that has arrived, a page to paint) does it in slices: `await engine.chores.turn()` before each, `chores.over` inside (`chores.ts`). While somebody rides all of them together get two milliseconds of a picture. The spacing of the grass changes only at a cut. `node tools/sharp.mjs` compares a picture out of few pixels with one out of all.

### V. Fewer calls
`gl/device.ts` and how `scene.ts` hands over its lists: 260 draws need 1,340 calls. 140 small uploads into tables, 193 `vertexAttribIPointer`, 228 `bindTexture`. *Owner of* `gl/device.ts`, `gl/patch.ts`.

### T. The page itself
JavaScript, interface and sound in one picture of a ride, on a processor six times slower than this one: garbage, layout, painting of the interface, layers over the picture. *Owner of* `src/ui/`, `src/audio/`, `stage.ts` (except detail levels), `src/app/game.ts`.

### R. The speed test
Nobody here has the owner's phone, so the game has to measure by itself and say what it found: in Settings a *Speed test* of some 20 seconds that rides a fixed piece of road and leaves out one part after the other (shadows, things, grass, ground, half the pixels, everything but JavaScript), and then shows what this phone needs for each, chooses the best settings, and hands a short text to Android's share sheet (or the clipboard). The text names the graphics chip, screen, Android and web view, and nothing personal.
*Owner of* `src/app/bench.ts`, its screen in the interface.

How it stays right: `src/engine/without.ts` leaves parts out by the **names of passes and pipelines**. What is drawn into the pass `picture` with a new name counts as *the rest* until it is entered there; work in passes of other names, as the painting of
the ground, goes on in every stage and lands in *sky and passes*. The test draws with step 1 and all pixels of it through `Engine.fix`, and what it has found goes to the controller in one place, `keep` in `src/app/game.ts`.
How to read what comes back: a part that goes uncovers what is behind it, so every part comes out a little too cheap, and that is found again in *rest and overlaps*. The chip's ms are those of its **pixels**. Phone chips work off the corners beside
that, before the pixels of the picture; where corners or the driver are the slow part, the text says *held back by the driver or by corners*, *slowest of all* is the true time for a picture, and *pictures a second without* tells which part is to
blame.

## Rules for everybody
- Read `README.md`, `docs/CONTRACTS.md` and the code around your part first. Same style as the code there: dense, few names, comments that say why, in simple English. No new dependencies in the game.
- The full way (medium, high, ultra) keeps its picture. The light way has to look **better or the same**, never worse: compare pictures before and after, by day and by night, and look at them.
- Measure with `tools/cost.mjs` before and after. Say what was measured and what is only believed. There is no phone and no graphics card here: software times are a rough scale.
- The machine has four cores for everybody. Every browser, every bake and every larger test runs through `tools/heavy.sh` with the shared locks; nothing longer than about a minute at a time; end what you start.
- New behaviour gets a test that fails without it.
