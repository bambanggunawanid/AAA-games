# Duskline

A downhill longboard race on a coast road in the last hour of sun, for one rider or a room full of friends.
It runs in the browser on **WebGPU**, without a game engine: the renderer, the simulation, the sound and the online layer
are written for this game, and every model and texture is made by the **Blender** scripts in `art/`.

![Leaning into a bend above the sea](docs/pictures/bend.jpg)

| ![The pack in a tuck under the oaks](docs/pictures/oaks.jpg) | ![Across the finish line, arms open to the sun](docs/pictures/finish.jpg) |
|---|---|

## Play

```bash
npm install
npm run play        # builds the game and starts the room server on http://localhost:8787
```

Open the address in a current Chrome, Edge or Safari. **Ride** starts a race against three rivals,
**Ride with friends** opens a room; whoever opens the room's link meets you at the start.

| | keyboard | gamepad | touch |
|---|---|---|---|
| steer | left and right, or A and D | left stick | drag the left thumb |
| tuck, push off when slow | up or W | right trigger | Tuck |
| stand up and brake with the arms | down or S | left trigger | Brake |
| slide: tap to tighten the line, hold to lose speed | space | A | Slide |
| start over (alone), back on the road (with friends) | R | Back | pause menu |
| film a clip, hide the numbers, sound, full screen, pause | C, H, M, F, Esc | Y, Start | pause menu |
| wave, cheer, point, laugh | 1 to 4 | | |

## Play together

A room holds up to 16 riders. The host picks rivals and traffic and starts the race; rivals and cars follow from the race's
seed and clock, so everybody sees the same ones.

* **On the internet:** run it on any host with Node 22.12 or newer, `docker build -f server/Dockerfile -t duskline .` works too. One program serves the game and the rooms on one port. It has to sit behind HTTPS, because browsers only offer WebGPU on `https://` pages and on `localhost`; [`server/README.md`](server/README.md) has ready recipes, including a tunnel from your own computer.
* **As a hosted Claude artifact:** `npm run artifact -- --page <address of the page>` writes `dist-artifact/`, which uses the page's own rooms instead of a server.

## How it is made

| folder | what |
|---|---|
| `src/engine` | the renderer: GPU-culled instances drawn from render bundles, a quadtree terrain, a deferred pass with cascaded shadows, contact shadows, ambient occlusion, light shafts, temporal anti-aliasing and upscaling, motion blur, bloom and film grading, an ocean, grass scattered on the GPU, skinned riders with foot and hand placement |
| `src/game` | track, rider physics at 120 steps a second, rivals, traffic, camera, input; no DOM and no GPU, so it runs in tests |
| `src/net`, `server` | rooms, clock agreement, smoothing of other riders, and the small WebSocket server |
| `src/audio`, `src/ui`, `src/app` | synthesised sound and music, the interface, and the game around it all |
| `art` | Blender and Python scripts for every model, texture, the land, the sky and the sound, with the `.blend` sources |
| `docs` | the contracts between the parts, and the art direction |

```bash
npm run dev          # development server
npm test             # tests of simulation, networking, sound and interface
npm run shot         # still pictures from the renderer, headless
node tools/play.mjs title ride:20 finish results --out shots   # plays the real game headless and takes pictures
```

Rebuilding art needs Blender 5.3 as a Python module (`pip install bpy numpy scipy numba scikit-image pillow`); the header of each script in `art/` says how to run it.

## Credits

Code, models, textures, sound and music are made for this project. The riders' anatomy starts from the MakeHuman base mesh
(CC0, see `art/third_party`). Fonts: Barlow and Young Serif (SIL Open Font License, texts in `src/ui/fonts`).
