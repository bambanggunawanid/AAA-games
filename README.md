# Duskline

A downhill race on a coast road, near sunset or under the moon, for one rider or a room full of friends:
on longboards, wheel shoes and jet boards, and against aliens on hoverboards.
It runs in the browser on **WebGPU**, or on WebGL 2 where there is none, without a game engine: the renderer, the simulation, the sound and the online layer
are written for this game, and every model and texture is made by the **Blender** scripts in `art/`.

![Pip on wheel shoes beside a station wagon, the sun low between the oaks](docs/pictures/ride.jpg)

| ![Over the bridge, the sun low above the sea](docs/pictures/bridge.jpg) | ![By night: head lamps, an oncoming car, fireflies in the grass](docs/pictures/night.jpg) |
|---|---|
| ![The last metres under the bunting, crowds on both sides](docs/pictures/finish.jpg) | ![Against the aliens, the launcher on the shoulder](docs/pictures/aliens.jpg) |

All of them come from the game itself: ride and night on Ultra, bridge and finish on High, the aliens in the light picture for tablets.

## Play

```bash
npm install
npm run play        # builds the game and starts the room server on http://localhost:8787
```

Open the address in a current Chrome, Edge or Safari, on a computer, tablet or phone. **Ride** starts at sunset or at night, as a race
against three rivals or against the aliens. **Ride with friends** opens a room, finds an open one or joins by link.

**On Android** there is also an app that holds the whole game and needs neither internet nor a server: [`android/README.md`](android/README.md) says how to install and how to build it. In a phone's browser
*Add to home screen* gives the page an icon of its own and the full screen.

Tablets and phones get a light way of drawing that follows their speed. On a computer, **Settings** has pictures from Least to Ultra:

| | |
|---|---|
| Least | the light way with smaller pictures and only the land around the road, in less than half the memory. A phone that has run out of memory turns to it by itself |
| Low | the light way of the tablets |
| without WebGPU | the same light picture over WebGL 2, by itself: phones and tablets since about 2017, Firefox, pages without https (`?gl=1` asks for it) |
| Medium | soft shadows, thick grass, haze in the light |
| High | adds light that bounces between things, cars, cliffs and lamps mirrored in water, glass and paint, shadows from your head lamp, leaves, dust, spray and fireflies in the air |
| Ultra | everything on: shadows from four lamps, depth in gravel and soil, the thickest grass, the finest sea, the longest view |

**Speed test**, in the settings below the picture, rides a piece of road by itself for 25 seconds, says how many pictures a second this device draws and what takes the most time, sets the picture to that,
and offers a text with all the numbers to send on.

**Smart upscaling** does the job of DLSS on every graphics card: only a part of the pixels is drawn and the rest is rebuilt from earlier frames, by itself
as the frame rate you **aim for** needs it, or fixed at Quality, Balanced or Performance. (DLSS itself is a driver feature that web pages cannot switch on.)

| | keyboard | gamepad | touch |
|---|---|---|---|
| steer | left and right, or A and D | left stick | drag the left thumb |
| tuck, push off when slow | up or W | right trigger | Tuck |
| stand up and brake with the arms | down or S | left trigger | Brake |
| slide: tap to tighten the line, hold to lose speed | space | A | Slide |
| start over (alone), back on the road (with friends) | R | Back | pause menu |
| film a clip, hide the numbers, sound, full screen, pause | C, H, M, F, Esc | Y, Start | pause menu |
| own skill, once the ring is full | E or K | B | Skill |
| shove whoever rides beside you | Q or J | X | Shove |
| fire a rocket | X or L | LB | Rocket |
| head lamp at night | T | right stick | lamp at the top |
| wave, cheer, point, laugh | 1 to 4 | | |

## Riders, gear and the aliens

| rider | skill | |
|---|---|---|
| Dax, the local | Second wind | a burst of speed |
| Mika, the carver | Rails | the wheels hold any bend |
| Big Otto, the wrecking ball | Stomp | everybody close by loses balance |
| Pip, the street skater | Dash | aside or ahead, untouchable for a moment |
| Vance, the pro | Bullet | top speed with full grip in the tuck |
| Nova, the test pilot | Jump jet | over cars, rivals and guard rails |
| Zix, the scout | Blink | gone here, back twenty metres down the road |
| Brugg, the bruiser | Gravity well | drags back everybody ahead |

Every human rides a **longboard**, **wheel shoes** or a **jet board**. Close passes, slides, slipstream and energy crates fill the ring for the skill.

**Against the aliens:** they ride hoverboards, take three hits and shoot plasma that can be dodged; over two stretches the mothership burns marked spots of the road.
Crates hold rockets for the launcher and a drone that guards you. Be first at the beach or blow them all off the road. The first win puts the
rocket launcher into every race and makes Zix and Brugg riders of yours.

## Play together

A room holds up to 16 riders. The host picks the ride, rivals or aliens, traffic, light, skills and rockets, and whether anybody may join, then starts the race.
Rivals, aliens, cars and crates follow from the race's seed and clock, so everybody sees the same ones. **Quick match** joins the fullest open room.

* **On the internet:** run it on any host with Node 22.12 or newer, `docker build -f server/Dockerfile -t duskline .` works too. One program serves the game and the rooms on one port. It should sit behind HTTPS, because browsers only offer WebGPU on `https://` pages and on `localhost`, and everybody else gets the light picture; [`server/README.md`](server/README.md) has ready recipes, including a tunnel from your own computer, and [`deploy/README.md`](deploy/README.md) the way to a machine of your own that GitHub keeps up to date.
* **As a hosted Claude artifact:** `npm run artifact -- --page <address of the page>` writes `dist-artifact/`, which uses the page's own rooms instead of a server.
* **On the same Wi-Fi, without any server:** in the Android app one phone opens a room and the others find it, also on a phone's hotspot. Friends without the app, on a laptop or another phone, type the address from the lobby into their browser and get the whole game from that phone. Some guest networks keep devices apart; then join the hotspot of the phone with the room.

## How it is made

| folder | what |
|---|---|
| `src/engine` | the renderer: GPU-culled instances drawn from render bundles, a quadtree terrain, a deferred pass with cascaded shadows, contact shadows, ambient occlusion, light that bounces once, reflections found in the picture, lamps with shadow maps of their own, light shafts, temporal anti-aliasing and upscaling with a controller that keeps the ride smooth, motion blur, bloom and film grading, an ocean, grass scattered on the GPU, skinned riders whose hands, knees and elbows know the body; and a second, light way of drawing for tablets and phones: one pass, lit as it is drawn, the ground painted once into rings around the lens instead of anew for every pixel, textures packed into ASTC on the GPU, detail that follows the frame rate; and a stand-in that lets the same code draw over WebGL 2 (`src/engine/gl`): shaders translated while the game loads, things chosen and grass planted in JavaScript. Whatever a hill hides from the road is not even looked at (`src/engine/sight.ts`, a table baked once) |
| `src/game` | track, rider physics at 120 steps a second, contact with everything that stands beside the road, bodies that fall and fly when a car hits them, gear, skills and fights, rivals, traffic, camera, input; no DOM and no GPU, so it runs in tests |
| `src/net`, `server` | rooms, clock agreement, smoothing of other riders, and the small WebSocket server |
| `src/audio`, `src/ui`, `src/app` | synthesised sound and music, the interface, and the game around it all |
| `tools/naga` | the translator from WGSL to GLSL, a small Rust crate around naga; `build.sh` makes `public/assets/gl/naga.wasm` of it |
| `art` | Blender and Python scripts for every model, texture, the land, the sky and the sound, with the `.blend` sources |
| `docs` | the contracts between the parts, and the art direction |
| `android` | the app for phones and tablets: a window around the game, plain Java |

```bash
npm run dev          # development server
npm test             # tests of simulation, networking, sound and interface
npm run test:phone   # the same network tests against the room server inside the Android app, and how phones find each other; needs a JDK
npm run android      # the app for Android, see android/README.md

# everything below uses a headless browser, which has to be fetched once: npm install --no-save playwright && npx playwright install chromium
npm run shot         # still pictures from the renderer
node tools/nearby.mjs   # two phones and a friend with only a browser ride together, after "npm run build"
node tools/phone.mjs # every screen of the interface in the sizes of phones, and what does not fit
node tools/page.mjs ride fight # what the page itself costs in every picture of a ride: JavaScript by part, layout, painting, garbage, layers over the picture
node tools/app.mjs   # plays the packed app without a phone
node tools/speed.mjs # runs the speed test of the settings, and says whether the times of the parts add up to that of the whole picture (--real 1 with taps and pictures)
node tools/upscaling.mjs toy out && node tools/upscaling.mjs judge out     # how close the rebuilt picture comes to the truth
node tools/sharp.mjs out      # the same for the light picture, which draws fewer pixels than the screen has and brings them up along the edges
node tools/play.mjs title ride:20 finish results --out shots   # plays the real game headless and takes pictures (--night 1, --mode 1, --q low, --who 3 --gear 1, --gl 1 for WebGL)
node tools/falls.ts fall.png --seed 1 --hit 6                  # one hit by a car, moment by moment, drawn without a browser (--road takes the real road)
node tools/crash.mjs --car van --speed 16 --out van.png        # the same in the real game as a film strip, from its own camera and from the side (--offset, --cross, --night 1, --who 3; --rail 1, --tree 1, --cause highside)
node tools/bake-cars.mjs                                       # measures the cars again after a change of their models; whoever falls runs into these shapes
node tools/bake-nature.mjs                                     # the same for rocks and trees
node tools/bake-sky.mjs                                        # works out the skies of evening and night again after a change of src/engine/atmosphere.ts or evening.ts
node tools/bake-sight.mjs                                      # works out what can be seen from where on the road, so that nothing behind a hill is drawn. Needed after a change of land, road, things or their models; --check says so
node tools/sight.mjs --n 20                                    # proof of it: random places and directions, drawn with that table and without it, compared pixel by pixel
node tools/bake-shade.mjs                                      # where all that stands still throws its shadow, for sun and moon; again after a change of the land, of what stands there, of trees and houses or of the light
node tools/bake-coarse.mjs                                     # makes the lighter levels that phones draw; --file props,rocks does only the models that have changed
```

Rebuilding art needs Blender 5.3 as a Python module (`pip install bpy numpy scipy numba scikit-image pillow`); the header of each script in `art/` says how to run it.

## Credits

Code, models, textures, sound and music are made for this project. The riders' anatomy starts from the MakeHuman base mesh
(CC0, see `art/third_party`). Fonts: Barlow and Young Serif (SIL Open Font License, texts in `public/assets/fonts`).
The shader translator for WebGL is naga (MIT, texts in `public/assets/gl/licenses.txt`).
