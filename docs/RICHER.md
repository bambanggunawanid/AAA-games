# Duskline: a richer High and Ultra, and smart upscaling

A player asked for more graphics in High and Ultra, everything switched on in Ultra, and a picture that stays smooth (they mentioned NVIDIA DLSS, which web pages cannot
use: we build our own). Medium and Low stay as they are, Low is the light way for tablets (`src/engine/surface.ts`, `lite.ts`) and must not change at all.

The style does not change: dry golden coast, low sun, film-like. Richer means deeper and more alive, not brighter, noisier or more saturated. Nothing may flicker, crawl or ghost in motion.

Fields that carry it (`src/engine/quality.ts`, already there; 0 = off, the shader must then cost nothing: use `override` constants like `SLICES` in `AO`):

| field | High | Ultra | |
|---|---|---|---|
| `bounce` | 1 | 2 | slices of light that bounces once between things in the picture |
| `mirror` | 12 | 28 | steps of the search for reflections in the picture |
| `lampShadows` | 1 | 4 | lamps that throw shadows at night |
| `air` | 500 | 1600 | motes, leaves, spray, fireflies around the camera |
| `relief` | 0 | 12 | steps of depth in gravel, soil, asphalt cracks and rock close by |

Settings (`src/ui/types.ts`, already there): `upscaling`, `sharpness`, `smooth` (frames a second to aim for).

## 1. Light (branch light)

* **Bounce:** light that the sun, sky and lamps throw onto one thing reaches the next: gold from the hills on the shaded side of a rider, the road's warmth under a car, colour of a red barn on its porch.
  Taken from the last finished picture (`hist`, HDR, before motion blur) through the velocity, gathered along the horizon search that `AO` does anyway, cleaned like the AO, added to the ambient light in `LIGHT` (times albedo, times the AO that belongs to it). It must not feed itself up (energy below 1), nor appear in the sky, nor leak from the rider's own back to his front.
* **Mirror:** car paint, glass, chrome, wet sand, still water near the shore and, at grazing angles, smooth asphalt show what is in the picture (sky panorama stays the fallback, blended by hit quality and at the edges of the screen). Roughness blurs it.
* **Lamp shadows:** at night the lamps that matter most to the picture (first the player's head lamp, then the beams that send most light to where the camera looks, `src/engine/spots.ts`) look at the scene
  themselves: one more layer of the shadow map, whole for one lamp (High), in four parts for four (Ultra). Riders, cars, posts, rails and grass clumps throw long shadows on road and slope, sharp at the feet and
  softer farther away. (Planned as a search in the depth buffer; that loses everything the player's own back hides, and flickers.) A lamp keeps its part until another one matters clearly more, so nothing pops.

## 2. Smart upscaling and smooth frames (branch upscaling)

* Modes: `auto` (render scale follows the frame time, at least 0.5, in Ultra at least 0.58), `native` 1.0, `quality` 0.67, `balanced` 0.58, `performance` 0.5 of each side. `native` is anti-aliasing at full resolution.
* The rebuilt picture must come close to native while standing and riding: jitter sequence long enough for the scale, sharper gathering of new samples, history weight per pixel (how well a pixel is known), thin things (wires, fences, grass tips, rails) kept without flicker, no trails behind riders, cars, wheels, rockets, leaves, no smear at the edges of the picture; particles and glows marked so that history does not smear them; mip bias for textures by scale.
* Sharpening after the temporal pass that adapts to contrast (like AMD's CAS idea, written anew), strength from `sharpness`.
* `smooth`: the automatic scale aims at that many frames a second if the screen shows that many; it must settle quickly, without pumping up and down, and never react to a single hitch. Hitches: anything that compiles or allocates during a ride (pipelines, bundles, buffers) happens before or is spread out.
* Settings screen: under Picture the rows "Smart upscaling" (Auto, Native, Quality, Balanced, Performance), "Sharpness" (percent) and "Aim for" (30, 60, 120 frames). With Low these rows are hidden except "Aim for".

## 3. Air and ground (branch air)

* `src/engine/air.ts`, a `Layer` like `extras.ts` (`createAir(shared)`), works in both ways of drawing (Low keeps 0, so that it stays exactly as it was): a box of particles around the camera that wraps (positions from a hash of the index, moved by wind and time in the vertex shader, no CPU work), drawn as small soft pieces with depth fade:
  motes and pollen that light up against the sun (phase function, shadowed by `sunvis` and the near shadow map), dry grass seeds and small oak leaves that tumble under the trees (canopy flag along the road is `TrackFlag.Canopy`), sea spray near the surf and at the sea stacks, at night fireflies low over the grass (blinking, `frame.night.x`), moths around the nearest lamps. Never in front of the camera so close that they distract: fade in from 1.2 m; subtle at speed.
* **Relief** (Ultra): gravel shoulder, soil, dry grass thatch and rock near the camera get real depth from the height in the alpha channel of the tile textures (`tilesA.a`; parallax occlusion with 8 to 12 steps, self-shadowing from the sun with 4, fading out from 8 to 14 m), without swimming at grazing angles.
* **Denser and finer:** set the numbers for High and Ultra where they pay: grass amount and reach, LOD distance, shadow size and filter, ambient occlusion steps, volume steps, ocean mesh, texture size, anisotropy. Ultra is for strong cards (RTX 3070 and up at 1440p, 60 frames a second with `quality` upscaling); High for a GTX 1660 class at 1080p.

## Working together

Everybody works in an own git worktree and changes `engine.ts`, `quality.ts`, `light.ts`, `post.ts` only where the task needs it, in small, local edits: three branches are merged afterwards. No reformatting, no renaming, no moving of code.
