# Duskline: art direction

**One line:** the last half hour of sun on a dry Californian coast road, filmed from a follow car with a long lens and a slow shutter.

Photoreal, not stylised. The camera sits low and close behind the rider, so the things that matter most are, in order:
the rider's back, the board, the asphalt in the lower half of the frame, the grass and rock at the road edge, then trees, hills, sea and sky.

## Light

* Sun 5.5 degrees above the sea, near sunset: a golden disc one can look at, orange around it, rosy at the rim opposite, deep blue with a little violet above. Clouds glow. Shadows are very long, soft at their far end, and blue.
* It never dazzles (a player found the first version, with the sun at 11.5 degrees, too bright), and it is never gloomy: road, riders and obstacles are easy to see in the shade, too. All numbers are in `src/engine/evening.ts`.
* Riding toward the sun: grass, leaves and the shirt edge glow, the asphalt takes on a soft golden sheen, dust hangs in the beams.
* Riding away from it: gold hills, crisp rock, deep blue sky, saturated colour.
* The contrast between warm light and cool shadow carries the image. Assets must not bake either into their base colour.

## Base colour (sRGB, before light). Keep everything between 30 and 240.

| surface | colour |
|---|---|
| dry grass blades | 196,164,104 tips lighter 220,194,140, base 120,92,56 |
| straw ground | 150,120,78 |
| oak leaves | 74,84,44 to 104,112,60, a few yellowed 150,130,70 |
| cypress | 52,66,42 to 80,92,56 |
| chaparral | grey green 104,106,78, olive 86,88,54, rust brown dead twigs 118,86,60 |
| oak bark | 92,80,66 with dark fissures 48,40,33 |
| sandstone | 176,146,108, cavities 96,74,52, iron streaks 150,104,66, pale lichen 168,160,120 |
| dirt | 146,114,80; gravel 150,136,116; beach sand 196,172,136 |
| asphalt | aged grey 98,96,92, fresh sealant 40,39,38 |
| paint lines | yellow 214,162,44, white 214,208,194, both worn |
| weathered timber | 128,114,98; galvanised steel 150,152,152 with rust at bolts |

## Surfaces

* Nothing is clean, nothing is filthy. Wear follows use: polished wheel tracks, chipped edges, sun-bleached tops, dust on upward faces, stains below bolts.
* Three scales of detail everywhere: silhouette, forms a hand wide, grain. If one is missing the asset reads as a game asset.
* No perfectly straight edges or repeated copies side by side. Break symmetry in anything natural.
* Roughness does as much as colour. Vary it: 0.35 to 0.6 on worn asphalt aggregate, 0.75 to 0.95 on soil and rock, 0.5 on leaves with a waxy top.

## Rider

Late twenties, athletic, relaxed and precise. Boxy heavyweight cream T-shirt with a large back print, washed indigo jeans, suede skate shoes with gum soles,
slide gloves with coloured pucks, a rounded half-shell helmet with a real strap, hair showing under it. The shirt is loose and catches wind.
The back print is our emblem: a half sun sitting on a road that narrows to a vanishing point, with the word DUSKLINE under it. Warm orange to deep red, slightly cracked screen-print ink.

## Colour of the world

Gold and straw lead, blue-grey shadow and sea answer, and deep green oaks hold the middle. The accents are orange-red (wheels, emblem, helmet stripe) and road yellow.
The interface is white type on the picture, small, no boxes, one accent colour (warm yellow).
