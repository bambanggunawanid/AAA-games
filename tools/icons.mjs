/** Draws every icon out of the one emblem in src/ui/icon.svg: for the home screen of phones (public/icons, listed in public/app.webmanifest) and for the Android app
 *  (android/app/src/main/res). The results are committed; run this again only when the emblem changes.   node tools/icons.mjs */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const root = fileURLToPath(new URL('..', import.meta.url)), res = join(root, 'android/app/src/main/res'), svg = readFileSync(join(root, 'src/ui/icon.svg'), 'utf8');
const [, night] = /<rect[^>]*fill="(#\w+)"/.exec(svg), [, sun, yellow] = /<path d="([^"]+)" fill="(#\w+)"/.exec(svg), [, lift, size, road] = /translate\(0(-\d+)\)scale\(([.\d]+)\)" d="([^"]+)"/.exec(svg);
/** The road of the emblem ends flat at the bottom. Where a phone cuts icons into its own shape it runs on to the edge, with one more dash. */
const [flat, long] = [road, road.replace('L38 46H-38z', 'L74.36 90H-74.36z') + 'M-3.65 62L-4.94 84H4.94L3.65 62z']; if (long.length < road.length + 30) throw new Error('the road in icon.svg has changed');

const page = (body, view) => Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="${view}">${body}</svg>`), drawn = r => `<path d="${sun}" fill="${yellow}"/><path fill="#fff" fill-rule="evenodd" transform="translate(0 ${lift})scale(${size})" d="${r}"/>`;
const png = (body, px, view = '-50-50 100 100') => sharp(page(body, view), { density: 72 * px / 100 * 1.4 }).resize(px, px).png({ compressionLevel: 9, palette: true, quality: 95 }).toBuffer();
const put = (path, data) => { mkdirSync(join(path, '..'), { recursive: true }); writeFileSync(path, data); };

/** Android's own drawings. `r`: half of the side in units of the emblem, `y`: how far it is moved down. */
const vector = (dp, r, y, parts, note) => `<?xml version="1.0" encoding="utf-8"?>
<!-- Made by tools/icons.mjs from src/ui/icon.svg. ${note} -->
<vector xmlns:android="http://schemas.android.com/apk/res/android" android:width="${dp}dp" android:height="${dp}dp" android:viewportWidth="${2 * r}" android:viewportHeight="${2 * r}">
    <group android:translateX="${r}" android:translateY="${+(r + y).toFixed(2)}">
${parts}
    </group>
</vector>
`;
const shapes = (r, a, b) => `        <path android:fillColor="${a}" android:pathData="${sun}" />
        <group android:translateY="${lift}" android:scaleX="${+size}" android:scaleY="${+size}">
            <path android:fillColor="${b}" android:fillType="evenOdd" android:pathData="${r}" />
        </group>`;
// of an adaptive icon's 108 dp the phone shows 72, cut into any shape: these are as wide as the whole tile of the emblem
put(join(res, 'drawable/icon_front.xml'), vector(108, 75, 0, shapes(long, yellow, '#ffffff'), 'Front of the adaptive icon.'));
put(join(res, 'drawable/icon_plain.xml'), vector(108, 75, 0, shapes(long, '#ffffff', '#ffffff'), 'For phones that dye all icons in one colour.'));
// the splash of Android 12 is 288 dp wide and shows what lies in a circle of two thirds of that
put(join(res, 'drawable/emblem.xml'), vector(288, 75, -3.65, shapes(flat, yellow, '#ffffff'), 'Emblem of the splash.'));
put(join(res, 'mipmap-anydpi/ic_launcher.xml'), `<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/tile" />
    <foreground android:drawable="@drawable/icon_front" />
    <monochrome android:drawable="@drawable/icon_plain" />
</adaptive-icon>
`);
const tile = `<rect x="-50" y="-50" width="100" height="100" rx="22" fill="${night}"/>${drawn(flat)}`, whole = `<rect x="-90" y="-90" width="180" height="180" fill="${night}"/>${drawn(long)}`;
// every phone from Android 8 on takes the adaptive one; these are for file managers and stores that look into the APK
for (const [name, px] of [['mdpi', 48], ['hdpi', 72], ['xhdpi', 96], ['xxhdpi', 144], ['xxxhdpi', 192]]) put(join(res, `mipmap-${name}/ic_launcher.png`), await png(tile, px));
for (const px of [192, 512]) put(join(root, `public/icons/icon-${px}.png`), await png(tile, px));
put(join(root, 'public/icons/icon-512-maskable.png'), await png(whole, 512, '-58-58 116 116'));
console.log(`icons drawn, tile ${night}, sun ${yellow}`);
