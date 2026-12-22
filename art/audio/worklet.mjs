/** Writes the AudioWorklet source as a file, for pages whose content policy allows neither blob nor data URLs.
 *    node art/audio/worklet.mjs [out.js]        run again after every change of src/audio/dsp.ts or worklet.ts */
import { writeFileSync } from 'node:fs';
import { workletSource } from '../../src/audio/worklet.ts';

const out = process.argv[2] ?? new URL('../../public/assets/audio/worklet.js', import.meta.url);
writeFileSync(out, '// Written by art/audio/worklet.mjs from src/audio/dsp.ts\n' + workletSource().replace(/[ \t]+$/gm, '') + '\n');
