/** The DSP kernels as AudioWorklet nodes.  The processor source is a string built from the kernel function itself and loaded from a Blob
 *  or data URL, so it needs no extra file and also works in a sandboxed page. */
import { CAR_VOICES, MOVERS, PLACE, RIDE, RIDER_VOICES, kernels } from './dsp.ts';

const NODES = { ride: [RIDE, 4, 'K'], movers: [MOVERS, 2, 'H'], place: [PLACE, 2, 'H'] } as const, quiet = (names: readonly string[]) => Float32Array.from(names, k => (k === 'rate' ? 1 : 0));
type Name = keyof typeof NODES;

// The kernels stand there twice, for the full and for half the sample rate: one text for both would make the compiler mix up what it learns about them.
export const workletSource = () => `"use strict";
const K = (${kernels.toString()})(sampleRate, ${CAR_VOICES}, ${RIDER_VOICES});
const H = (${kernels.toString()})(sampleRate / 2, ${CAR_VOICES}, ${RIDER_VOICES}, 0.5);
const told = {};
const voice = (from, kind, channels) => registerProcessor('dk-' + kind, class extends AudioWorkletProcessor {
  constructor(o) {
    super();
    const { seed, values } = o.processorOptions; this.run = from[kind](seed); told[kind] = values; this.o = []; this.live = true;
    this.port.onmessage = e => { if (e.data) Object.assign(told, e.data); else this.live = false; };
  }
  process(_, outputs) {
    const { o } = this;
    for (let c = 0; c < channels; c++) o[c] = outputs[c >> 1][c & 1];
    this.run(o, o[0].length, told[kind]);
    return this.live;
  }
});
${Object.entries(NODES).map(([k, [, ch, from]]) => `voice(${from}, '${k}', ${ch});`).join('\n')}
registerProcessor('dk-limit', class extends AudioWorkletProcessor {
  constructor(o) { super(); this.run = K.limiter(o.processorOptions.ceiling); this.live = true; this.port.onmessage = () => { this.live = false; }; }
  process(inputs, outputs) {
    const a = inputs[0], b = outputs[0];
    if (a.length === 2) this.run(a, b, b[0].length);
    return this.live;
  }
});`;

/** Resolves to false when this browser or page has no AudioWorklet or forbids loading one.
 *  `folder` holds a copy of the source (worklet.js, written by art/audio/worklet.mjs) for pages that only run files of their own. */
export async function loadWorklet(ctx: BaseAudioContext, folder?: string): Promise<boolean> {
  if (!ctx.audioWorklet || typeof AudioWorkletNode === 'undefined') return false;
  const source = workletSource(), blob = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
  try {
    for (const url of [blob, 'data:text/javascript;charset=utf-8,' + encodeURIComponent(source), ...(folder ? [folder + 'worklet.js'] : [])]) {
      try { await ctx.audioWorklet.addModule(url); return true; } catch { /* a content policy may allow only one of them */ }
    }
    return false;
  } finally { URL.revokeObjectURL(blob); }
}

export interface KernelNode { node: AudioWorkletNode; set(values: Float32Array): void; stop(): void }

/** What the voices of a context are to do goes to them as one message, once whoever tells them is done.  As AudioParams, 77 of them, the browser would fill and copy
 *  each one anew for every block, 375 times a second. */
interface Mail { port: MessagePort; news: Partial<Record<Name, Float32Array>> | null }
const mails = new WeakMap<BaseAudioContext, Mail>();

export function kernelNode(ctx: BaseAudioContext, kind: Name, seed: number): KernelNode {
  const [names, channels] = NODES[kind], last = quiet(names);
  const node = new AudioWorkletNode(ctx, 'dk-' + kind, {
    numberOfInputs: 0, numberOfOutputs: channels / 2, outputChannelCount: Array(channels / 2).fill(2), processorOptions: { seed, values: last },
  });
  const mail = mails.get(ctx) ?? { port: node.port, news: null }; mails.set(ctx, mail);
  return {
    node,
    set(values) {
      let same = true; for (let i = 0; i < last.length; i++) if (values[i] !== last[i]) { last[i] = values[i]; same = false; } if (same) return;
      if (!mail.news) { mail.news = {}; queueMicrotask(() => { mail.port.postMessage(mail.news); mail.news = null; }); } mail.news[kind] = last;
    },
    stop() { node.port.postMessage(0); node.disconnect(); },
  };
}

export const limiterNode = (ctx: BaseAudioContext, ceiling: number) => new AudioWorkletNode(ctx, 'dk-limit', {
  numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2], channelCount: 2, channelCountMode: 'explicit', processorOptions: { ceiling },
});
