/** The DSP kernels as AudioWorklet nodes.  The processor source is a string built from the kernel function itself and loaded from a Blob
 *  or data URL, so it needs no extra file and also works in a sandboxed page. */
import { CAR_VOICES, MOVERS, PLACE, RIDE, RIDER_VOICES, kernels } from './dsp.ts';

const NODES = { ride: [RIDE, 4, 'K'], movers: [MOVERS, 2, 'H'], place: [PLACE, 2, 'H'] } as const;
type Name = keyof typeof NODES;

// The kernels stand there twice, for the full and for half the sample rate: one text for both would make the compiler mix up what it learns about them.
export const workletSource = () => `"use strict";
const K = (${kernels.toString()})(sampleRate, ${CAR_VOICES}, ${RIDER_VOICES});
const H = (${kernels.toString()})(sampleRate / 2, ${CAR_VOICES}, ${RIDER_VOICES}, 0.5);
const seed = o => (o.processorOptions && o.processorOptions.seed) || 1;
const voice = (from, kind, params, channels) => registerProcessor('dk-' + kind, class extends AudioWorkletProcessor {
  static get parameterDescriptors() { return params.map(name => ({ name, automationRate: 'k-rate', defaultValue: name === 'rate' ? 1 : 0 })); }
  constructor(o) {
    super();
    this.run = from[kind](seed(o)); this.p = new Float32Array(params.length); this.o = []; this.live = true;
    this.port.onmessage = () => { this.live = false; };
  }
  process(_, outputs, values) {
    const { p, o } = this;
    for (let i = 0; i < params.length; i++) p[i] = values[params[i]][0];
    for (let c = 0; c < channels; c++) o[c] = outputs[c >> 1][c & 1];
    this.run(o, o[0].length, p);
    return this.live;
  }
});
${Object.entries(NODES).map(([k, [params, ch, from]]) => `voice(${from}, '${k}', ${JSON.stringify(params)}, ${ch});`).join('\n')}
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

export function kernelNode(ctx: BaseAudioContext, kind: Name, seed: number): KernelNode {
  const [names, channels] = NODES[kind];
  const node = new AudioWorkletNode(ctx, 'dk-' + kind, {
    numberOfInputs: 0, numberOfOutputs: channels / 2, outputChannelCount: Array(channels / 2).fill(2), processorOptions: { seed },
  });
  const params = names.map(k => node.parameters.get(k)!), last = new Float32Array(names.length).fill(NaN);
  return {
    node,
    set(values) { for (let i = 0; i < params.length; i++) if (values[i] !== last[i]) params[i].value = last[i] = values[i]; },
    stop() { node.port.postMessage(0); node.disconnect(); },
  };
}

export const limiterNode = (ctx: BaseAudioContext, ceiling: number) => new AudioWorkletNode(ctx, 'dk-limit', {
  numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2], channelCount: 2, channelCountMode: 'explicit', processorOptions: { ceiling },
});
