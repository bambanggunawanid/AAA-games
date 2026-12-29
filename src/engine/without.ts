/** A picture without some of its parts, for the speed test (src/app/bench.ts): what a part costs is what a picture costs less without it.
 *  The engine draws as always, only into a list of commands that asks before every draw whether anybody wants it. So none of the parts knows about this, and nobody pays for it while nothing
 *  is left out. It goes by the names of passes and pipelines: whoever draws something new into the picture gives its pipeline a name that is found here, or it counts as the rest. */

/** Shadows are all that is drawn into shadow boxes; the others are what the lens sees. `leaves`: things that stand still and have holes, `riders`: whatever moves, cars and gulls included.
 *  `sea`: also what of it comes to light where the land is gone. `rest`: glass, wires, sparks, lamps. `passes`: nothing of what every picture does anew, not even the sky, though everything is prepared as if it were. */
export type Part = 'shadows' | 'things' | 'leaves' | 'riders' | 'ground' | 'sea' | 'grass' | 'rest' | 'passes';
export type Parts = ReadonlySet<Part>;

const KINDS: readonly [RegExp, Part | null][] = [[/^objects instg?c/, 'leaves'], [/^objects inst/, 'things'], [/^objects (dyn|skin)/, 'riders'], [/^(terrain|road|marks|ground|ring)/, 'ground'], [/^ocean/, 'sea'], [/^grass/, 'grass'], [/^sky/, null], [/./, 'rest']];
/** Passes that draw the world itself. All the others work on whole pictures and belong to every one of them. */
const WORLD = /^(picture|surfaces|forward|over)$/, SHADOWS = /shadow/, SCREEN = /^(to the screen|final)$/, DARK = { r: 0.082, g: 0.071, b: 0.102, a: 1 };
/** What is done anew for every picture, so that one may lack it and the next one is whole again. Work with any other name may be done once and for all, and whoever dropped that would leave a hole in the land. */
const ANEW = /shadow|^(picture|surfaces|forward|over|ao|ao blur|volume|light|temporal|tiles|tiles near|motion blur|bloom down|bloom up|glow (first|next|last|sum)|to the screen|final)$/, CHOICE = /^(cull|grass)$/;

const known = new Map<string, Part | null>();
/** What the pipeline of this name draws; null: the sky, which is behind everything. */
export function partOf(name: string): Part | null { let p = known.get(name); if (p === undefined) known.set(name, p = KINDS.find(([re]) => re.test(name))![1]); return p; }

let enc: GPUCommandEncoder, out: Parts, still = false, p: GPURenderPassEncoder | null = null, world = false, shade = false, kept = true;
const gone = (name: string) => { const k = partOf(name); return k !== null && out.has(k); };
const pass = {
  setPipeline(q: GPURenderPipeline) { kept = !!p && !shade && !(world && gone(q.label)); if (kept) p!.setPipeline(q); },
  setBindGroup(i: number, g: GPUBindGroup, at?: number[]) { if (at) p?.setBindGroup(i, g, at); else p?.setBindGroup(i, g); }, setVertexBuffer(i: number, b: GPUBuffer, at?: number, size?: number) { p?.setVertexBuffer(i, b, at, size); }, setIndexBuffer(b: GPUBuffer, f: GPUIndexFormat, at?: number, size?: number) { p?.setIndexBuffer(b, f, at, size); },
  draw(n: number, many?: number, first?: number, from?: number) { if (kept) p!.draw(n, many, first, from); }, drawIndexed(n: number, many?: number, first?: number, base?: number, from?: number) { if (kept) p!.drawIndexed(n, many, first, base, from); },
  drawIndirect(b: GPUBuffer, at: number) { if (kept) p!.drawIndirect(b, at); }, drawIndexedIndirect(b: GPUBuffer, at: number) { if (kept) p!.drawIndexedIndirect(b, at); },
  /** Recorded draws, each bundle of one kind (scene.ts gives them the names of their pipelines). */
  executeBundles(list: Iterable<GPURenderBundle>) { if (!p || shade) return; const some = world ? [...list].filter(b => !gone(b.label)) : list; p.executeBundles(some); },
  setViewport(x: number, y: number, w: number, h: number, near: number, far: number) { p?.setViewport(x, y, w, h, near, far); }, setScissorRect(x: number, y: number, w: number, h: number) { p?.setScissorRect(x, y, w, h); }, setBlendConstant(c: GPUColor) { p?.setBlendConstant(c); }, setStencilReference(v: number) { p?.setStencilReference(v); },
  end() { p?.end(); p = null; },
};
/** Stands in for the work of compute shaders while nothing is drawn. */
const idle = { setPipeline() { /* nobody computes */ }, setBindGroup() { /* nor binds */ }, dispatchWorkgroups() { /* nor starts */ }, dispatchWorkgroupsIndirect() { /* anything */ }, end() { /* and there it ends */ } };
const list = {
  beginRenderPass(d: GPURenderPassDescriptor) {
    const name = d.label ?? ''; world = WORLD.test(name); shade = out.has('shadows') && SHADOWS.test(name); kept = true;
    if (!out.has('passes') || !ANEW.test(name)) p = enc.beginRenderPass(d);
    // WebGL leaves the last picture on the screen. WebGPU would show a black one, so there at least the screen gets a colour
    else { p = null; if (!still && SCREEN.test(name)) enc.beginRenderPass({ label: name, colorAttachments: [...d.colorAttachments].map(a => a && { view: a.view, loadOp: 'clear' as const, storeOp: 'store' as const, clearValue: DARK }) }).end(); }
    return pass;
  },
  beginComputePass: (d?: GPUComputePassDescriptor) => (out.has('passes') && CHOICE.test(d?.label ?? '') ? idle : enc.beginComputePass(d)),
  copyTextureToTexture(a: GPUTexelCopyTextureInfo, b: GPUTexelCopyTextureInfo, size: GPUExtent3DStrict) { if (!out.has('passes')) enc.copyTextureToTexture(a, b, size); },
  copyBufferToBuffer(a: GPUBuffer, at: number, b: GPUBuffer, to: number, n: number) { enc.copyBufferToBuffer(a, at, b, to, n); }, copyTextureToBuffer(a: GPUTexelCopyTextureInfo, b: GPUTexelCopyBufferInfo, size: GPUExtent3DStrict) { enc.copyTextureToBuffer(a, b, size); }, copyBufferToTexture(a: GPUTexelCopyBufferInfo, b: GPUTexelCopyTextureInfo, size: GPUExtent3DStrict) { enc.copyBufferToTexture(a, b, size); },
  clearBuffer(b: GPUBuffer, at?: number, size?: number) { enc.clearBuffer(b, at, size); }, resolveQuerySet(s: GPUQuerySet, first: number, n: number, b: GPUBuffer, at: number) { enc.resolveQuerySet(s, first, n, b, at); },
};
/** `e`, but without `parts`. It is always the same object: ask anew for every list of commands. `keeps`: the screen shows the last picture as long as nobody draws (WebGL). */
export function without(e: GPUCommandEncoder, parts: Parts, keeps: boolean): GPUCommandEncoder { enc = e; out = parts; still = keeps; p = null; return list as unknown as GPUCommandEncoder; }
