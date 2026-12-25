/** The translator for browsers without WebGPU: tools/naga as WebAssembly. WGSL goes in; GLSL ES 3.00 and a list of what has to be bound come out. */

export interface Bound { name: string; group: number; binding: number }
/** A texture and the sampler it is read with; sg < 0: it is read without one. */
export interface Picture extends Bound { sg: number; sb: number }
export interface Stage { code: string; blocks: Bound[]; images: Picture[]; /** Wants the number of its first instance in `naga_vs_first_instance`. */ first: boolean }
export interface Translator {
  /** Reads and checks a shader. Throws what is wrong with it. */
  read(code: string): number;
  stage(shader: number, vertex: boolean, entry: string, constants?: Record<string, number>): Stage;
  forget(shader: number): void;
}
interface Exports { memory: WebAssembly.Memory; room(n: number): number; read(n: number): number; write(shader: number, stage: number, n: number): number; text(): number; size(): number; forget(shader: number): void }

export async function openTranslator(file: BufferSource): Promise<Translator> {
  const { instance } = await WebAssembly.instantiate(file as ArrayBuffer, {}) as WebAssembly.WebAssemblyInstantiatedSource, x = instance.exports as unknown as Exports, into = new TextEncoder(), out = new TextDecoder();
  // asked for first: the memory may move when it grows
  const put = (s: string) => { const b = into.encode(s), at = x.room(b.length); new Uint8Array(x.memory.buffer, at, b.length).set(b); return b.length; }, answer = () => out.decode(new Uint8Array(x.memory.buffer, x.text(), x.size()));
  return {
    read(code) { const s = x.read(put(code)); if (!s) throw new Error(answer()); return s; }, forget(s) { x.forget(s); },
    stage(s, vertex, entry, constants = {}) {
      if (!x.write(s, vertex ? 0 : 1, put([entry, ...Object.entries(constants).map(([k, v]) => `${k}=${v}`)].join('\n')))) throw new Error(`${entry}: ${answer()}`);
      const all = answer(), end = all.indexOf('\n\n'), lines = all.slice(0, end).split('\n').map(l => l.split(' ')), n = (w: string[], i: number) => Number(w[i]);
      return {
        code: all.slice(end + 2), first: lines.some(w => w[0] === 'first'), blocks: lines.filter(w => w[0] === 'block').map(w => ({ name: w[1], group: n(w, 2), binding: n(w, 3) })),
        images: lines.filter(w => w[0] === 'image').map(w => ({ name: w[1], group: n(w, 2), binding: n(w, 3), sg: n(w, 4), sb: n(w, 5) })),
      };
    },
  };
}
