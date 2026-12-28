/** For addInitScript of a page that draws with WebGL 2: asks after every single call whether WebGL has anything against it, and complains about what the web view of Android refuses although the rules allow it:
 *  a draw that reads the texture into which it draws, whatever the level; and about asking for some levels only, which drivers of phones forget when a shader fetches texels. Every complaint is an error in the console, once for each place in the code. Slow, for tests only; see --strict of play.mjs. */
export const strict = () => {
  const P = WebGL2RenderingContext.prototype, ask = P.getError, known = new Set(), units = Array.from({ length: 64 }, () => new Map()), samplers = new WeakMap(), parts = new WeakMap(); let unit = 0, program = null, draw = null, read = null, calls = 0;
  const say = what => { const from = (new Error().stack ?? '').split('\n').slice(3, 9).map(x => x.trim().replace(/^at /, '').replace(/https?:\/\/[^/]+\//, '').replace(/\?[^:)]*/, '')).join(' < '); if (!known.has(from)) { known.add(from); console.error(`strict: ${what} at ${from}`); } };
  const attach = (target, at, t) => { const f = target === P.READ_FRAMEBUFFER ? read : draw; if (f) { if (!parts.has(f)) parts.set(f, new Map()); parts.get(f).set(at, t); } };
  const before = { useProgram: p => { program = p; }, activeTexture: u => { unit = u - P.TEXTURE0; }, bindTexture: (target, t) => { units[unit].set(target, t); }, uniform1i: (at, u) => { if (at && program) { if (!samplers.has(program)) samplers.set(program, new Map()); samplers.get(program).set(at, u); } },
    bindFramebuffer: (target, f) => { if (target !== P.READ_FRAMEBUFFER) draw = f; if (target !== P.DRAW_FRAMEBUFFER) read = f; }, framebufferTexture2D: (target, at, _, t) => attach(target, at, t), framebufferTextureLayer: (target, at, t) => attach(target, at, t) };
  const loop = k => { const into = new Set([...parts.get(draw)?.values() ?? []].filter(Boolean)); if (into.size) for (const u of samplers.get(program)?.values() ?? []) for (const t of units[u].values()) if (into.has(t)) return say(`${k} reads the texture into which it draws`); };
  for (const [k, d] of Object.entries(Object.getOwnPropertyDescriptors(P))) if (typeof d.value === 'function' && !/^(getError|isContextLost|constructor)$/.test(k)) P[k] = function (...a) {
    if (k === 'texParameteri' && (a[1] === P.TEXTURE_BASE_LEVEL || a[1] === P.TEXTURE_MAX_LEVEL)) say('asks for some levels of a texture only'); before[k]?.(...a); if (/^draw(Arrays|Elements)/.test(k)) loop(k); const r = d.value.apply(this, a), e = ask.call(this); calls++; if (e && e !== P.CONTEXT_LOST_WEBGL) say(`${k}(${a.map(x => (x === null || typeof x !== 'object' ? x : x.constructor.name)).join(', ')}) gives 0x${e.toString(16)}`); return r;
  };
  // many draws with one call come from an extension: they have to obey the same rules
  const extension = P.getExtension; P.getExtension = function (n) {
    const x = extension.call(this, n); if (n !== 'WEBGL_multi_draw' || !x || x.asked) return x; x.asked = true;
    for (const k of Object.getOwnPropertyNames(Object.getPrototypeOf(x))) { const f = x[k]; if (/^multiDraw/.test(k) && typeof f === 'function') x[k] = (...a) => { loop(k); const r = f.apply(x, a), e = ask.call(this); calls++; if (e && e !== P.CONTEXT_LOST_WEBGL) say(`${k}(${a.map(v => (v === null || typeof v !== 'object' ? v : v.constructor.name)).join(', ')}) gives 0x${e.toString(16)}`); return r; }; } return x;
  };
  window.strictCalls = () => calls;
};
