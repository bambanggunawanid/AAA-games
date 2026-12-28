/** What is remembered between visits about the picture: one pace for WebGL, one for WebGPU, and nothing that makes no sense. */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { openStore } from '../../src/app/store.ts';

describe('the pace of the light picture', () => {
  afterEach(() => { vi.unstubAllGlobals(); });
  const keep = (what: unknown) => { let text = JSON.stringify(what); vi.stubGlobal('localStorage', { getItem: () => text, setItem: (_: string, v: string) => { text = v; } }); vi.stubGlobal('window', { setTimeout }); };
  it('comes back for the way of drawing it was found with', async () => {
    keep({}); const a = openStore(); expect(a.data.pace).toEqual({}); a.data.pace.gl = { fps: 30, pixels: 0.812, step: 1 }; a.save(); await new Promise(ok => setTimeout(ok, 300)); expect(openStore().data.pace).toEqual({ gl: { fps: 30, pixels: 0.812, step: 1 } });
  });
  it('is only believed when it can be true', () => { keep({ pace: { gl: { fps: 5, pixels: 1, step: 1 }, gpu: { fps: 60, pixels: 'all', step: 9 } } }); expect(openStore().data.pace).toEqual({}); keep({ step: 2, pace: 7 }); expect(openStore().data.pace).toEqual({}); expect(openStore().data.step).toBe(2); });
});
