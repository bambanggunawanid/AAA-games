import { describe, expect, it } from 'vitest';
import type { AudioFrame } from '../../src/audio/types.ts';
import { PLACE, RIDE } from '../../src/audio/dsp.ts';
import { placeValues, rideMix, rideValues, scrape, timeRate, volumeGain, windHz, windLevel, windSide, type MusicMix } from '../../src/audio/mapping.ts';
import { createWalls } from '../../src/audio/walls.ts';
import { blank } from './scenes.ts';

const frame = (o: Partial<AudioFrame> = {}): AudioFrame => ({ ...blank(), ...o });
const ride = (o: Partial<AudioFrame> = {}, glove = 0) => { const v = rideValues(frame(o), 1, glove, new Float32Array(RIDE.length)); return Object.fromEntries(RIDE.map((k, i) => [k, v[i]])); };
const db = (x: number) => 20 * Math.log10(x);

describe('wind', () => {
  it('grows with speed to the power of 2.2', () => {
    expect(windLevel(27, 0, 0)).toBeCloseTo(1); expect(db(windLevel(20, 0, 0) / windLevel(10, 0, 0))).toBeCloseTo(13.25, 1); expect(windLevel(0, 0, 0)).toBe(0);
  });
  it('is smaller and lower in a tuck and nearly gone in a wake', () => {
    expect(db(windLevel(20, 1, 0) / windLevel(20, 0, 0))).toBeCloseTo(-6, 0); expect(windHz(20, 1, 0)).toBeLessThan(windHz(20, 0, 0));
    expect(db(windLevel(20, 0, 1) / windLevel(20, 0, 0))).toBeLessThan(-15); expect(windHz(27, 0, 0)).toBeGreaterThan(windHz(10, 0, 0) * 1.8);
  });
  it('moves to the other ear when the head turns', () => {
    const l = (fx: number, fz: number) => ({ x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 20, fx, fy: 0, fz });
    expect(Math.abs(windSide(l(0, 1)))).toBeLessThan(0.25);
    expect(windSide(l(0.6, 0.8))).toBeGreaterThan(0.5) ; expect(windSide(l(-0.6, 0.8))).toBeLessThan(-0.5);
  });
});

describe('ride values', () => {
  it('names one surface at a time and keeps every value finite', () => {
    for (const s of ['asphalt', 'gravel', 'grass', 'concrete'] as const) { const v = ride({ surface: s, speed: 15 }); expect(v.asphalt + v.gravel + v.grass + v.concrete).toBe(1); expect(v[s]).toBe(1); }
    for (const o of [{ speed: 1e9 }, { speed: -5 }, { slide: 7 }, { lean: -9 }, { crouch: 4, draft: 9 }]) for (const x of Object.values(ride(o))) { expect(Number.isFinite(x)).toBe(true); expect(Math.abs(x)).toBeLessThan(1e4); }
  });
  it('is silent in the air and after a fall, apart from the wind', () => {
    expect(ride({ speed: 20, slide: 1, grounded: false })).toMatchObject({ contact: 0, slide: 0 }); expect(ride({ speed: 20, slide: 1, crashed: true })).toMatchObject({ contact: 0, slide: 0, flap: 0 }); expect(ride({ speed: 20, grounded: false }).wind).toBeGreaterThan(0.3);
  });
  it('gives the place its sea, trees and grass', () => {
    const v = (o: Partial<AudioFrame>) => Object.fromEntries(PLACE.map((k, i) => [k, placeValues(frame(o), 1, new Float32Array(PLACE.length))[i]]));
    expect(v({ sea: 1, trees: 0 }).sea).toBe(1); expect(v({ sea: 0, trees: 0 }).field).toBe(1); expect(v({ sea: 0, trees: 1 }).field).toBeLessThan(0.4);
  });
});

describe('glove', () => {
  it('scrapes from the cue until the slide is over', () => {
    const hand = scrape(), slide = frame({ speed: 15, slide: 0.7 }), up = frame({ speed: 15 });
    expect(hand(slide, false)).toBe(0); expect(hand(slide, true)).toBe(1); for (let i = 0; i < 100; i++) expect(hand(slide, false)).toBe(1);
    let n = 0; while (hand(up, false)) n++; expect(n / 60).toBeGreaterThan(0.1); expect(n / 60).toBeLessThan(0.3); expect(hand(slide, false)).toBe(0);
  });
  it('lifts in a crash', () => { const hand = scrape(); hand(frame({ speed: 15, slide: 1 }), true); expect(hand(frame({ speed: 15, slide: 1, crashed: true }), false)).toBe(0); });
});

describe('music', () => {
  const mix = (o: Partial<AudioFrame> | null) => rideMix(o && frame(o), {} as MusicMix);
  it('adds stems with speed and with a tuck', () => {
    const slow = mix({ speed: 2 }), mid = mix({ speed: 12 }), fast = mix({ speed: 24 }), tuck = mix({ speed: 14, crouch: 1 });
    expect(slow.guitar).toBeLessThan(0.2); expect(slow.lead).toBe(0); expect(slow.drums).toBeGreaterThan(0.75); expect(mid.guitar).toBeGreaterThan(0.6); expect(fast.lead).toBeGreaterThan(0.7); expect(tuck.lead).toBeGreaterThan(mix({ speed: 14 }).lead + 0.4);
  });
  it('ducks and darkens in a slide, and leaves a dull tail after a crash', () => {
    const roll = mix({ speed: 20 }), slide = mix({ speed: 20, slide: 0.9 }), crash = mix({ speed: 5, crashed: true });
    expect(slide.level).toBeLessThan(roll.level * 0.7); expect(slide.cutoff).toBeLessThan(1500); expect(roll.cutoff).toBeGreaterThan(18000); expect(crash.cutoff).toBeLessThan(300);
  });
});

describe('time and volume', () => {
  it('slows sound less than the picture and never stops it', () => { expect(timeRate(1)).toBe(1); expect(timeRate(0.28)).toBeGreaterThan(0.4); expect(timeRate(0.28)).toBeLessThan(0.6); expect(timeRate(0)).toBeGreaterThanOrEqual(0.15); });
  it('is balanced at the default sliders', () => { expect(volumeGain('master', 0.8)).toBeCloseTo(1, 2); expect(volumeGain('effects', 1)).toBe(1); expect(volumeGain('music', 0.5)).toBe(1); for (const k of ['master', 'effects', 'music'] as const) { expect(volumeGain(k, 0)).toBe(0); expect(volumeGain(k, 5)).toBe(volumeGain(k, 1)); } });
});

describe('rock walls', () => {
  const n = 600, track = { cols: { x: Array(n).fill(0), z: Array.from({ length: n }, (_, i) => i), flags: Array.from({ length: n }, (_, i) => (i > 200 && i < 300 ? 8 : i > 400 && i < 500 ? 24 : 0)) } };
  const go = (z: number, fz = 1) => { const w = createWalls(track); let r = w(0, z, 0, fz, 0.016); for (let i = 0; i < 200; i++) r = w(0, z, 0, fz, 0.016); return r; };
  it('hears the cutting on its side, also when riding back', () => {
    expect(go(100)).toMatchObject({ left: 0, right: 0 }); expect(go(250).left).toBeCloseTo(1); expect(go(250).right).toBeCloseTo(0); expect(go(250, -1).right).toBeCloseTo(1); expect(go(450).left + go(450).right).toBeCloseTo(2);
  });
  it('stays open without a track', () => expect(createWalls(null)(5, 5, 0, 1, 0.016)).toMatchObject({ left: 0, right: 0 }));
});
