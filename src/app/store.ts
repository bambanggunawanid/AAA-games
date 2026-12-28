/** What is remembered between visits. Storage may be closed (private windows, embedded pages), then it lasts for this visit. */
import type { Appearance } from '../net/types.ts';
import type { Settings } from '../ui/types.ts';
import { CHARACTERS, gearFor, isAlien } from '../game/roster.ts';
import { LOOKS, NICKNAMES } from './looks.ts';
import { cleanAddress } from './nearby.ts';
import type { Found } from '../engine/rhythm.ts';

export interface Saved { name: string; look: Appearance; settings: Settings; best: { timeMs: number | null; score: number }; learned: Record<string, number>; rides: number; unlocks: { rockets: boolean; aliens: boolean };
  /** In the Android app: the server on the internet that the player has typed, '' for whichever this build is made for. */ server?: string;
  /** How many aliens come alone: one more after every win, one less after a defeat. */ duel: number;
  /** This device draws better the light way; and the step of it that ran smoothly last time. */ light: boolean; step: number;
  /** The pace the light way had at the end, over WebGL and over WebGPU: the next visit begins with it. */ pace: { gl?: Found; gpu?: Found };
  /** The browser in which WebGPU has failed on this phone, '' for none. */ webgl: string }
const KEY = 'duskline.1';
const RANGE: Partial<Record<keyof Settings, [number, number]>> = { motionBlur: [0, 1], fov: [50, 90], master: [0, 1], effects: [0, 1], music: [0, 1], assist: [0, 1], shake: [0, 1], sharpness: [0, 1] };

function defaults(): Saved {
  const pick = <T,>(a: readonly T[]) => a[Math.floor(Math.random() * a.length)], lang = globalThis.navigator?.language ?? 'en-US';
  return {
    name: pick(NICKNAMES), look: { ...pick(LOOKS) }, best: { timeMs: null, score: 0 }, learned: {}, rides: 0, unlocks: { rockets: false, aliens: false }, duel: 4, light: false, step: 1, pace: {}, webgl: '',
    settings: { quality: 'auto', upscaling: 'auto', sharpness: 0.5, smooth: 60, motionBlur: 0.7, fov: 60, units: /-(US|GB|LR)$/.test(lang) || lang === 'en' ? 'mph' : 'kmh', master: 0.8, effects: 1, music: 0.5, assist: 0.35, shake: 0.5, showStats: false, buzz: true },
  };
}
/** Takes over what fits the present shape, so a file from an older version never breaks anything. */
function merge(o: Saved, raw: any): Saved {
  o.server = cleanAddress(raw?.server)?.at ?? '';
  if (typeof raw !== 'object' || !raw) return o;
  if (typeof raw.name === 'string' && raw.name.trim()) o.name = raw.name.slice(0, 16);
  for (const k of Object.keys(o.look) as (keyof Appearance)[]) if (Number.isInteger(raw.look?.[k]) && raw.look[k] >= 0 && raw.look[k] <= 0xffffff) (o.look as any)[k] = raw.look[k];
  o.unlocks = { rockets: raw.unlocks?.rockets === true, aliens: raw.unlocks?.aliens === true };
  if (Number.isInteger(raw.duel) && raw.duel >= 3 && raw.duel <= 7) o.duel = raw.duel;
  o.light = raw.light === true; if (Number.isInteger(raw.step) && raw.step >= 0 && raw.step <= 3) o.step = raw.step; if (typeof raw.webgl === 'string') o.webgl = raw.webgl.slice(0, 400);
  for (const way of ['gl', 'gpu'] as const) { const x = raw.pace?.[way]; if (x?.fps >= 20 && x.fps <= 240 && x.pixels >= 0.1 && x.pixels <= 9 && Number.isInteger(x.step) && x.step >= 0 && x.step <= 3) o.pace[way] = { fps: x.fps, pixels: x.pixels, step: x.step, ...(x.rest >= 0.1 && x.rest <= 20 ? { rest: x.rest } : {}) }; }
  if (raw.look?.who === undefined && raw.look?.body === 1) o.look.who = 1;                  // from before there were characters
  if (o.look.who >= CHARACTERS.length || (isAlien(o.look.who) && !o.unlocks.aliens)) o.look.who = 0;
  o.look.gear = gearFor(o.look.who, o.look.gear); o.look.board &= 3;
  for (const k of Object.keys(o.settings) as (keyof Settings)[]) {
    const v = raw.settings?.[k], r = RANGE[k]; if (typeof v !== typeof o.settings[k]) continue;
    if (r) { if (Number.isFinite(v)) (o.settings as any)[k] = Math.min(r[1], Math.max(r[0], v)); } else if (k === 'quality' ? /^(auto|least|low|medium|high|ultra)$/.test(v) : k === 'units' ? /^(mph|kmh)$/.test(v) : k === 'upscaling' ? /^(auto|native|quality|balanced|performance)$/.test(v) : k === 'smooth' ? v === 30 || v === 60 || v === 120 : true) (o.settings as any)[k] = v;
  }
  // from before there was a light way of drawing: tablets and phones start again with the picture that suits them
  if (raw.light === undefined && globalThis.matchMedia?.('(pointer: coarse)').matches) o.settings.quality = 'auto';
  if (Number.isFinite(raw.best?.timeMs) && raw.best.timeMs > 20000) o.best.timeMs = raw.best.timeMs;
  if (Number.isFinite(raw.best?.score)) o.best.score = Math.max(0, raw.best.score);
  for (const [k, v] of Object.entries(raw.learned ?? {})) if (Number.isFinite(v)) o.learned[k] = v as number;
  if (Number.isFinite(raw.rides)) o.rides = raw.rides;
  return o;
}
export function openStore(): { data: Saved; save(): void } {
  let raw: unknown = null; try { raw = JSON.parse(localStorage.getItem(KEY) ?? 'null'); } catch { /* start fresh */ }
  const data = merge(defaults(), raw); let due = 0;
  return { data, save() { if (due) return; due = window.setTimeout(() => { due = 0;
    // another open tab may have ridden a better time or beaten the aliens meanwhile: what can only grow is never taken back
    try {
      const old = merge(defaults(), JSON.parse(localStorage.getItem(KEY) ?? 'null')), b = data.best; if (old.best.timeMs !== null) b.timeMs = Math.min(old.best.timeMs, b.timeMs ?? Infinity); b.score = Math.max(old.best.score, b.score);
      data.unlocks.rockets ||= old.unlocks.rockets; data.unlocks.aliens ||= old.unlocks.aliens; data.rides = Math.max(data.rides, old.rides); for (const [k, v] of Object.entries(old.learned)) data.learned[k] = Math.max(v, data.learned[k] ?? 0);
    } catch { /* nothing readable there */ }
    try { localStorage.setItem(KEY, JSON.stringify(data)); } catch { /* lasts for this visit */ } }, 250); } };
}
