/** Who can ride, on what, and what each of them can do that nobody else can.
 *  Plain data, shared by the simulation, the interface, the renderer and the online layer. */
import type { Appearance } from '../net/types.ts';

export const Gear = { Board: 0, Shoes: 1, Jet: 2, Hover: 3 } as const;
export type GearId = 0 | 1 | 2 | 3;
export const GEAR: readonly { name: string; about: string }[] = [
  { name: 'Longboard', about: 'Slides through the bends and tucks down the straights' },
  { name: 'Wheel shoes', about: 'Strides up to speed and stops hard, but shakes earlier in a tuck' },
  { name: 'Jet board', about: 'Two jets behind the deck: tuck to burn fuel, stand up to refill' },
  { name: 'Hoverboard', about: 'Floats over gravel and grass and drifts wide in the bends' },
];

export type SkillId = 'wind' | 'glue' | 'quake' | 'dash' | 'bullet' | 'leap' | 'blink' | 'well';
/** `seconds` 0: it happens at once. */
export interface Skill { id: SkillId; name: string; about: string; seconds: number }
export const SKILLS: Record<SkillId, Skill> = {
  wind: { id: 'wind', name: 'Second wind', about: 'A burst of speed for three seconds', seconds: 3 },
  glue: { id: 'glue', name: 'Rails', about: 'The wheels hold any bend for four seconds', seconds: 4 },
  quake: { id: 'quake', name: 'Stomp', about: 'Slams the road, and everybody within ten metres loses balance', seconds: 0 },
  dash: { id: 'dash', name: 'Dash', about: 'Darts aside or ahead, untouchable for a moment', seconds: 0.5 },
  bullet: { id: 'bullet', name: 'Bullet', about: 'Five seconds of top speed with full grip in the tuck', seconds: 5 },
  leap: { id: 'leap', name: 'Jump jet', about: 'Leaps over cars, rivals and guard rails', seconds: 0 },
  blink: { id: 'blink', name: 'Blink', about: 'Gone here, back twenty metres down the road', seconds: 0 },
  well: { id: 'well', name: 'Gravity well', about: 'Drags back everybody ahead for three seconds', seconds: 3 },
};
/** The order is part of what travels between players: only add at the end. */
export const SKILL_IDS: readonly SkillId[] = ['wind', 'glue', 'quake', 'dash', 'bullet', 'leap', 'blink', 'well'];

/** 1 weak .. 5 strong; 3 is the rider the road was tuned for. */
export interface Stats { speed: number; grip: number; push: number; balance: number }
export type Outfit = Omit<Appearance, 'who' | 'gear'>;
export interface Character {
  id: number; name: string; title: string; about: string; team: 'human' | 'alien';
  model: string;                               // public/assets/models/<model>.glb
  stats: Stats; skill: SkillId;
  gears: readonly GearId[];                    // the first one is what this character is known for
  outfit: Outfit;
}

const HUMAN: readonly GearId[] = [0, 1, 2], ALIEN: readonly GearId[] = [3];
const first = (g: GearId): readonly GearId[] => [g, ...HUMAN.filter(x => x !== g)];
const outfit = (shirt: number, pants: number, helmet: number, shoes: number, skin: number, hair: number, board: number, wheels: number): Outfit => ({ shirt, pants, helmet, shoes, skin, hair, board, wheels });

/** The index is what travels between players: only add at the end. */
export const CHARACTERS: readonly Character[] = [
  { id: 0, name: 'Dax', title: 'The local', about: 'Knows every crack in this road.', team: 'human', model: 'rider_a', stats: { speed: 3, grip: 3, push: 3, balance: 3 }, skill: 'wind', gears: first(0), outfit: outfit(0xeee4d0, 0x4c6084, 0x2a2928, 0x8b5c37, 0xd5a580, 0x3f2d22, 0, 0xe4562a) },
  { id: 1, name: 'Mika', title: 'The carver', about: 'Has never met a bend that needed brakes.', team: 'human', model: 'rider_b', stats: { speed: 3, grip: 5, push: 3, balance: 2 }, skill: 'glue', gears: first(0), outfit: outfit(0x35555a, 0xb8a27c, 0xe8dcc4, 0x4a4441, 0xbd8a63, 0x5a3822, 2, 0x70b9a8) },
  { id: 2, name: 'Big Otto', title: 'The wrecking ball', about: 'Slow to start and impossible to stop.', team: 'human', model: 'rider_c', stats: { speed: 4, grip: 2, push: 2, balance: 5 }, skill: 'quake', gears: first(0), outfit: outfit(0xa8392a, 0x6a6247, 0x2b2b2b, 0x3a3532, 0xe0b090, 0x9a5a2e, 1, 0xf0b52f) },
  { id: 3, name: 'Pip', title: 'The street skater', about: 'Eight wheels, no board, no fear.', team: 'human', model: 'rider_d', stats: { speed: 2, grip: 4, push: 5, balance: 2 }, skill: 'dash', gears: first(1), outfit: outfit(0xf0b83a, 0x3b4f78, 0x59b7b0, 0xf1ece0, 0x8d5a3b, 0x241c1a, 3, 0xd98583) },
  { id: 4, name: 'Vance', title: 'The pro', about: 'Racing leathers, aero helmet, twelve trophies.', team: 'human', model: 'rider_e', stats: { speed: 5, grip: 3, push: 2, balance: 3 }, skill: 'bullet', gears: first(0), outfit: outfit(0x22305a, 0x22305a, 0xe9e4da, 0x26241f, 0xe6bd9d, 0x3a2c22, 1, 0x2e2d2c) },
  { id: 5, name: 'Nova', title: 'The test pilot', about: 'Bolted two jets to a longboard. It mostly works.', team: 'human', model: 'rider_f', stats: { speed: 4, grip: 3, push: 3, balance: 2 }, skill: 'leap', gears: first(2), outfit: outfit(0xd9682a, 0xd9682a, 0xf2efe6, 0x33302d, 0xf0d2ba, 0xa65c2d, 2, 0xe8dec8) },
  { id: 6, name: 'Zix', title: 'The scout', about: 'Three light years for a day at the beach.', team: 'alien', model: 'alien_a', stats: { speed: 4, grip: 3, push: 3, balance: 2 }, skill: 'blink', gears: ALIEN, outfit: outfit(0x2f3542, 0x2f3542, 0x7c5cff, 0x22262f, 0x86bfae, 0x22262f, 0, 0x7c5cff) },
  { id: 7, name: 'Brugg', title: 'The bruiser', about: 'Carries his own gravity.', team: 'alien', model: 'alien_b', stats: { speed: 3, grip: 3, push: 2, balance: 5 }, skill: 'well', gears: ALIEN, outfit: outfit(0x5b4a3a, 0x3f3a33, 0xff8a3c, 0x2b2824, 0x7d9a4c, 0x2b2824, 1, 0xff8a3c) },
];
export const characterOf = (who: number): Character => CHARACTERS[who] ?? CHARACTERS[0];
export const isAlien = (who: number): boolean => characterOf(who).team === 'alien';
/** The gear asked for if this character can ride it, otherwise the usual one. */
export const gearFor = (who: number, gear: number): GearId => { const g = characterOf(who).gears; return g.includes(gear as GearId) ? gear as GearId : g[0]; };
/** A character as they come out of the box. */
export const usualLook = (who: number): Appearance => { const c = characterOf(who); return { who: c.id, gear: c.gears[0], ...c.outfit }; };
