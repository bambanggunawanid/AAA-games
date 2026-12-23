import { describe, expect, it } from 'vitest';
import { CHARACTERS } from '../../src/game/roster.ts';
import type { RaceSettings } from '../../src/net/types.ts';
import { face } from '../../src/ui/faces.ts';
import { forInput, phaseWords, planWords, rideWords, roomWords, share, wonWords } from '../../src/ui/format.ts';
import { nearest, palette, swatchesFor, type ColorPart } from '../../src/ui/palette.ts';
import { meant, type Deed, type Spot, type Zone } from '../../src/ui/thumbs.ts';

const settings = (s: Partial<RaceSettings> = {}): RaceSettings => ({ mode: 0, bots: 3, traffic: 1, time: 0, skills: true, rockets: false, open: false, ...s });

describe('words for rooms and rides', () => {
  it('says what the host has set', () => {
    expect(planWords(settings())).toBe('Race at sunset, with 3 rivals and some traffic. Skills on. The host decides.');
    expect(planWords(settings({ bots: 1, traffic: 0, time: 1, skills: false, rockets: true }))).toBe('Race at night, with 1 rival and no traffic. Skills off, rockets on the road. The host decides.');
    expect(planWords(settings({ mode: 1, bots: 5, traffic: 2, rockets: true }))).toBe('Against the aliens at sunset, with 5 aliens and busy traffic. Skills on. The host decides.');
    expect(planWords(settings({ bots: 0 }))).toContain('with no rivals');
  });
  it('describes an open room and the state it is in', () => {
    expect(roomWords({ riders: 1, mode: 0, time: 0 })).toBe('1 rider, race at sunset');
    expect(roomWords({ riders: 12, mode: 1, time: 1 })).toBe('12 riders, against the aliens at night');
    expect((['lobby', 'countdown', 'racing', 'results'] as const).map(phaseWords)).toEqual(['At the start', 'Starting', 'On the road', 'At the beach']);
  });
  it('names character and gear, and never a gear that character cannot ride', () => {
    expect(rideWords(2, 1)).toBe('Big Otto, wheel shoes');
    expect(rideWords(6, 0)).toBe('Zix, hoverboard');
    expect(rideWords(99, 0)).toBe('Dax, longboard');
  });
  it('says who won and fills the bars', () => {
    expect([wonWords('humans'), wonWords('aliens')]).toEqual(['Earth keeps the beach', 'The aliens take the beach']);
    expect([share(0), share(3), share(5), share(9)]).toEqual([0, .6, 1, 1]);
  });
});

describe('hints for the fighting keys', () => {
  it('names the control of the device in use', () => {
    expect(forInput('Press E to use Rails', 'keys')).toBe('Press E to use Rails');
    expect(forInput('Press E to use Rails', 'pad')).toBe('Press B to use Rails');
    expect(forInput('Press E to use Rails', 'touch')).toBe('Tap skill to use Rails');
    expect(forInput('Locked. X to fire', 'pad')).toBe('Locked. LB to fire');
    expect(forInput('Locked. X to fire', 'touch')).toBe('Locked. Tap rocket to fire');
    expect(forInput('Press Q to shove', 'pad')).toBe('Press X to shove');       // not turned into LB in a second round
  });
  it('leaves words alone that only look like keys', () => {
    expect(forInput('Hit a car and press everything', 'touch')).toBe('Hit a car and press everything');
    expect(forInput('Plan X is on', 'pad')).toBe('Plan X is on');
  });
});

describe('colours of a character', () => {
  it('starts with what the character wears, in place of the closest neighbour', () => {
    for (const c of CHARACTERS) for (const part of Object.keys(palette) as ColorPart[]) {
      const shelf = swatchesFor(c.id, part);
      expect(shelf[0].color).toBe(c.outfit[part]);
      expect(nearest(shelf, c.outfit[part])).toBe(0);
      expect(shelf.length).toBeLessThanOrEqual(10);                      // as many as fit into one row
      expect(new Set(shelf.map(s => s.color)).size).toBe(shelf.length);
    }
  });
  it('gives the aliens skins of their own', () => {
    const human = new Set(palette.skin.map(s => s.color));
    expect(swatchesFor(6, 'skin').some(s => human.has(s.color))).toBe(false);
    expect(swatchesFor(0, 'skin').filter(s => human.has(s.color)).length).toBeGreaterThan(5);
  });
});

describe('portraits', () => {
  it('has one of its own for everybody', () => {
    const all = CHARACTERS.map(c => face(c.id));
    expect(new Set(all).size).toBe(CHARACTERS.length);
    for (const f of all) { expect(f).toMatch(/^<svg[\s\S]*<\/svg>$/); expect(f).not.toMatch(/undefined|NaN/); }
  });
});

describe('the right thumb', () => {
  // the rings as they lie on a phone held sideways, in rem from the lower right corner of the riding buttons
  const at = <T>(what: T, right: number, bottom: number, d: number): Spot<T> => ({ what, x: -(right + d / 2), y: -(bottom + d / 2), r: d / 2 });
  const zones: Spot<Zone>[] = [at('tuck', .3, 7.4, 5.6), at('slide', 0, 0, 6.6), at('brake', 7.4, 0, 5)];
  const deeds: Spot<Deed>[] = [at('skill', 7, 6.1, 5), at('fire', 12.9, 5.7, 4.6), at('shove', 13.2, .2, 4.6)];
  it('finds every ring by its middle and its edge', () => {
    for (const s of [...zones, ...deeds]) for (let a = 0; a < 6.28; a += .3) expect(meant(s.x + Math.cos(a) * s.r * .97, s.y + Math.sin(a) * s.r * .97, zones, deeds)).toBe(s.what);
  });
  it('gives everything around slide and tuck to slide and tuck', () => {
    expect(meant(0, 0, zones, deeds)).toBe('slide');
    expect(meant(-3, -17, zones, deeds)).toBe('tuck');
  });
  it('does nothing dangerous for a thumb that lands far from everything', () => {
    expect(['tuck', 'slide', 'brake']).toContain(meant(-24, -5, zones, deeds));
    expect(['tuck', 'slide', 'brake']).toContain(meant(-14, -16, zones, deeds));
  });
  it('knows no deeds in a plain race', () => {
    expect(meant(deeds[0].x, deeds[0].y, zones, [])).not.toBe('skill');
  });
});
