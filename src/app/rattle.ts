/** What a fall sounds like, put together from the cues there are: the blow of a car, the first landing with everything that slides and clatters after it, later knocks, cloth on asphalt,
 *  and the board that goes its own way. Harder is louder, and only what is really hard sounds like metal. */
import type { Cue } from '../audio/types.ts';
import type { GameEvent } from '../game/types.ts';
import { smooth } from '../game/math.ts';

export interface Noise { cue: Cue; gain: number; x: number; y: number; z: number }
/** Somebody of whom nothing was heard for so long, ms, falls anew. */
const NEW = 1800;

export function createRattle() {
  const last = new Map<string, number>(), landed = new Set<string>();
  return {
    /** The noises of one event at race clock `ms`; none for everything that is no part of a fall. `alien`: whoever falls is one. */
    of(e: GameEvent, ms: number, alien = false): Noise[] {
      if (e.type !== 'thud' && e.type !== 'rasp' && e.type !== 'thrown') return [];
      const { x, y, z } = e, at = (cue: Cue, gain: number): Noise => ({ cue, gain, x, y, z }), was = last.get(e.id); if (was === undefined || ms - was > NEW || ms < was) landed.delete(e.id); last.set(e.id, ms);
      if (e.type === 'thrown') return e.hard > 5 ? [at(alien ? 'alien' : 'hurt', 0.7 + 0.3 * smooth(5, 20, e.hard))] : [];
      if (e.type === 'rasp') {
        const k = smooth(1.5, 14, e.slip) * (e.board ? 0.55 : 1); return k < 0.05 ? [] : [e.on === 'steel' ? at('rail', 0.12 + 0.3 * k) : e.on === 'soft' ? at('bush', 0.1 + 0.35 * k) : at('glove', 0.12 + 0.5 * k)];
      }
      const k = smooth(1.2, 11, e.hard);
      if (e.board) return e.on === 'steel' || e.on === 'car' ? [at('bump', 0.3 + 0.6 * k), at('rail', 0.1 + 0.35 * k)] : [e.on === 'soft' ? at('crack', 0.15 + 0.3 * k) : at(e.hard > 3.5 ? 'bump' : 'crack', 0.25 + 0.75 * k)];
      switch (e.on) {
        case 'car': return [at('shove', 0.7 + 1.1 * k), at('rail', 0.15 + 0.6 * k), ...(k > 0.35 ? [at('bump', 0.4 + 0.5 * k)] : [])];
        case 'steel': return [at('shove', 0.35 + 0.8 * k), at('rail', 0.25 + 0.75 * k)];
        case 'ground': case 'soft':
          // the sheet has one long landing: body, cloth, board. It fits once, after that there are only knocks
          if (e.hard > 2.4 && !landed.has(e.id)) { landed.add(e.id); return [at('crash', (e.on === 'soft' ? 0.35 : 0.5) + 0.7 * k), ...(e.on === 'soft' ? [at('bush', 0.25 + 0.4 * k)] : [])]; }
          return [at('shove', (e.on === 'soft' ? 0.15 : 0.22) + 0.8 * k)];
        default: return [at('shove', 0.4 + 0.9 * k), at('bump', 0.15 + 0.4 * k)];
      }
    },
    clear(): void { last.clear(); landed.clear(); },
  };
}
