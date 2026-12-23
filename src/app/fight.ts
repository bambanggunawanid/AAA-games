/** What the app says, plays and shows about skills, crates, shoves and the aliens. The simulation decides, this only tells. */
import type { Cue, GameAudio } from '../audio/types.ts';
import type { ArenaView, BotView, GameEvent } from '../game/types.ts';
import { SKILLS, characterOf, isAlien } from '../game/roster.ts';
import type { FightHud, GameUi } from '../ui/types.ts';

export type Team = 'humans' | 'aliens';
export const teamOf = (who: number): Team => (isAlien(who) ? 'aliens' : 'humans');
type Spot = { x: number; y: number; z: number };
interface Help {
  ui: GameUi; cue: GameAudio['cue']; rumble(strong: number, weak: number, ms: number): void;
  name(id: string): string; where(id: string): Spot | null;
  /** The drone was still there a moment ago. */
  droneLost(): boolean; alien(id: string): boolean;
}
const BLAST: Record<Extract<GameEvent, { type: 'blast' }>['kind'], Cue | null> = { rocket: 'explosion', plasma: 'plasma_hit', zap: 'plasma_hit', board: 'board_blast', quake: null };
const CRATE = { rocket: ['Rockets', '+3'], drone: ['Drone', 'It guards you and shoots back'], energy: ['Energy', ''] } as const;

/** True if the event was one of these. */
export function tell(e: GameEvent, h: Help): boolean {
  const me = (id: string) => id === 'me';
  switch (e.type) {
    case 'skill': h.cue(`skill_${e.skill}`, e); if (me(e.id)) { h.ui.flash(SKILLS[e.skill].name, '', { tone: 'good', ms: 900 }); h.rumble(0.3, 0.6, 160); } return true;
    case 'ready': h.cue('ready'); return true;
    case 'denied': h.cue('denied'); return true;
    case 'pickup': h.cue('pickup', e); h.ui.flash(CRATE[e.kind][0], CRATE[e.kind][1], { ms: 1100 }); return true;
    case 'locked': h.cue('lock'); return true;
    case 'fire': h.cue('rocket', h.where(e.id) ?? undefined); if (me(e.id)) h.rumble(0.7, 0.4, 180); else if (me(e.target)) h.ui.flash('Rocket', `From ${h.name(e.id)}. Dodge.`, { tone: 'bad', ms: 1300 }); return true;
    case 'shove': h.cue('shove', { ...(h.where(e.id) ?? {}), gain: e.hit ? 1 : 0.5 }); if (me(e.id)) h.rumble(e.hit ? 0.6 : 0.2, 0.3, 90); return true;
    case 'blast': { const c = BLAST[e.kind]; if (c) h.cue(c, e); return true; }
    case 'struck': {
      const own = me(e.by), points = own && e.points ? `+${e.points}` : '';
      if (e.out) { h.cue('board_blast', h.where(e.id) ?? undefined); if (own) h.ui.flash(`${e.name} is out`, points, { tone: 'good', ms: 1700 }); else h.ui.toast(`${h.name(e.by)} took ${e.name} out`); }
      else if (own) h.ui.flash(e.how === 'shove' ? `Shoved ${e.name}` : `Hit ${e.name}`, points, { tone: 'good', ms: 1100 });
      if (h.alien(e.id)) h.cue('alien', h.where(e.id) ?? undefined); return true;
    }
    case 'hurt': h.cue('hurt'); h.rumble(0.9, 0.7, 260); return true;
    case 'blocked': { const shield = h.droneLost(); h.cue('blocked'); if (shield || e.how === 'rocket') h.ui.flash(e.how === 'rocket' ? (shield ? 'Rocket stopped' : 'Rocket dodged') : 'Blocked', shield ? 'The drone took it' : '', { tone: 'good', ms: 1000 }); return true; }
    case 'ufo': h.cue('ufo_arrive', h.where('ufo') ?? undefined); if (e.on) h.ui.flash('The mothership', 'Keep off the marked spots', { tone: 'bad', ms: 2200 }); return true;
    default: return false;
  }
}

/** Shots and marked spots are heard when they first appear. */
export function createEar(cue: GameAudio['cue']) {
  const shots = new Set<string>(), spots = new Map<string, boolean>();
  return {
    listen(a: ArenaView, me: Spot): void {
      const now = new Set<string>(); for (const s of a.shots) { now.add(s.id); if (!shots.has(s.id) && s.kind !== 'rocket' && Math.hypot(s.x - me.x, s.z - me.z) < 160) cue(s.kind, s); } shots.clear(); for (const id of now) shots.add(id);
      const seen = new Set<string>(); for (const s of a.strikes) { const k = `${Math.round(s.x * 4)},${Math.round(s.z * 4)}`; seen.add(k); const burns = s.fire > 0, was = spots.get(k); if (was === undefined) cue('beam_warn', s); else if (burns && !was) cue('beam_fire', s); spots.set(k, burns); } for (const k of spots.keys()) if (!seen.has(k)) spots.delete(k);
    },
    clear(): void { shots.clear(); spots.clear(); },
  };
}

/** What the display shows of it; null in a plain race. */
export function fightHud(a: ArenaView, bots: readonly BotView[], who: number, may: { skill: boolean; shove: boolean }, along: number, color: (id: string) => number, locate: (id: string) => { x: number; y: number } | null, name: (id: string) => string): FightHud {
  const lock = a.lock, at = lock && locate(lock.id), foes: FightHud['foes'] = [];
  for (const b of bots) if (b.maxHp > 0) foes.push({ id: b.id, name: b.name, hp: b.hp, max: b.maxHp, color: color(b.id), ahead: b.state.s > along });
  return { canSkill: may.skill, canShove: may.shove, energy: a.energy, skill: SKILLS[characterOf(who).skill].name, active: a.skill?.left ?? 0, ammo: a.ammo, drone: a.drone, fuel: a.fuel, hurt: a.hurt, lock: lock && at ? { x: at.x, y: at.y, hold: lock.hold, name: name(lock.id) } : null, foes, warn: a.strikes.length > 0 };
}
