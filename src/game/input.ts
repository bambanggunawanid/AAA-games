/** Keyboard, gamepad and touch as one set of controls. The only file in src/game that knows about the browser. */
import type { Controls } from './types.ts';
import { clamp } from './math.ts';
import { rampSteer } from './keys.ts';

export type Command = 'restart' | 'clip' | 'hud' | 'pause' | 'mute' | 'confirm' | 'lamp';
export type Device = 'keys' | 'pad' | 'touch';

export interface Input {
  /** Always the same object, refreshed by update(). */
  readonly controls: Controls;
  /** What the player used last, for the wording of hints. */
  readonly device: Device;
  /** False in menus: nothing steers and no key is kept from the page, commands still arrive. */
  active: boolean;
  /** Once a frame, before the session. Returns the commands given since the last call. */
  update(dt: number): readonly Command[];
  /** Values of the touch controls, null when no finger is down. */
  touch(c: Partial<Controls> | null): void;
  /** Shakes the gamepad if it can, or the phone in the hands. 0..1 each. */
  rumble(strong: number, weak: number, ms: number): void;
  release(): void;
  dispose(): void;
}

type Deed = 'skill' | 'shove' | 'fire';
type Key = 'left' | 'right' | 'up' | 'down' | 'slide' | Deed;
/** Riding keys by their place on the keyboard, so W A S D works on every layout. */
const RIDE: Record<string, Key> = {
  ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right', ArrowUp: 'up', KeyW: 'up', ArrowDown: 'down', KeyS: 'down', Space: 'slide',
  KeyE: 'skill', KeyK: 'skill', KeyQ: 'shove', KeyJ: 'shove', KeyX: 'fire', KeyL: 'fire',
};
/** Commands by what is printed on the key. */
const COMMANDS: Record<string, Command> = { r: 'restart', c: 'clip', h: 'hud', m: 'mute', p: 'pause', t: 'lamp', escape: 'pause', enter: 'confirm' };
const PAD_COMMANDS: [number, Command][] = [[9, 'pause'], [8, 'restart'], [3, 'clip'], [11, 'lamp'], [0, 'confirm']];
const PAD_DEEDS: [number, Deed][] = [[1, 'skill'], [2, 'shove'], [4, 'fire']], DEEDS: readonly Deed[] = ['skill', 'shove', 'fire'];
const DEAD = 0.12;

const typing = (e: Event) => { const t = e.target as HTMLElement | null; return !!t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName ?? '')); };

/** The gamepads of the browser. Nearly everybody has none, and then it is asked twice a second and not in every picture. */
export function gamepads(ask: () => ArrayLike<Gamepad | null> = () => globalThis.navigator?.getGamepads?.() ?? []): () => ArrayLike<Gamepad | null> {
  const none: (Gamepad | null)[] = []; let rest = 0;
  return () => { if (rest-- > 0) return none; const list = ask(); for (let i = 0; i < list.length; i++) if (list[i]) { rest = 0; return list; } rest = 25; return none; };
}
export function createInput(target: EventTarget, pads: () => ArrayLike<Gamepad | null> = gamepads(), first: Device = 'keys', phone?: (strong: number, weak: number, ms: number) => void): Input {
  const controls: Controls = { steer: 0, tuck: false, brake: false, slide: false, skill: false, shove: false, fire: false }, finger: Controls = { ...controls };
  const held: Record<Key, Set<string>> = { left: new Set(), right: new Set(), up: new Set(), down: new Set(), slide: new Set(), skill: new Set(), shove: new Set(), fire: new Set() };
  const hit = new Set<Key>(), given: Command[] = [], out: Command[] = [], padWas = new Set<number>();
  /** The button that chose something in a menu is still down: it is not the slide yet. */
  let stale = false;
  let device: Device = first, active = true, steer = 0, pad: Gamepad | null = null;

  const release = () => { for (const k of Object.values(held)) k.clear(); hit.clear(); };
  function down(e: Event): void {
    const k = e as KeyboardEvent;
    if (typing(e) || k.ctrlKey || k.metaKey || k.altKey) return;
    const ride = RIDE[k.code];
    if (ride) {
      if (!active) return;
      e.preventDefault();                                      // the page must not scroll, a focused button must not click
      if (!k.repeat) { held[ride].add(k.code); hit.add(ride); device = 'keys'; }
      return;
    }
    const print = /^[a-z]$/i.test(k.key) || k.key.length > 1 ? k.key.toLowerCase() : k.code.replace(/^Key/, '').toLowerCase();
    const c = COMMANDS[print];
    if (c && !k.repeat) { given.push(c); if (e.isTrusted) device = 'keys'; }          // the pause button on the glass sends its key by script
  }
  function up(e: Event): void {
    const k = e as KeyboardEvent, ride = RIDE[k.code];
    if (ride) held[ride].delete(k.code);
    if (k.key === 'Meta') release();                           // macOS sends no keyup for keys held together with command
  }
  const page = globalThis.window as EventTarget | undefined, hide = () => { if (globalThis.document?.hidden) release(); };
  target.addEventListener('keydown', down); target.addEventListener('keyup', up); target.addEventListener('blur', release);
  page?.addEventListener('blur', release); globalThis.document?.addEventListener('visibilitychange', hide);

  function readPad(): { steer: number; tuck: boolean; brake: boolean; slide: boolean } | null {
    pad = null;
    const list = pads();
    for (let i = 0; i < list.length; i++) if (list[i]?.connected) { pad = list[i]; break; }
    if (!pad) { padWas.clear(); return null; }
    const press = (i: number, from = 0.5) => (pad!.buttons[i]?.value ?? 0) > from || (pad!.buttons[i]?.pressed ?? false);
    for (const [i, c] of PAD_COMMANDS) if (press(i)) { if (!padWas.has(i)) { padWas.add(i); given.push(c); device = 'pad'; } } else padWas.delete(i);
    for (const [i, d] of PAD_DEEDS) if (press(i)) { if (!padWas.has(i)) { padWas.add(i); if (active) hit.add(d); device = 'pad'; } } else padWas.delete(i);
    if (!press(0)) stale = false;
    const x = pad.axes[0] ?? 0, a = Math.max(0, Math.abs(x) - DEAD) / (1 - DEAD - 0.04);
    const stick = press(14) ? -1 : press(15) ? 1 : Math.sign(x) * Math.min(1, 0.6 * a + 0.4 * a * a * a);          // fine around the middle
    const c = { steer: stick, tuck: press(7, 0.25) || press(12), brake: press(6, 0.25) || press(13), slide: (press(0) && !stale) || press(5) };
    if (c.steer !== 0 || c.tuck || c.brake || c.slide) device = 'pad';
    return c;
  }

  return {
    controls, get device() { return device; },
    get active() { return active; }, set active(on) { if (on !== active) { active = on; stale = on; release(); steer = 0; } },
    update(dt) {
      // a tap that began and ended between two frames still counts for one
      const on = (k: Key) => held[k].size > 0 || hit.has(k), p = readPad();
      steer = rampSteer(steer, (on('right') ? 1 : 0) - (on('left') ? 1 : 0), clamp(dt, 0, 0.1));
      let s = steer;
      if (p && Math.abs(p.steer) > Math.abs(s)) s = p.steer;
      if (Math.abs(finger.steer) > Math.abs(s)) s = finger.steer;
      controls.steer = active ? clamp(s, -1, 1) : 0;
      controls.tuck = active && (on('up') || !!p?.tuck || finger.tuck);
      controls.brake = active && (on('down') || !!p?.brake || finger.brake);
      controls.slide = active && (on('slide') || !!p?.slide || finger.slide);
      for (const d of DEEDS) controls[d] = active && hit.has(d);                // once per press, however long it is held
      hit.clear();
      out.length = 0; out.push(...given); given.length = 0;
      return out;
    },
    touch(c) {
      finger.steer = c?.steer ?? 0; finger.tuck = c?.tuck ?? false; finger.brake = c?.brake ?? false; finger.slide = c?.slide ?? false;
      for (const d of DEEDS) { const on = c?.[d] ?? false; if (on && !finger[d] && active) hit.add(d); finger[d] = on; }
      if (c) device = 'touch';
    },
    rumble(strong, weak, ms) {
      if (device === 'touch') phone?.(strong, weak, ms);
      if (device !== 'pad' || !pad) return;
      const motor = (pad as { vibrationActuator?: { playEffect?(t: string, o: object): Promise<unknown> } }).vibrationActuator;
      motor?.playEffect?.('dual-rumble', { duration: ms, strongMagnitude: clamp(strong, 0, 1), weakMagnitude: clamp(weak, 0, 1) }).catch(() => {});
    },
    release,
    dispose() {
      target.removeEventListener('keydown', down); target.removeEventListener('keyup', up); target.removeEventListener('blur', release);
      page?.removeEventListener('blur', release); globalThis.document?.removeEventListener('visibilitychange', hide); release();
    },
  };
}
