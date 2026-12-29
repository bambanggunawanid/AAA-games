/** The Android app around the page: what the game asks of the phone, and what the phone tells the game. The other end is android/app/src/main/java, App.java and
 *  MainActivity.java. In a browser there is no app, and nothing in here does anything. */
import type { UiModel } from '../ui/types.ts';

/** `DusklineApp`: the app puts it into the page before anything of the page runs. */
export interface Phone {
  version(): string; ready(): void; edges(): string; screen(name: string): void; sound(on: boolean): void; frames(aim: number): void; buzz(ms: number, strength: number): void; share(text: string): void; store(): void;
  clipOpen(name: string, type: string): boolean; clipPart(base64: string): boolean; clipDone(): void;
}
export interface Host {
  /** The page runs inside the app. */ readonly app: boolean; readonly version: string;
  /** Every frame, after the interface has been drawn: the phone hears what is on the screen, and whether there is music, when that changes. */
  watch(m: UiModel, silent?: boolean): void;
  /** The game could use a screen that refreshes this often, although the player does not aim for so many pictures: 45 of them need 90, 40 need 120. The phone takes what it has. */
  refresh(rate: number): void;
  /** How much of the phone's speaker the game may use from now on: 1 all of it, 0 nothing (a call), between them while somebody else says a few words. `other`: the player has started the music
   *  of another app. The game is silent then until the next ride begins or goes on. */
  speaker(on: (share: number, other: boolean) => void): void;
  /** A knock in the hand, as a gamepad would shake: 0..1 each. */
  buzz(strong: number, weak: number, ms: number): void;
  /** Puts a filmed clip into the gallery. */
  save(name: string, clip: Blob): Promise<{ ok: boolean; text: string }>;
  /** The store page of the web view. */
  store(): void;
  /** Hands a text on: with Android's share sheet, or what the browser has for that. false: there is nothing of the kind. */
  share(text: string): Promise<boolean>;
}

/** Bytes handed over at a time. They travel as text, a third longer, and the ride goes on in between. */
const PIECE = 384 * 1024;
/** Strength and length for a motor in a phone. Gamepads have a heavy and a light one, a phone has one that has to do for both. */
export const knock = (strong: number, weak: number, ms: number): [ms: number, strength: number] => [Math.round(Math.min(500, Math.max(10, ms))), Math.round(255 * Math.min(1, Math.max(0.12, strong, weak * 0.6)))];
/** "left,top,right,bottom" in CSS pixels, as the app measures them. */
export const edges = (t: string): number[] => { const e = t.split(',').map(x => Math.max(0, Math.min(200, Number(x) || 0))); return e.length === 4 ? e : [0, 0, 0, 0]; };

export function createHost(at: typeof globalThis & { DusklineApp?: Phone; dusklineBack?(): boolean; dusklineEdges?(t: string): void; dusklineSound?(share: number): void; dusklineClip?(saved: boolean): void } = globalThis): Host {
  const phone = at.DusklineApp; let screen = '', aim = 0, fast = 0, shown = false, sings = false, lost = false, heard: (share: number, other: boolean) => void = () => {}, filing: ((saved: boolean) => void) | null = null;
  if (phone) {
    const root = document.documentElement.style, SIDES = ['l', 't', 'r', 'b'];
    at.dusklineEdges = t => { edges(t).forEach((v, i) => root.setProperty(`--cut-${SIDES[i]}`, `${v}px`)); }; at.dusklineEdges(phone.edges());
    at.dusklineSound = k => { lost = k < 0; heard(Math.max(0, k), lost); };
    at.dusklineClip = saved => { filing?.(saved); filing = null; };
    // the back button is Escape. false: there is nothing to go back to, and the app makes room for whatever was there before
    at.dusklineBack = () => {
      const view = document.querySelector<HTMLElement>('.dk')?.dataset.view; if (!view || /^(loading|unsupported|title)$/.test(view)) return false;
      for (const type of ['keydown', 'keyup']) (document.activeElement ?? document.body).dispatchEvent(new KeyboardEvent(type, { key: 'Escape', code: 'Escape', bubbles: true, cancelable: true })); return true;
    };
  }
  let shakes = 0, force = 0;
  return {
    app: !!phone, version: phone?.version() ?? '',
    watch(m, silent = false) {
      if (!phone) return; const now = m.screen === 'ride' && m.paused ? 'paused' : m.screen;
      const s = m.settings, on = now !== screen; if (on) phone.screen(screen = now); if (s.smooth !== aim) phone.frames(Math.max(aim = s.smooth, s.smooth === 60 ? fast : 0));
      // the game's own music needs the speaker for itself. Without it other music may go on, and the noises of the ride come on top
      const music = !silent && s.master > 0 && s.music > 0 && !/^(loading|unsupported)$/.test(m.screen); if (music !== sings || (music && lost && on && now === 'ride')) phone.sound?.(sings = music);
      if (!shown) { shown = true; requestAnimationFrame(() => requestAnimationFrame(() => phone.ready())); }                     // two frames later the letters really stand there
    },
    refresh(rate) { if (rate > fast) { fast = rate; if (phone && aim === 60) phone.frames(rate); } },
    speaker(on) { heard = on; },
    // a new knock ends the one before: a short one must not cut off a longer one that is as hard, as the first blow of a fall would do to the fall itself
    buzz(strong, weak, ms) { const [t, k] = knock(strong, weak, ms), now = performance.now(); if (!phone || (now + t < shakes && k <= force)) return; shakes = now + t; force = k; phone.buzz(t, k); },
    async save(name, clip) {
      const no = { ok: false, text: 'The clip was not saved' }; if (!phone || filing || !phone.clipOpen(name, clip.type.split(';')[0])) return no;
      for (let i = 0; i < clip.size; i += PIECE) {
        const text = await new Promise<string>((ok, bad) => { const r = new FileReader(); r.onload = () => ok(String(r.result)); r.onerror = bad; r.readAsDataURL(clip.slice(i, i + PIECE)); }).catch(() => '');
        if (!text || !phone.clipPart(text.slice(text.indexOf(',') + 1))) return no;
      }
      const saved = await new Promise<boolean>(ok => { filing = ok; phone.clipDone(); }); return saved ? { ok: true, text: 'Clip saved to the gallery' } : no;
    },
    store() { phone?.store(); },
    async share(text) { if (phone) { phone.share(text); return true; } if (!at.navigator?.share) return false; try { await at.navigator.share({ text }); return true; } catch (e) { return (e as Error).name === 'AbortError'; } },          // whoever closes the sheet has seen it
  };
}
export const host = createHost();
