/** The Android app around the page: what the game asks of the phone, and what the phone tells the game. The other end is android/app/src/main/java, App.java and
 *  MainActivity.java. In a browser there is no app, and nothing in here does anything. */
import type { UiModel } from '../ui/types.ts';

/** `DusklineApp`: the app puts it into the page before anything of the page runs. */
export interface Phone {
  version(): string; ready(): void; edges(): string; screen(name: string): void; frames(aim: number): void; buzz(ms: number, strength: number): void; share(text: string): void; store(): void;
  clipOpen(name: string, type: string): boolean; clipPart(base64: string): boolean; clipDone(): void;
}
export interface Host {
  /** The page runs inside the app. */ readonly app: boolean; readonly version: string;
  /** Every frame, after the interface has been drawn: the phone hears what is on the screen when that changes. */
  watch(m: UiModel): void;
  /** A knock in the hand, as a gamepad would shake: 0..1 each. */
  buzz(strong: number, weak: number, ms: number): void;
  /** Puts a filmed clip into the gallery. */
  save(name: string, clip: Blob): Promise<{ ok: boolean; text: string }>;
  /** Android's share sheet. */
  share(text: string): void;
  /** The store page of the web view. */
  store(): void;
}

/** Bytes handed over at a time. They travel as text, a third longer, and the ride goes on in between. */
const PIECE = 384 * 1024;
/** Strength and length for a motor in a phone. Gamepads have a heavy and a light one, a phone has one that has to do for both. */
export const knock = (strong: number, weak: number, ms: number): [ms: number, strength: number] => [Math.round(Math.min(500, Math.max(10, ms))), Math.round(255 * Math.min(1, Math.max(0.12, strong, weak * 0.6)))];
/** "left,top,right,bottom" in CSS pixels, as the app measures them. */
export const edges = (t: string): number[] => { const e = t.split(',').map(x => Math.max(0, Math.min(200, Number(x) || 0))); return e.length === 4 ? e : [0, 0, 0, 0]; };

export function createHost(at: typeof globalThis & { DusklineApp?: Phone; dusklineBack?(): boolean; dusklineEdges?(t: string): void; dusklineClip?(saved: boolean): void } = globalThis): Host {
  const phone = at.DusklineApp; let screen = '', aim = 0, shown = false, filing: ((saved: boolean) => void) | null = null;
  if (phone) {
    const root = document.documentElement.style, SIDES = ['l', 't', 'r', 'b'];
    at.dusklineEdges = t => { edges(t).forEach((v, i) => root.setProperty(`--cut-${SIDES[i]}`, `${v}px`)); }; at.dusklineEdges(phone.edges());
    at.dusklineClip = saved => { filing?.(saved); filing = null; };
    // the back button is Escape. false: there is nothing to go back to, and the app makes room for whatever was there before
    at.dusklineBack = () => {
      const view = document.querySelector<HTMLElement>('.dk')?.dataset.view; if (!view || /^(loading|unsupported|title)$/.test(view)) return false;
      for (const type of ['keydown', 'keyup']) (document.activeElement ?? document.body).dispatchEvent(new KeyboardEvent(type, { key: 'Escape', code: 'Escape', bubbles: true, cancelable: true })); return true;
    };
  }
  return {
    app: !!phone, version: phone?.version() ?? '',
    watch(m) {
      if (!phone) return; const now = m.screen === 'ride' && m.paused ? 'paused' : m.screen;
      if (now !== screen) phone.screen(screen = now); if (m.settings.smooth !== aim) phone.frames(aim = m.settings.smooth);
      if (!shown) { shown = true; requestAnimationFrame(() => requestAnimationFrame(() => phone.ready())); }                     // two frames later the letters really stand there
    },
    buzz(strong, weak, ms) { phone?.buzz(...knock(strong, weak, ms)); },
    async save(name, clip) {
      const no = { ok: false, text: 'The clip was not saved' }; if (!phone || filing || !phone.clipOpen(name, clip.type.split(';')[0])) return no;
      for (let i = 0; i < clip.size; i += PIECE) {
        const text = await new Promise<string>((ok, bad) => { const r = new FileReader(); r.onload = () => ok(String(r.result)); r.onerror = bad; r.readAsDataURL(clip.slice(i, i + PIECE)); }).catch(() => '');
        if (!text || !phone.clipPart(text.slice(text.indexOf(',') + 1))) return no;
      }
      const saved = await new Promise<boolean>(ok => { filing = ok; phone.clipDone(); }); return saved ? { ok: true, text: 'Clip saved to the gallery' } : no;
    },
    share(text) { phone?.share(text); }, store() { phone?.store(); },
  };
}
export const host = createHost();
