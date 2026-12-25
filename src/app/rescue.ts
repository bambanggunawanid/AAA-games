/** What becomes of a page whose graphics card goes away, or whose driver refuses the picture: which way of drawing comes first at the next start, and whether the page starts again by itself. */
import { type Gpu, Unsupported } from '../engine/gpu.ts';
import type { Saved } from './store.ts';

type Card = Pick<Gpu, 'gl' | 'lost'>;
export interface Rescue {
  /** WebGL comes before WebGPU: on this phone, in this very browser, WebGPU has failed. */ readonly first: boolean;
  /** Looks after the card that was opened. `gone`: it is lost, and the page does not start again by itself. */ watch(card: Card, gone: () => void): void;
  /** WebGPU complains before the ride could begin. True if the page is about to start again, with WebGL then. */ other(): boolean;
  /** What has ended the loading: there is nothing to draw with, or the card and its driver, or the files. The page may be about to start again afterwards. */ why(e: unknown): Promise<'nothing' | 'driver' | 'files'>;
}
/** `over`: the page has nothing more to say, with a message on it or because it starts again. `leave` makes it so for the second reason. */
export interface Page { mobile: boolean; store: { data: Saved; save(): void }; over(): boolean; leave(): void }

/** What went wrong, in one short line for whoever tries a phone that nobody has tried yet. */
export const inShort = (e: unknown): string => { const t = String((e as Error)?.message ?? e).trim().split('\n')[0].replace(/^WebGL: /, ''); return t.length > 140 ? `${t.slice(0, 139)}…` : t; };

export function createRescue({ mobile, store, over, leave }: Page): Rescue {
  const { data } = store, agent = navigator.userAgent.slice(0, 400), first = mobile && data.webgl === agent; let card: Card | null = null;
  const remember = (what: string) => { if (data.webgl !== what) { data.webgl = what; store.save(); } };
  /** Phones lose their graphics card now and then, most of all in the background, and nothing of it can be brought back. So the page starts again as soon as somebody looks at it, but for each reason only once a minute. */
  function restart(reason: string): boolean {
    let last = 0; if (!mobile) return false; try { last = Number(sessionStorage.getItem(reason)); sessionStorage.setItem(reason, String(Date.now())); } catch { return false; } if (Date.now() - last < 60000) return false;
    leave(); const go = () => { if (!document.hidden) location.reload(); }; document.addEventListener('visibilitychange', go); setTimeout(go, 400); return true;                       // by then the store has written everything down
  }
  /** WebGPU is young on phones. Where it has failed, WebGL draws from the next start on, until the browser is another one. What happens while nobody looks is no failure: then phones take the card from everybody. */
  const other = (): boolean => { if (!mobile || card?.gl) return false; if (!document.hidden) remember(agent); return restart('duskline.other'); };
  return {
    first, other,
    watch(c, gone) {
      card = c; if (!c.gl) remember('');                                                                    // WebGL did not open, or that was another browser
      // no matter what for: a browser that ends the device by itself says 'destroyed', as if the page had asked for it
      void c.lost.then(() => { if (!over() && !other() && !restart('duskline.again')) gone(); });
    },
    async why(e) {
      if (e instanceof Unsupported) { if (first) remember(''); return 'nothing'; }                          // the next start tries everything again
      if (card) await Promise.race([card.lost, new Promise(ok => setTimeout(ok, 300))]);                    // a card that goes away may say so only after others have stumbled over it
      if (!/^(Error: )?shader|WebGL|GPU|pipeline/i.test(String(e))) return 'files'; if (over()) return 'driver';
      if (first && card?.gl) { remember(''); restart('duskline.other'); } else other(); return 'driver';     // WebGL was only there because WebGPU had failed once: better that than nothing
    },
  };
}
