/** Work that comes while the game is already running: models that are unpacked, pictures that are packed for the card, things that are put in their places. Whoever has some does it in slices and asks before each of
 *  them (`turn`); the engine says after every picture how much time there is (`picture`). So whatever arrives, and however slow the phone is, no picture waits longer for it than that.
 *  A slice that has taken more than it should, because it could not be cut or the phone is slow, is paid back: the next pictures get less until the mean is right again. */
export interface Chores {
  /** Before a slice of work: at once while there is time, else after one of the next pictures. */ turn(): void | Promise<void>;
  /** The same before a slice that cannot be cut smaller and is long, like a texture on its way to the card: it gets a picture of its own. */ whole(): Promise<void>;
  /** Whether the time for this slice is over. */ readonly over: boolean; /** Whether somebody waits for a turn. */ readonly waiting: boolean;
  /** Before all this begins nobody waits: the loading screen is up. Set once the game runs. */ gentle: boolean;
  /** For what the game does itself in every picture, a little at a time: `work` runs if there is time, and hears how much. No more than `ms`, and half of it when somebody else waits, who then gets less, too.
   *  True while there is more to do, which `work` returns. */ also(ms: number, work: (ms: number) => boolean): boolean;
  /** A picture is on its way: `ms` can be spared until the next one. Returns what has been spent since it was asked last. */ picture(ms: number): number;
}

/** While nobody draws, for this long at least, there is nobody to be gentle to: the page is hidden, or it only loads. */
const ALONE = 250, FREE = 12;
/** More than this many ms nobody has to pay back. */ const DEEP = 24;
export function createChores(clock: () => number = () => performance.now()): Chores {
  const line: (() => void)[] = []; let gentle = false, until = 0, since = -1, last = 0, spent = 0, drawn = -1e9, able = Infinity, mine = 0, debt = 0, wanted = false, timer: ReturnType<typeof setTimeout> | undefined;
  /** What the slice that is over has taken: up to the last time that its owner has asked for something. */
  const settle = (): void => { if (since >= 0) { spent += Math.max(0, last - since); since = -1; } }, next = (ms: number): void => { settle(); last = since = clock(); until = since + ms; line.shift()?.(); };
  const alone = (): void => { timer = undefined; if (!line.length) return; if (clock() - drawn >= ALONE) { able = Infinity; next(FREE); } arm(); }, arm = (): void => { if (timer === undefined && line.length) timer = setTimeout(alone, clock() - drawn < ALONE ? ALONE : 0); };
  const wait = (): Promise<void> => { last = clock(); settle(); const p = new Promise<void>(ok => line.push(ok)); arm(); return p; };
  return {
    get gentle() { return gentle; }, set gentle(on) { gentle = on; if (!on) for (const ok of line.splice(0)) ok(); },
    get over() { last = clock(); return gentle && last >= until; }, get waiting() { return line.length > 0; },
    turn() { last = clock(); if (gentle && last >= until) return wait(); },
    async whole() { if (gentle) { await wait(); until = 0; } },
    also(ms, work) { const room = Math.min(ms, able) * (line.length ? 0.5 : 1) - debt; wanted = true; if (room <= 0) return true; const t = clock(); wanted = work(room); mine += clock() - t; return wanted; },
    picture(ms) {
      settle(); drawn = clock(); const was = spent; debt = Math.min(DEEP, Math.max(0, debt + was + mine - able)); able = ms; spent = mine = 0;
      const room = ms * (wanted ? 0.5 : 1) - debt; wanted = false; if (line.length && room > 0) next(room); return was;
    },
  };
}
