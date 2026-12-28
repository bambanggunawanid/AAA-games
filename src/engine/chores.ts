/** Work that comes while the game is already running: models that are unpacked, pictures that are packed for the card, things that are put in their places. Whoever has some does it in slices and asks before each of
 *  them (`turn`); the engine says after every picture how much time there is (`picture`). So whatever arrives, and however slow the phone is, no picture waits longer for it than that. */
export interface Chores {
  /** Before a slice of work: at once while there is time, else after one of the next pictures. */ turn(): void | Promise<void>;
  /** The same before a slice that cannot be cut smaller and is long, like a texture on its way to the card: it gets a picture of its own. */ whole(): Promise<void>;
  /** Whether the time for this slice is over. */ readonly over: boolean;
  /** Before all this begins nobody waits: the loading screen is up. Set once the game runs. */ gentle: boolean;
  /** For what the game does itself in every picture, a little at a time: how much of `ms` it may take now. Half of it when somebody else waits, who then gets less, too. */ share(ms: number): number;
  /** A picture is on its way: `ms` can be spared until the next one. Returns what has been spent since it was asked last. */ picture(ms: number): number;
}

/** While nobody draws, for this long at least, there is nobody to be gentle to: the page is hidden, or it only loads. */
const ALONE = 250, FREE = 12;
export function createChores(clock: () => number = () => performance.now()): Chores {
  const line: (() => void)[] = []; let gentle = false, until = 0, since = -1, last = 0, spent = 0, drawn = -1e9, given = 0, timer: ReturnType<typeof setTimeout> | undefined;
  /** What the slice that is over has taken: up to the last time that its owner has asked for something. */
  const settle = (): void => { if (since >= 0) { spent += Math.max(0, last - since); since = -1; } }, next = (ms: number): void => { settle(); last = since = clock(); until = since + ms; line.shift()?.(); };
  const alone = (): void => { timer = undefined; if (!line.length) return; if (clock() - drawn >= ALONE) next(FREE); arm(); }, arm = (): void => { if (timer === undefined && line.length) timer = setTimeout(alone, clock() - drawn < ALONE ? ALONE : 0); };
  const wait = (): Promise<void> => { last = clock(); settle(); const p = new Promise<void>(ok => line.push(ok)); arm(); return p; };
  return {
    get gentle() { return gentle; }, set gentle(on) { gentle = on; if (!on) for (const ok of line.splice(0)) ok(); },
    get over() { last = clock(); return gentle && last >= until; },
    turn() { last = clock(); if (gentle && last >= until) return wait(); },
    async whole() { if (gentle) { await wait(); until = 0; } },
    share(ms) { given = line.length ? ms / 2 : 0; return ms - given; },
    picture(ms) { settle(); drawn = clock(); const was = spent; spent = 0; ms -= given; given = 0; if (line.length && ms > 0) next(ms); return was; },
  };
}
