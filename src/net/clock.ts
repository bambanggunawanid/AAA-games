/** How two clients agree on time when all they have is each other's latest presence.
 *
 *  Every presence carries the sender's performance.now().  For each peer a client keeps the smallest "arrival minus
 *  stamp" of the last 20 s, called transit: the difference of the two clocks plus the fastest trip.  It sends that
 *  number back.  With both numbers
 *
 *      offset = (their transit - my transit) / 2          round trip = their transit + my transit
 *
 *  This is the classic two-way exchange behind a minimum round trip filter, except that the best trip of each
 *  direction is chosen on its own.  One lucky message per direction is enough, and an echo that gets lost or
 *  replaced costs nothing because the next one says the same.  The error that remains is half of the difference
 *  between the fastest trips there and back; jitter and batching vanish from it.
 *
 *  Measured, first to last of six riders at the start signal, messages under way for 20 to 200 ms, ten races each:
 *      20 ms of jitter                            2 ms apart, at worst 2 ms
 *      60 ms of jitter, 5 % of updates lost       6 ms apart, at worst 11 ms
 *      30 ms of jitter, one way 10 ms slower      9 ms apart, at worst 12 ms
 *  and under 1 ms between browser windows on one machine.  tests/net/countdown.test.ts repeats this. */

/** Smallest value of the last `span` ms, kept in a few buckets.  Holds on to the last answer when nothing new comes. */
export function createFloor(span: number, buckets = 8) {
  const width = span / buckets, stamp = new Array<number>(buckets).fill(-Infinity), low = new Array<number>(buckets).fill(Infinity);
  let last = NaN;
  return {
    add(now: number, v: number): void {
      const n = Math.floor(now / width), i = ((n % buckets) + buckets) % buckets;
      if (stamp[i] !== n) { stamp[i] = n; low[i] = Infinity; }
      if (v < low[i]) low[i] = v;
    },
    get(now: number): number {
      const n = Math.floor(now / width);
      let min = Infinity;
      for (let i = 0; i < buckets; i++) if (stamp[i] > n - buckets && low[i] < min) min = low[i];
      return min === Infinity ? last : (last = min);
    },
    clear(): void { stamp.fill(-Infinity); low.fill(Infinity); last = NaN; },
  };
}

const GUESS = 40;                                        // ms one way, before the first echo
const STEP = 1500, STEP_TIME = 2000;                     // later than this for that long: a clock was stopped, start over

export interface PeerClock {
  heard(now: number, stamp: number): void;
  echoed(transit: number): void;
  /** What to send back; NaN until there is enough to be worth sending. */
  transit(now: number): number;
  /** Peer's clock minus mine. */
  offset(now: number): number;
  /** Round trip in ms, -1 while unknown. */
  roundTrip(now: number): number;
}

export function createPeerClock(): PeerClock {
  const floor = createFloor(20000);
  let theirs = NaN, count = 0, lateSince = NaN;
  const roundTrip = (now: number) => {
    const rtt = theirs + floor.get(now);
    return count > 2 && rtt > -20 && rtt < 6000 ? Math.max(0, rtt) : -1;
  };
  return {
    heard(now, stamp) {
      const v = now - stamp;
      // A laptop that slept comes back with a clock that stood still, and all its messages then look very late.
      if (v - floor.get(now) > STEP) {
        if (Number.isNaN(lateSince)) lateSince = now;
        else if (now - lateSince > STEP_TIME) { floor.clear(); count = 0; theirs = lateSince = NaN; }
      } else lateSince = NaN;
      floor.add(now, v); count++;
    },
    echoed(transit) { theirs = transit; },
    transit: (now) => count > 2 ? floor.get(now) : NaN,
    offset: (now) => roundTrip(now) >= 0 ? (theirs - floor.get(now)) / 2 : GUESS - floor.get(now),
    roundTrip,
  };
}

/** One step of `from` towards `to`, no longer than `most`. */
export const approach = (from: number, to: number, most: number): number => from + Math.max(-most, Math.min(most, to - from));
