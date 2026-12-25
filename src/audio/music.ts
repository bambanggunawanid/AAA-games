/** The band.  Title and ride are seamless loops, the results are played once.  The ride has three stems that share one clock:
 *  drums and bass, guitars, lead and pads; the riding decides how much of each is heard. */
import { calm, fader } from './desk.ts';
import type { MusicMix } from './mapping.ts';

export type Mood = 'off' | 'title' | 'ride' | 'results';
export interface Loop { files: string[]; rates?: number[]; start: number; length: number; bpm: number }
export interface Book { title: Loop; ride: Loop; results: { start: number; length: number; downbeat: number } }

/** A decoded file and the silence that the decoder left in front of it (s). */
export interface Tape { buffer: AudioBuffer; late: number }

interface Deck { kind: Mood; sources: AudioBufferSourceNode[]; stems: GainNode[]; gain: GainNode; pos: number; beat: number }

export function createMusic(ctx: BaseAudioContext, out: AudioNode, book: Book, load: (file: string, rate?: number) => Promise<Tape | null>, short: () => Promise<Tape | null>, keep = true) {
  // Two gentle low-passes in a row: a slide or a crash closes them like a door.
  const door = [0, 1].map(() => { const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.Q.value = 0.6; f.frequency.value = 20000; return f; }), level = ctx.createGain();
  door[0].connect(door[1]).connect(level).connect(out);
  const cut = door.map(f => fader(ctx, calm(f.frequency), 0.09)), levelTo = fader(ctx, level.gain, 0.12);
  const ready: { [k in 'title' | 'ride']?: Promise<(Tape | null)[]> } = {};
  const fetchAll = (k: 'title' | 'ride') => { if (!keep) delete ready[k === 'title' ? 'ride' : 'title']; return ready[k] ??= Promise.all(book[k].files.map((f, i) => load(f, book[k].rates?.[i]))); };
  let want: Mood = 'off', turn = 0, deck: Deck | null = null, playing: Mood = 'off', stems: ((v: number) => void)[] = [], last = 0, rate = 1, sent = 1, after = Infinity;

  const leave = (d: Deck | null, when: number, tau: number) => {
    if (!d) return;
    d.gain.gain.cancelScheduledValues(when); d.gain.gain.setTargetAtTime(0, when, tau);
    for (const s of d.sources) s.stop(when + tau * 8);
    d.sources[0].onended = () => d.gain.disconnect();
  };

  function open(k: 'title' | 'ride', tapes: (Tape | null)[], fadeIn: number, loud: number, lead: number): void {
    const { start, length, bpm } = book[k], now = ctx.currentTime + 0.03, gain = ctx.createGain(), d: Deck = { kind: k, sources: [], stems: [], gain, pos: -lead, beat: 60 / bpm };
    gain.gain.setValueAtTime(fadeIn ? 0 : loud, now); if (fadeIn) gain.gain.setTargetAtTime(loud, now, fadeIn);
    gain.connect(k === 'ride' ? door[0] : level);
    for (const t of tapes) {
      const g = ctx.createGain(); d.stems.push(g); g.connect(gain); if (!t) continue;
      const s = ctx.createBufferSource(), one = start + t.late; s.buffer = t.buffer; s.loop = true; s.loopStart = one; s.loopEnd = one + length; s.playbackRate.value = rate;
      s.connect(g); s.start(now, one - lead); d.sources.push(s);
    }
    if (!d.sources.length) { gain.disconnect(); return; }
    last = now; deck = d; playing = k; after = Infinity;
    stems = k === 'ride' ? d.stems.map((g, i) => { g.gain.value = i ? 0 : 0.85; return fader(ctx, g.gain, i ? 0.5 : 0.25); }) : [];
    sent = rate;
  }

  async function go(mood: Mood): Promise<void> {
    const mine = ++turn; want = mood; after = Infinity;
    if (mood === playing) return;
    if (mood === 'off') { leave(deck, ctx.currentTime, 0.3); deck = null; playing = 'off'; return; }
    if (mood === 'results') {
      const t = await short(); if (mine !== turn) return;
      // The ride ends on its next beat, the resolution starts there with its upbeat just before.
      const { start, length, downbeat } = book.results, now = ctx.currentTime, beat = deck ? deck.beat / rate : 0, gone = deck ? (((deck.pos + (now - last) * rate) % deck.beat + deck.beat) % deck.beat) / rate : 0;
      let at = deck ? now + beat - gone : now + downbeat + 0.05;
      while (deck && at - downbeat < now + 0.02) at += beat;
      leave(deck, at - 0.03, 0.10); deck = null; playing = 'results'; stems = []; sent = rate;
      if (!t) { after = now + 1; return; }
      const s = ctx.createBufferSource(), gain = ctx.createGain(); s.buffer = t.buffer; s.playbackRate.value = rate; s.connect(gain).connect(level); s.start(at - downbeat, start + t.late, length);
      deck = { kind: 'results', sources: [s], stems: [], gain, pos: 0, beat: 1 }; after = at - downbeat + length - 1;
      return;
    }
    if (mood === 'title' && deck?.kind === 'title') { deck.gain.gain.setTargetAtTime(1, ctx.currentTime, 0.6); playing = 'title'; return; }      // it already runs under the results
    const quiet = playing === 'results' && mood === 'title', tapes = await fetchAll(mood); if (mine !== turn) return;
    leave(deck, ctx.currentTime + 0.03, mood === 'ride' ? 0.12 : 0.35); deck = null; playing = 'off';
    if (mood === 'ride') open('ride', tapes, 0, 1, 0.25); else open('title', tapes, quiet ? 1.2 : 0.35, 1, 0.28);      // both begin with their upbeat
  }

  return {
    go: (m: Mood) => void go(m),
    /** The line is crossed: the band ends together with the last chord, which is the cue `finish`.  If nothing else is asked for it soon plays on. */
    bow(): void { if (deck?.kind !== 'ride') return; turn++; leave(deck, ctx.currentTime + 0.1, 0.05); deck = null; playing = 'off'; stems = []; after = ctx.currentTime + 6; },
    /** Fetches a piece before it is needed. */
    prepare: (k: 'title' | 'ride') => fetchAll(k).then(() => {}),
    update(mix: MusicMix, tempo: number): void {
      const now = ctx.currentTime;
      if (deck && now > last) { deck.pos += (now - last) * rate; last = now; }
      rate = tempo;
      if (deck && Math.abs(tempo - sent) > 1e-3 * sent) { sent = tempo; for (const s of deck.sources) s.playbackRate.setTargetAtTime(tempo, now + 0.012, 0.03); }      // one moment for all stems, a little ahead, or they drift apart
      if (stems.length) { stems[0](mix.drums); stems[1]?.(mix.guitar); stems[2]?.(mix.lead); }
      for (const c of cut) c(mix.cutoff);
      levelTo(playing === 'ride' ? mix.level : 1);
      if (now > after && want === 'ride') void go('ride');
      if (now > after && want === 'results') {                                      // the title tune comes back softly under the table of results
        after = Infinity; const mine = turn;
        void fetchAll('title').then(t => { if (mine === turn && want === 'results') { deck = null; open('title', t, 1.6, 0.6, 0.28); playing = 'results'; } });
      }
    },
    get state() { return playing; },
    dispose() { leave(deck, ctx.currentTime, 0.01); deck = null; level.disconnect(); },
  };
}
export type Music = ReturnType<typeof createMusic>;
