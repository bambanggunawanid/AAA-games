/** What appears in the middle of the picture and goes again by itself, and the quiet line of news at the top. */
import { flag, h, shown, text } from './dom.ts';
import { watch } from './diff.ts';
import { crashLine, type Input } from './format.ts';
import type { GameUi, UiModel } from './types.ts';

const calm = matchMedia('(prefers-reduced-motion: reduce)');

export function createMessages() {
  const big = h('strong'), small = h('span'), setBig = text(big), setSmall = text(small);
  const flash = h('div', { class: 'message flash' }, big, small);
  const crashBig = h('strong'), crashSmall = h('span'), crashText = text(crashBig), crashHint = text(crashSmall), crash = h('div', { class: 'message crash' }, crashBig, crashSmall), crashed = flag(crash, 'on');
  const count = h('div', { class: 'count' }), setCount = text(count);
  const film = h('p', { class: 'film' }, h('i'), 'Filming'), filming = shown(film), stats = h('p', { class: 'stats' }), setStats = text(stats), hasStats = shown(stats);
  const news = h('div', { class: 'news' }), top = h('div', { class: 'top' }, stats, film, news);
  const live = h('div', { class: 'hidden', role: 'status', 'aria-live': 'polite' });
  const el = h('div', { class: 'messages' }, top, flash, crash, count, live);
  const speak = (t: string) => { live.textContent = t; };
  /** What stands in the middle of the picture just now: how far down, how wide in letters, until when. */
  const spot = { until: 0, bottom: 0, letters: 0 };

  /** In quickly, stay, out softly. A new message simply takes the place of the old one. */
  function show(e: HTMLElement, ms: number, from: Keyframe, letters = 0): void {
    if (letters) { spot.until = performance.now() + ms - 150; spot.bottom = e.getBoundingClientRect().bottom; spot.letters = letters; }
    for (const a of e.getAnimations()) a.cancel();
    const start = calm.matches ? { opacity: 0 } : { opacity: 0, ...from }, still = { opacity: 1, transform: 'none', scale: '1' };
    e.animate([{ ...start, easing: 'cubic-bezier(.16,.8,.3,1)' }, { ...still, offset: Math.min(.4, 200 / ms) }, { ...still, offset: Math.max(.5, 1 - 260 / ms), easing: 'ease-out' }, { opacity: 0 }], { duration: ms });
  }

  /** Something more important comes up: what still stands there leaves at once. */
  function clear(e: HTMLElement): void {
    const opacity = Number(getComputedStyle(e).opacity);
    spot.until = 0;
    for (const a of e.getAnimations()) a.cancel();
    if (opacity) e.animate({ opacity: [opacity, 0] }, { duration: 140, easing: 'ease-out' });
  }

  let was = '', wasHint = '', wasBy: Input = 'keys';
  const onCrash = watch((on: boolean) => { if (on) { clear(flash); speak(`${was}. ${crashSmall.textContent}`); } });
  const onRide = watch((on: boolean) => { if (!on) { clear(flash); clear(count); } });
  return {
    el, spot,
    update(m: UiModel, by: Input): void {
      const c = m.screen === 'ride' && !m.paused ? m.crash : null;
      if (c && (c.title !== was || c.hint !== wasHint || by !== wasBy)) {
        was = c.title; wasHint = c.hint; wasBy = by;
        crashText(was); crashHint(crashLine(wasHint, by));
      }
      onRide(m.screen === 'ride' && !m.paused); onCrash(!!c); crashed(!!c);
      filming(m.screen === 'ride' && m.hud.recording);
      hasStats(m.settings.showStats && m.stats !== ''); setStats(m.stats);
    },
    flash: ((text, sub = '', o = {}) => {
      setBig(text); setSmall(sub); flash.dataset.tone = o.tone ?? 'plain'; flash.classList.toggle('long', text.length > 16);
      show(flash, Math.max(700, o.ms ?? 1600), { transform: 'translateY(.7rem)' }, Math.max(text.length, sub.length / 2));
      speak(sub ? `${text}. ${sub}` : text);
    }) as GameUi['flash'],
    count(n: number): void {
      setCount(n > 0 ? String(n) : 'Go');
      show(count, n > 0 ? 950 : 1100, { scale: '1.12' }, n > 0 ? 5 : 10);
      speak(n > 0 ? String(n) : 'Go');
    },
    toast(t: string): void {
      const p = h('p', { role: 'status' }, t), ms = Math.max(4200, 1500 + 65 * t.length);     // long enough to read it twice
      news.append(p);
      while (news.children.length > 3) news.firstChild!.remove();
      show(p, ms, { transform: 'translateY(-.5rem)' });
      setTimeout(() => p.remove(), ms);
    },
  };
}
