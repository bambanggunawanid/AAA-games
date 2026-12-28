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
  // how far down is told once the page is laid out anyway; asked at once it would be laid out twice in this picture
  const size = new ResizeObserver(([e]) => { spot.bottom = e.target.getBoundingClientRect().bottom; });
  /** What moves each of them now. Kept here, because a browser works out the style of the page before it hands out such a list. */
  const moving = new WeakMap<HTMLElement, Animation[]>(), halt = (e: HTMLElement) => { for (const a of moving.get(e) ?? []) a.cancel(); moving.delete(e); };

  /** In quickly, stay, out softly. A new message simply takes the place of the old one. */
  function show(e: HTMLElement, ms: number, from: Keyframe, letters = 0): void {
    if (letters) { spot.until = performance.now() + ms - 150; spot.letters = letters; size.disconnect(); size.observe(e); }
    halt(e);
    const start = calm.matches ? { opacity: 0 } : { opacity: 0, ...from }, still = { opacity: 1, transform: 'none', scale: '1' };
    moving.set(e, [e.animate([{ ...start, easing: 'cubic-bezier(.16,.8,.3,1)' }, { ...still, offset: Math.min(.4, 200 / ms) }, { ...still, offset: Math.max(.5, 1 - 260 / ms), easing: 'ease-out' }, { opacity: 0 }], { duration: ms })]);
  }

  /** Something more important comes up: what still stands there leaves at once. */
  function clear(e: HTMLElement): void {
    spot.until = 0; const on = moving.get(e); if (!on?.some(a => a.playState === 'running')) return halt(e);
    // laid over the movement that goes on below it, so it starts from whatever can be seen just now
    const out = e.animate({ opacity: 0 }, { duration: 140, easing: 'ease-out', fill: 'forwards' }); on.push(out); out.onfinish = () => { if (moving.get(e) === on) halt(e); };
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
