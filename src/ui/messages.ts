/** What appears in the middle of the picture and goes again by itself, and the quiet line of news at the top. */
import { flag, h, shown, text } from './dom.ts';
import { watch } from './diff.ts';
import { forInput, type Input } from './format.ts';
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

  /** In quickly, stay, out softly. A new message simply takes the place of the old one. */
  function show(e: HTMLElement, ms: number, from: Keyframe): void {
    for (const a of e.getAnimations()) a.cancel();
    const start = calm.matches ? { opacity: 0 } : { opacity: 0, ...from }, still = { opacity: 1, transform: 'none', scale: '1' };
    e.animate([{ ...start, easing: 'cubic-bezier(.16,.8,.3,1)' }, { ...still, offset: Math.min(.4, 200 / ms) }, { ...still, offset: Math.max(.5, 1 - 260 / ms), easing: 'ease-out' }, { opacity: 0 }], { duration: ms });
  }

  const onCrash = watch((m: UiModel['crash']) => { if (m) for (const a of flash.getAnimations()) a.cancel(); });
  return {
    el,
    update(m: UiModel, by: Input): void {
      const c = m.screen === 'ride' && !m.paused ? m.crash : null;
      if (c) {
        const go = by === 'touch' ? 'Tap to ride on' : by === 'pad' ? 'A to ride on' : 'Space to ride on';
        if (crashText(c.title) || !crash.classList.contains('on')) speak(`${c.title}. ${forInput(c.hint, by)}`);
        crashHint(/ride on|ride again/i.test(c.hint) ? forInput(c.hint, by) : `${forInput(c.hint, by).replace(/[.\s]*$/, '')}. ${go}`);
      }
      onCrash(m.crash); crashed(!!c);
      filming(m.screen === 'ride' && m.hud.recording);
      hasStats(m.settings.showStats && m.stats !== ''); setStats(m.stats);
    },
    flash: ((text, sub = '', o = {}) => {
      setBig(text); setSmall(sub); flash.dataset.tone = o.tone ?? 'plain';
      show(flash, Math.max(700, o.ms ?? 1600), { transform: 'translateY(.7rem)' });
      speak(sub ? `${text}. ${sub}` : text);
    }) as GameUi['flash'],
    count(n: number): void {
      setCount(n > 0 ? String(n) : 'Go');
      show(count, n > 0 ? 950 : 1100, { scale: '1.12' });
      speak(n > 0 ? String(n) : 'Go');
    },
    toast(t: string): void {
      const p = h('p', { role: 'status' }, t);
      news.append(p);
      while (news.children.length > 3) news.firstChild!.remove();
      show(p, 4200, { transform: 'translateY(-.5rem)' });
      setTimeout(() => p.remove(), 4200);
    },
  };
}
