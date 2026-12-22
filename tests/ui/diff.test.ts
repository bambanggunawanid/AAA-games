import { describe, expect, it, vi } from 'vitest';
import { keyed, stepped, watch } from '../../src/ui/diff.ts';

describe('watch', () => {
  it('acts on the first value and on every change, not in between', () => {
    const apply = vi.fn(), set = watch(apply);
    expect([set(3), set(3), set(4), set(4), set(3)]).toEqual([true, false, true, false, true]);
    expect(apply.mock.calls.flat()).toEqual([3, 4, 3]);
  });
  it('takes undefined for a value and NaN for equal to itself', () => {
    const apply = vi.fn(), set = watch<number | undefined>(apply);
    set(undefined); set(undefined); set(NaN); set(NaN);
    expect(apply).toHaveBeenCalledTimes(2);
  });
});

describe('keyed', () => {
  interface Item { id: string; v: number }
  const setup = () => {
    const made: string[] = [], dropped: string[] = [], views = keyed<Item, { id: string; v: number }>(i => i.id, i => { made.push(i.id); return { id: i.id, v: 0 }; }, v => { dropped.push(v.id); });
    const seen: string[] = [];
    const run = (...items: Item[]) => { seen.length = 0; views(items, (view, item, i) => { view.v = item.v; seen.push(`${i}${view.id}${view.v}`); }); return seen.join(' '); };
    return { made, dropped, run };
  };
  it('makes a view once and reuses it when the order changes', () => {
    const { made, dropped, run } = setup(), a = { id: 'a', v: 1 }, b = { id: 'b', v: 2 };
    expect(run(a, b)).toBe('0a1 1b2');
    a.v = 5;                                          // the game changes its objects in place
    expect(run(b, a)).toBe('0b2 1a5');
    expect([made, dropped]).toEqual([['a', 'b'], []]);
  });
  it('drops what is gone and makes it anew when it comes back', () => {
    const { made, dropped, run } = setup(), a = { id: 'a', v: 1 }, b = { id: 'b', v: 2 }, c = { id: 'c', v: 3 };
    run(a, b); run(b, c); run(); run(a);
    expect(dropped).toEqual(['a', 'b', 'c']);
    expect(made).toEqual(['a', 'b', 'c', 'a']);
  });
});

describe('stepped', () => {
  it('hands out the same string for the same step', () => {
    const write = vi.fn((v: number) => `${v}px`), px = stepped(2, write);
    expect([px(10.1), px(9.9), px(10.3), px(-0.2)]).toEqual(['10px', '10px', '10.5px', '0px']);
    expect(write).toHaveBeenCalledTimes(3);
  });
});
