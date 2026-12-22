/** `render(model)` runs every frame, so everything below only acts on change and allocates nothing while the picture is steady. */

/** Calls `apply` when the value differs from the last one. Returns whether it did. */
export function watch<T>(apply: (v: T) => void): (v: T) => boolean {
  let last: T | undefined, fresh = true;
  return v => {
    if (!fresh && Object.is(v, last)) return false;
    fresh = false; last = v; apply(v);
    return true;
  };
}

/** Keeps one view per item key: makes it when the key appears, reuses it, drops it when the key is gone. */
export function keyed<T, V>(key: (item: T) => string, make: (item: T) => V, drop: (view: V) => void) {
  const views = new Map<string, { view: V; seen: number }>();
  let stamp = 0;
  return (items: readonly T[], each: (view: V, item: T, index: number) => void): void => {
    stamp++;
    for (let i = 0; i < items.length; i++) {
      const k = key(items[i]);
      let slot = views.get(k);
      if (!slot) views.set(k, slot = { view: make(items[i]), seen: 0 });
      slot.seen = stamp;
      each(slot.view, items[i], i);
    }
    if (views.size > items.length) for (const [k, slot] of views) if (slot.seen !== stamp) { drop(slot.view); views.delete(k); }
  };
}

/** Strings for style values, made once per step. `texts(v)` hands back the same string for the same step. */
export function stepped(per: number, write: (v: number) => string): (v: number) => string {
  const made = new Map<number, string>();
  return v => {
    const i = Math.round(v * per);
    let s = made.get(i);
    if (s === undefined) made.set(i, s = write(i / per));
    return s;
  };
}
