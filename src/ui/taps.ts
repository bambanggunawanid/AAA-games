/** Fingers press buttons, however many of them are on the glass. A browser only makes a `click` out of a touch while no other finger is there, and only out of a short one. But whoever rides
 *  has a thumb on the glass nearly all the time, and a hand that holds a phone often touches its edge. So wherever no `click` would come, the finger presses what it has touched as it lifts. */
const SHORT = 300;                  // ms: every browser takes a touch that short for a click
const STILL = 14;                   // px a finger may wander and still mean the same button

export function createTaps(layer: HTMLElement, signal: AbortSignal): void {
  const began = new Map<number, { x: number; y: number; at: number }>(); let many = false;
  addEventListener('touchstart', e => {
    many = e.touches.length > 1; if (!many) began.clear();                    // the only one there: whatever was before is over
    for (const t of e.changedTouches) began.set(t.identifier, { x: t.clientX, y: t.clientY, at: e.timeStamp });
  }, { capture: true, passive: true, signal });
  addEventListener('touchend', e => {
    for (const t of e.changedTouches) {
      const b = began.get(t.identifier), key = t.target instanceof Element ? t.target.closest<HTMLElement>('button, input[type=radio]') : null; began.delete(t.identifier);
      if (!b || !key || !layer.contains(key) || !e.cancelable || (!many && e.timeStamp - b.at < SHORT)) continue;          // not cancelable: the finger is scrolling
      if (Math.hypot(t.clientX - b.x, t.clientY - b.y) > STILL || !key.contains(document.elementFromPoint(t.clientX, t.clientY))) continue;
      e.preventDefault(); key.click();                                        // the first makes sure that no click of the browser's own follows
    }
  }, { capture: true, passive: false, signal });
}
