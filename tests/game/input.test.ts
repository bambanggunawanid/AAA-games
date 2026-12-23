import { describe, expect, it } from 'vitest';
import { createInput } from '../../src/game/input.ts';
import { rampSteer } from '../../src/game/keys.ts';

const key = (t: EventTarget, type: 'keydown' | 'keyup', code: string, k = code, o: object = {}) => {
  const e = new Event(type, { cancelable: true }); Object.assign(e, { code, key: k, repeat: false, ctrlKey: false, metaKey: false, altKey: false, ...o }); t.dispatchEvent(e); return e;
};
const setup = () => { const t = new EventTarget(), pad = { connected: true, axes: [0, 0], buttons: Array.from({ length: 17 }, () => ({ value: 0, pressed: false })) }; const pads: unknown[] = [];
  return { t, pad, plug: () => pads.push(pad), input: createInput(t, () => pads as Gamepad[]) }; };

describe('keyboard', () => {
  it('ramps steering: about 90 ms in, 60 ms out, and a tap stays small', () => {
    let v = 0, t = 0; while (v < 1) { v = rampSteer(v, 1, 1 / 240); t += 1 / 240; } expect(t).toBeCloseTo(0.09, 2); t = 0; while (v > 0) { v = rampSteer(v, 0, 1 / 240); t += 1 / 240; } expect(t).toBeCloseTo(0.06, 2);
    v = rampSteer(rampSteer(0, 1, 1 / 60), 1, 1 / 60); expect(v).toBeLessThan(0.4); v = 1; t = 0; while (v > -1) { v = rampSteer(v, -1, 1 / 240); t += 1 / 240; } expect(t).toBeLessThan(0.16);
  });
  it('merges arrows, letters and space into controls', () => {
    const { t, input } = setup(); key(t, 'keydown', 'ArrowRight'); key(t, 'keydown', 'KeyW', 'w'); const e = key(t, 'keydown', 'Space', ' '); expect(e.defaultPrevented).toBe(true);
    for (let i = 0; i < 8; i++) input.update(1 / 60); expect(input.controls).toEqual({ steer: 1, tuck: true, brake: false, slide: true });
    key(t, 'keyup', 'ArrowRight'); key(t, 'keyup', 'KeyW', 'w'); key(t, 'keyup', 'Space', ' '); for (let i = 0; i < 8; i++) input.update(1 / 60); expect(input.controls).toEqual({ steer: 0, tuck: false, brake: false, slide: false });
  });
  it('does not lose a tap that is shorter than a frame', () => { const { t, input } = setup(); key(t, 'keydown', 'Space', ' '); key(t, 'keyup', 'Space', ' '); input.update(1 / 60); expect(input.controls.slide).toBe(true); input.update(1 / 60); expect(input.controls.slide).toBe(false); });
  it('gives every command once, also on other layouts, and leaves shortcuts and text fields alone', () => {
    const { t, input } = setup(); key(t, 'keydown', 'KeyR', 'r'); key(t, 'keydown', 'KeyR', 'r', { repeat: true }); key(t, 'keydown', 'Escape', 'Escape'); key(t, 'keydown', 'Semicolon', 'm'); key(t, 'keydown', 'KeyC', 'с'); key(t, 'keydown', 'KeyH', 'H'); key(t, 'keydown', 'Enter', 'Enter');
    expect([...input.update(0.016)]).toEqual(['restart', 'pause', 'mute', 'clip', 'hud', 'confirm']); expect(input.update(0.016).length).toBe(0);
    key(t, 'keydown', 'KeyR', 'r', { ctrlKey: true }); expect(input.update(0.016).length).toBe(0);
    const field = new EventTarget(); Object.assign(field, { tagName: 'INPUT' }); const f = createInput(field, () => []); key(field, 'keydown', 'KeyD', 'd'); key(field, 'keydown', 'KeyR', 'r'); expect(f.update(0.016).length).toBe(0); expect(f.controls.steer).toBe(0);
  });
  it('lets go of everything when the window loses focus or a menu opens', () => {
    const { t, input } = setup(); key(t, 'keydown', 'ArrowLeft'); input.update(0.1); expect(input.controls.steer).toBeLessThan(-0.9); t.dispatchEvent(new Event('blur')); input.update(0.1); expect(input.controls.steer).toBe(0);
    input.active = false; const e = key(t, 'keydown', 'ArrowLeft'); input.update(0.1); expect(e.defaultPrevented).toBe(false); expect(input.controls.steer).toBe(0);
  });
});
describe('gamepad and touch', () => {
  it('reads stick, triggers and buttons', () => {
    const { pad, plug, input } = setup(); plug(); pad.axes[0] = 0.08; input.update(0.016); expect(input.controls.steer).toBe(0);
    pad.axes[0] = -1; pad.buttons[7].value = 0.8; pad.buttons[0] = { value: 1, pressed: true }; expect([...input.update(0.016)]).toEqual(['confirm']); expect(input.controls).toEqual({ steer: -1, tuck: true, brake: false, slide: true }); expect(input.device).toBe('pad'); expect(input.update(0.016).length).toBe(0);
    pad.axes[0] = 0.5; input.update(0.016); expect(input.controls.steer).toBeGreaterThan(0.2); expect(input.controls.steer).toBeLessThan(0.45);
  });
  it('takes touch values from outside', () => { const { input } = setup(); input.touch({ steer: 0.4, slide: true }); input.update(0.016); expect(input.controls).toEqual({ steer: 0.4, tuck: false, brake: false, slide: true }); expect(input.device).toBe('touch'); input.touch(null); input.update(0.016); expect(input.controls.steer).toBe(0); });
});

it('does not slide with the press that chose "Ride on" in the menu', () => {
  const { pad, plug, input } = setup(); plug(); const press = (on: boolean) => { pad.buttons[0] = { value: on ? 1 : 0, pressed: on }; }; input.update(1 / 60);
  input.active = false; press(true); input.update(1 / 60); input.active = true; input.update(1 / 60); expect(input.controls.slide).toBe(false);
  press(false); input.update(1 / 60); press(true); input.update(1 / 60); expect(input.controls.slide).toBe(true);
});
