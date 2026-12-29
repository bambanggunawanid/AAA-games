import { describe, expect, it } from 'vitest';
import { createInput, gamepads } from '../../src/game/input.ts';
import { rampSteer } from '../../src/game/keys.ts';

const key = (t: EventTarget, type: 'keydown' | 'keyup', code: string, k = code, o: object = {}) => {
  const e = new Event(type, { cancelable: true }); Object.assign(e, { code, key: k, repeat: false, ctrlKey: false, metaKey: false, altKey: false, ...o }); t.dispatchEvent(e); return e;
};
const none = { skill: false, shove: false, fire: false };
const setup = () => { const t = new EventTarget(), pad = { connected: true, axes: [0, 0], buttons: Array.from({ length: 17 }, () => ({ value: 0, pressed: false })) }; const pads: unknown[] = [];
  return { t, pad, plug: () => pads.push(pad), input: createInput(t, () => pads as Gamepad[]) }; };

describe('keyboard', () => {
  it('ramps steering: about 90 ms in, 60 ms out, and a tap stays small', () => {
    let v = 0, t = 0; while (v < 1) { v = rampSteer(v, 1, 1 / 240); t += 1 / 240; } expect(t).toBeCloseTo(0.09, 2); t = 0; while (v > 0) { v = rampSteer(v, 0, 1 / 240); t += 1 / 240; } expect(t).toBeCloseTo(0.06, 2);
    v = rampSteer(rampSteer(0, 1, 1 / 60), 1, 1 / 60); expect(v).toBeLessThan(0.4); v = 1; t = 0; while (v > -1) { v = rampSteer(v, -1, 1 / 240); t += 1 / 240; } expect(t).toBeLessThan(0.16);
  });
  it('merges arrows, letters and space into controls', () => {
    const { t, input } = setup(); key(t, 'keydown', 'ArrowRight'); key(t, 'keydown', 'KeyW', 'w'); const e = key(t, 'keydown', 'Space', ' '); expect(e.defaultPrevented).toBe(true);
    for (let i = 0; i < 8; i++) input.update(1 / 60); expect(input.controls).toEqual({ steer: 1, tuck: true, brake: false, slide: true, ...none });
    key(t, 'keyup', 'ArrowRight'); key(t, 'keyup', 'KeyW', 'w'); key(t, 'keyup', 'Space', ' '); for (let i = 0; i < 8; i++) input.update(1 / 60); expect(input.controls).toEqual({ steer: 0, tuck: false, brake: false, slide: false, ...none });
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
    pad.axes[0] = -1; pad.buttons[7].value = 0.8; pad.buttons[0] = { value: 1, pressed: true }; expect([...input.update(0.016)]).toEqual(['confirm']); expect(input.controls).toEqual({ steer: -1, tuck: true, brake: false, slide: true, ...none }); expect(input.device).toBe('pad'); expect(input.update(0.016).length).toBe(0);
    pad.axes[0] = 0.5; input.update(0.016); expect(input.controls.steer).toBeGreaterThan(0.2); expect(input.controls.steer).toBeLessThan(0.45);
  });
  it('knows a tablet from the start, and a key sent by the page itself does not make a keyboard of it', () => {
    const t = new EventTarget(), input = createInput(t, () => [], 'touch'); expect(input.device).toBe('touch'); key(t, 'keydown', 'Escape', 'Escape'); expect([...input.update(0.016)]).toEqual(['pause']); expect(input.device).toBe('touch');
    key(t, 'keydown', 'KeyP', 'Escape', {}); key(t, 'keydown', 'ArrowLeft'); expect(input.device).toBe('keys'); expect(createInput(t, () => []).device).toBe('keys');
  });
  it('shakes the phone in the hands while fingers steer, the gamepad while that does, and nothing on a keyboard', () => {
    const t = new EventTarget(), felt: number[][] = [], shook: any[] = [], pad = { connected: true, axes: [0.9, 0], buttons: Array.from({ length: 17 }, () => ({ value: 0, pressed: false })), vibrationActuator: { playEffect: async (_: string, o: any) => { shook.push(o.strongMagnitude); } } }, pads: any[] = [];
    const input = createInput(t, () => pads, 'keys', (...a) => { felt.push(a); }); input.rumble(1, 0, 100); expect([felt.length, shook.length]).toEqual([0, 0]); input.touch({ steer: 0.2 }); input.rumble(0.5, 0.4, 90); expect(felt).toEqual([[0.5, 0.4, 90]]);
    pads.push(pad); input.update(0.016); expect(input.device).toBe('pad'); input.rumble(0.7, 0, 50); expect(felt.length).toBe(1); expect(shook).toEqual([0.7]);
  });
  it('takes touch values from outside', () => { const { input } = setup(); input.touch({ steer: 0.4, slide: true }); input.update(0.016); expect(input.controls).toEqual({ steer: 0.4, tuck: false, brake: false, slide: true, ...none }); expect(input.device).toBe('touch'); input.touch(null); input.update(0.016); expect(input.controls.steer).toBe(0); });
});

it('asks a browser without a gamepad twice a second and one with it in every picture', () => {
  let asked = 0, plugged = false; const pad = { connected: true } as Gamepad, look = gamepads(() => { asked++; return plugged ? [null, pad] : [null, null, null, null]; }); for (let i = 0; i < 120; i++) expect(look().length).toBe(0); expect(asked).toBeLessThan(7);
  plugged = true; let until = 0; while (!look().length) until++; expect(until).toBeLessThan(30); asked = 0; for (let i = 0; i < 60; i++) expect(look()[1]).toBe(pad); expect(asked).toBe(60); plugged = false; asked = 0; for (let i = 0; i < 60; i++) look(); expect(asked).toBeLessThan(5);
});

it('does not slide with the press that chose "Ride on" in the menu', () => {
  const { pad, plug, input } = setup(); plug(); const press = (on: boolean) => { pad.buttons[0] = { value: on ? 1 : 0, pressed: on }; }; input.update(1 / 60);
  input.active = false; press(true); input.update(1 / 60); input.active = true; input.update(1 / 60); expect(input.controls.slide).toBe(false);
  press(false); input.update(1 / 60); press(true); input.update(1 / 60); expect(input.controls.slide).toBe(true);
});

describe('skill, shove, rocket and lamp', () => {
  it('fire once per press on the keyboard, however long the key is held and however short the tap', () => {
    const { t, input } = setup(); for (const [code, deed] of [['KeyE', 'skill'], ['KeyK', 'skill'], ['KeyQ', 'shove'], ['KeyJ', 'shove'], ['KeyX', 'fire'], ['KeyL', 'fire']] as const) {
      key(t, 'keydown', code); key(t, 'keydown', code, code, { repeat: true }); input.update(1 / 60); expect(input.controls).toMatchObject({ ...none, [deed]: true }); input.update(1 / 60); expect(input.controls).toMatchObject(none); key(t, 'keyup', code);
      key(t, 'keydown', code); key(t, 'keyup', code); input.update(1 / 60); expect(input.controls[deed]).toBe(true); input.update(1 / 60); expect(input.controls[deed]).toBe(false);
    }
    key(t, 'keydown', 'KeyT', 't'); expect([...input.update(1 / 60)]).toEqual(['lamp']);
  });
  it('do the same on the gamepad and under a thumb, and nothing in a menu', () => {
    const { pad, plug, input } = setup(); plug(); for (const [i, deed] of [[1, 'skill'], [2, 'shove'], [4, 'fire']] as const) { pad.buttons[i] = { value: 1, pressed: true }; input.update(1 / 60); expect(input.controls).toMatchObject({ ...none, [deed]: true }); input.update(1 / 60); expect(input.controls).toMatchObject(none); pad.buttons[i] = { value: 0, pressed: false }; input.update(1 / 60); }
    pad.buttons[11] = { value: 1, pressed: true }; expect([...input.update(1 / 60)]).toEqual(['lamp']); expect(input.update(1 / 60).length).toBe(0);
    input.touch({ fire: true }); input.touch({ fire: true }); input.update(1 / 60); expect(input.controls.fire).toBe(true); input.update(1 / 60); expect(input.controls.fire).toBe(false); input.touch({ skill: true }); input.touch(null); input.update(1 / 60); expect(input.controls).toMatchObject({ ...none, skill: true });
    input.active = false; input.touch({ shove: true }); input.update(1 / 60); input.active = true; input.update(1 / 60); expect(input.controls).toMatchObject(none);
  });
});
