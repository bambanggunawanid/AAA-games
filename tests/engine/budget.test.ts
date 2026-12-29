/** How many triangles a picture of a ride takes on a phone. The whole engine runs on a context that only counts, with the real models: a bend among oaks, four riders close together and two cars. */
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { LOOKS } from '../../src/app/looks.ts';
import { type Stage, createStage } from '../../src/app/stage.ts';
import { FIRST } from '../../src/engine/engine.ts';
import type { RiderView } from '../../src/engine/riders.ts';
import { blankRider } from '../../src/game/rider.ts';
import type { CameraPose, CarView } from '../../src/game/types.ts';
import { type Bench, assets, bench, canServe } from './webgl.ts';

describe.skipIf(!canServe || !existsSync(join(assets, 'world/coarse.png')))('triangles of a picture on a phone', () => {
  let b: Bench, stage: Stage, time = 20; beforeAll(async () => { b = await bench(FIRST, undefined, 1); b.engine.resize(1600, 720); stage = createStage(b.engine); }, 120000); afterAll(() => b?.engine.destroy());
  /** Middle over two pictures, because the second shadow box is drawn in every other one. */
  const count = (s: number, riders: number, cars: number): number => {
    const t = b.track, cast: RiderView[] = Array.from({ length: riders }, (_, i) => { const at = s + i * 2.2, a = t.at(at), d = i % 2 ? -1.4 : 1.2, st = Object.assign(blankRider(), { s: at, x: a.x + a.rx * d, y: a.y + a.ry * d, z: a.z + a.rz * d, yaw: Math.atan2(a.tx, a.tz), speed: 14, vx: a.tx * 14, vy: a.ty * 14, vz: a.tz * 14 }); return { id: `r${i}`, look: { ...LOOKS[i % LOOKS.length], who: i & 1, gear: 0 }, state: st, up: [a.nx, a.ny, a.nz], hero: i === 0 }; });
    const list: CarView[] = Array.from({ length: cars }, (_, i) => { const at = s + 9 + i * 16, a = t.at(at), d = -2.2; return { id: i, kind: i % 2 ? 'van' : 'wagon', tint: 0xc7a878, x: a.x + a.rx * d, y: a.y + a.ry * d, z: a.z + a.rz * d, yaw: Math.atan2(-a.tx, -a.tz), pitch: 0, roll: 0, s: at, d, speed: 12, steer: 0, wheel: 1 }; });
    let sum = 0; for (let i = 0; i < 4; i++) {
      const a = t.at(s - 2.8), e = t.at(s + 12), h = t.at(s), camera: CameraPose = { x: a.x, y: a.y + 1.7, z: a.z, tx: e.x, ty: e.y + 0.7, tz: e.z, roll: 0, fov: 0.95, focus: 6, aperture: 0 }; time += 1 / 60; stage.draw({ riders: cast, cars: list, dt: 1 / 60, time, eye: [camera.x, camera.y, camera.z], ahead: [0, 0, 1] });
      b.fake.reset(); b.fake.loud = i > 1; b.engine.render({ time, dt: 1 / 60, camera, speed: 0.6, hero: [h.x, h.y, h.z], fade: 1, cut: i === 0, motionBlur: 0 }); b.fake.loud = false; if (i > 1) for (const [k, q] of b.fake.log) if (k === 'drawElements') sum += (q[1] as number) / 3; else if (k === 'drawElementsInstanced') sum += (q[1] as number) / 3 * (q[4] as number); else if (k === 'drawArraysInstanced') sum += ((q[2] as number) - 2) * (q[3] as number);
    } return sum / 2;
  };
  it('stay few among the oaks and out in the open, also with a whole field of riders', () => {
    const oaks = count(300, 4, 2), open = count(2100, 4, 2), alone = count(2100, 0, 0), field = count(2100, 12, 2); expect(b.errors).toEqual([]);
    expect(open - alone, 'four riders and two cars, with their shadows').toBeLessThan(75000); expect(field - open, 'eight more of them').toBeLessThan(75000); expect(open).toBeLessThan(300000); expect(oaks).toBeLessThan(620000);
  }, 60000);
});
