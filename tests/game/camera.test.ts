import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import type { V3 } from '../../src/engine/math.ts';
import { createChaseCamera, titleShots } from '../../src/game/camera.ts';
import { createFilm } from '../../src/game/film.ts';
import { createHazards, gap, type Solid } from '../../src/game/obstacles.ts';
import { blankRider } from '../../src/game/rider.ts';
import { createSession } from '../../src/game/session.ts';
import type { CameraPose, Ground } from '../../src/game/types.ts';
import { createDriver, DECENT } from './drivers.ts';
import { worlds } from './world.ts';

vi.setConfig({ testTimeout: 90_000 });                         // whole races, on a machine that may be busy

const fine = (p: CameraPose) => Object.values(p).every(Number.isFinite) && p.fov > 0.1 && p.fov < 1.7 && Math.hypot(p.tx - p.x, p.ty - p.y, p.tz - p.z) > 0.5;

describe.each(worlds)('camera on the %s', (_, track, ground) => {
  it('stays close behind the rider, above the road and without a jerk', () => {
    const s = createSession(track, ground, [], { seed: 3, bots: 0, traffic: 0, gridIndex: 0, assist: 0.5, solo: true }), drive = createDriver(track, DECENT), cam = createChaseCamera(track, ground); let cuts = 0, turn = 0, was = 0;
    for (let i = 1; i < 60 * 250 && s.finished === null; i++) {
      s.update(i / 0.06, drive(s, i / 0.06), []); const p = cam.update(1 / 60, s.rider, { fovScale: 1, shake: 1, reduced: false }), r = s.rider; expect(fine(p)).toBe(true); if (cam.cut) cuts++;
      const back = Math.hypot(p.x - r.x, p.z - r.z), at = track.project(p.x, p.z, r.s); expect(back).toBeLessThan(5.2); expect(p.y).toBeGreaterThan(track.surfaceY(at.s, Math.max(-6, Math.min(6, at.d))) + 0.2); if (!r.crash) expect(back).toBeGreaterThan(1.6);
      const yaw = Math.atan2(p.tx - p.x, p.tz - p.z), d = Math.abs(Math.atan2(Math.sin(yaw - was), Math.cos(yaw - was))); if (i > 1 && !cam.cut) turn = Math.max(turn, d); was = yaw;
    }
    expect(turn * 60).toBeLessThan(3.2); expect(cuts).toBeLessThan(4);
  });
  it('keeps calm when asked to, and says so when it jumps', () => {
    const s = createSession(track, ground, [], { seed: 3, bots: 0, traffic: 0, gridIndex: 0, assist: 0.5, solo: true }), cam = createChaseCamera(track, ground), o = { fovScale: 1, shake: 1, reduced: true };
    for (let i = 1; i < 600; i++) { const moved = s.update(i / 0.06, { steer: i % 90 < 20 ? 0.5 : 0, tuck: false, brake: false, slide: false }, []).some(e => e.type === 'reset'), p = cam.update(1 / 60, s.rider, o); expect(p.roll).toBe(0); expect(cam.cut).toBe(i === 1 || moved); }
    s.respawn(true); cam.update(1 / 60, s.rider, o); expect(cam.cut).toBe(true);
  });
  it('circles a fallen rider on the side of the road, not through the cliff beside him', () => {
    for (const side of [-1, 1]) for (const turn of [-0.5, 0, 0.5]) {
      const r = blankRider(), p = track.at(600), d = side * 8, l = Math.hypot(p.tx, p.tz), cam = createChaseCamera(track, ground); Object.assign(r, { s: 600, d, x: p.x - p.tz / l * d, y: track.surfaceY(600, d), z: p.z + p.tx / l * d, yaw: Math.atan2(p.tx, p.tz) - side * 0.5 + turn, crash: { cause: 'cliff', time: 0, speed: 10, x: 0, y: 0, z: 0, spin: 0 } });
      let first = 0, far = 0; for (let i = 0; i < 150; i++) { const c = cam.update(1 / 60, r, { fovScale: 1, shake: 0, reduced: true }), q = Math.abs(track.project(c.x, c.z, 600).d); if (!i) first = q; far = Math.max(far, q); } expect(far).toBeLessThan(first + 0.7);
    }
  });
  it('finds a view of a fallen rider past poles and rocks', () => {
    for (const ring of [[0], [0, 0.4], [0, 0.35, -0.35, 0.7]]) {
      const r = blankRider(), p = track.at(600), yaw = Math.atan2(p.tx, p.tz); Object.assign(r, { s: 600, d: 0, x: p.x, y: track.surfaceY(600, 0), z: p.z, yaw });
      const posts = ring.map(a => ({ x: p.x - Math.sin(yaw + a) * 3, y: r.y - 2, z: p.z - Math.cos(yaw + a) * 3, r: 0.16, h: 9, kind: 'pole' as const })), cam = createChaseCamera(track, ground, createHazards(posts)), o = { fovScale: 1, shake: 0, reduced: true };
      cam.update(1 / 60, r, o); r.crash = { cause: 'pole', time: 0, speed: 10, x: 0, y: 0, z: 0, spin: 0 } as never; let hidden = 0, jump = 0, wasX = cam.pose.x, wasZ = cam.pose.z;
      for (let i = 0; i < 240; i++) { const c = cam.update(1 / 60, r, o); jump = Math.max(jump, Math.hypot(c.x - wasX, c.z - wasZ)); wasX = c.x; wasZ = c.z; const l = Math.hypot(r.x - c.x, r.z - c.z); if (i > 60 && posts.some(q => { const t = ((q.x - c.x) * (r.x - c.x) + (q.z - c.z) * (r.z - c.z)) / l; return t > -0.4 && t < l && Math.abs((q.x - c.x) * (r.z - c.z) - (q.z - c.z) * (r.x - c.x)) / l < 0.25; })) hidden++; }
      expect(hidden).toBe(0); expect(jump).toBeLessThan(0.3);
    }
  });
  it('sees him also from between bushes, and over a wall at whose foot he lies', () => {
    const p = track.at(600), yaw = Math.atan2(p.tx, p.tz), at = (a: number, r: number) => ({ x: p.x - Math.sin(yaw + a) * r, z: p.z - Math.cos(yaw + a) * r }), y = track.surfaceY(600, 0) - 0.1;
    const bush = (a: number): Solid => ({ ...at(a, 2.6), y, r: 0.85, h: 1.35, kind: 'prop', light: 'bush' }), wall = (a: number): Solid => ({ ...at(a, 0.75), y, r: 4, h: 1.1, kind: 'prop', stuff: 'stone', box: { hx: 3.8, hz: 0.2, ux: Math.cos(yaw + a), uz: -Math.sin(yaw + a) } });
    for (const [what, things] of [['one bush behind him', [bush(0)]], ['bushes behind him and to his left', [bush(0), bush(0.6), bush(1.2)]], ['bushes on both sides', [bush(-0.7), bush(0), bush(0.7)]], ['a wall behind him', [wall(0)]], ['a wall beside him', [wall(0.7)]]] as [string, Solid[]][]) {
      const r = blankRider(); Object.assign(r, { s: 600, d: 0, x: p.x, y: y + 0.1, z: p.z, yaw }); const cam = createChaseCamera(track, ground, createHazards(things)), o = { fovScale: 1, shake: 0, reduced: true }; cam.update(1 / 60, r, o); r.crash = { cause: 'rock', time: 0, speed: 10, x: 0, y: 0, z: 0, spin: 0 } as never; let hidden = 0;
      for (let i = 0; i < 200; i++) { const c = cam.update(1 / 60, r, o); if (i > 70 && Array.from({ length: 24 }, (_, k) => (k + 1) / 25).some(f => { const x = c.x + (r.x - c.x) * f, z = c.z + (r.z - c.z) * f; return things.some(t => gap(t, x, z) < (t.box ? 0 : -0.3 * t.r) && c.y + (r.y + 0.3 - c.y) * f < t.y + t.h * 0.95); })) hidden++; }
      expect(hidden, what).toBe(0);
    }
  });
  it('has title shots of 5 to 7 seconds that keep the rider in the picture', () => {
    const film = createFilm(track, ground, 5), seen = new Set<string>(); let shot = '', out = 0, n = 0;
    for (let i = 0; i < 60 * 55; i++) {
      const p = film.update(1 / 60); expect(fine(p)).toBe(true); if (film.cut) { shot = film.shot.name; seen.add(shot); expect(film.shot.seconds).toBeGreaterThanOrEqual(5); expect(film.shot.seconds).toBeLessThanOrEqual(7); }
      const r = film.riders[film.star].state, l = Math.hypot(p.tx - p.x, p.ty - p.y, p.tz - p.z), q = [r.x - p.x, r.y + 0.8 - p.y, r.z - p.z], m = Math.hypot(...q); n++; if (((p.tx - p.x) * q[0] + (p.ty - p.y) * q[1] + (p.tz - p.z) * q[2]) / (l * m) < Math.cos(p.fov * 0.75)) out++;
    }
    expect(seen.size).toBeGreaterThanOrEqual(6); expect(out / n).toBeLessThan(0.02);
  });
  it('title shots keep their places: no car comes near the lens, and none makes it leap', () => {
    const file = new URL('../../public/assets/world/world.json', import.meta.url), film = createFilm(track, ground, 5, _ === 'real track' && existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')).shots : undefined); let a: V3 | null = null, b: V3 | null = null, leap = 0, near = 9, cars = 0, where = '';
    for (let i = 0; i < 60 * 300; i++) {
      const p = film.update(1 / 60), now: V3 = [p.x, p.y, p.z]; if (film.cut) a = b = null; if (a && b) { const l = Math.hypot(...now.map((x, k) => x - 2 * a![k] + b![k])); if (l > leap) { leap = l; where = `${film.shot.name} at ${(i / 60).toFixed(1)} s`; } } b = a; a = now;
      for (const c of film.cars) { const dx = p.x - c.x, dz = p.z - c.z; if (Math.hypot(dx, dz) > 9) continue; cars++; const s = Math.sin(c.yaw), k = Math.cos(c.yaw); near = Math.min(near, Math.hypot(Math.max(0, Math.abs(dx * s + dz * k) - 2.8), Math.max(0, Math.abs(dx * k - dz * s) - 0.95), Math.max(0, p.y - c.y - 1.95))); }
    }
    expect(leap, where).toBeLessThan(0.05); if (cars) expect(near).toBeGreaterThan(0.8);
  });
  it('times shots chosen by hand so that somebody is in view: off the grid, coming up the road, and out from behind a wall', () => {
    const place = (s: number, d: number, h: number) => { const p = track.at(s), l = 1 / Math.hypot(p.tx, p.tz), x = p.x - p.tz * l * d, z = p.z + p.tx * l * d; return { x, y: Math.max(track.surfaceY(s, d), ground.height(x, z)) + h, z }; };
    const from = (name: string, s: number, d: number, to: number) => { const b = place(to, 1.7, 1); return { name, ...place(s, d, 1.5), tx: b.x, ty: b.y, tz: b.z, s }; };
    const walled: Ground = { ...ground, height: (x, z) => { const q = track.project(x, z, 860); return ground.height(x, z) + (q.s > 836 && q.s < 846 && Math.abs(q.d) < 30 ? 8 : 0); } };
    for (const [land, shot, least] of [[ground, from('grid', track.start + 16, -19, track.start + 300), 0.9], [ground, from('coming', 900, 5.5, 840), 0.9], [walled, from('wall', 890, 6, 850), 0.6]] as const) {
      const film = createFilm(track, land, 5, [shot]); let n = 0, seen = 0;
      for (let i = 0; i < 60 * 60 && !(n && film.shot.name !== shot.name); i++) {
        const p = film.update(1 / 60); if (film.shot.name !== shot.name || i % 6) continue; n++;
        const wide = Math.atan(Math.tan(p.fov / 2) * 16 / 9), v = [p.tx - p.x, p.ty - p.y, p.tz - p.z];
        if (film.riders.some(({ state: r }) => {
          const q = [r.x - p.x, r.y + 1.1 - p.y, r.z - p.z], l = Math.hypot(...q); if ((q[0] * v[0] + q[1] * v[1] + q[2] * v[2]) / (l * Math.hypot(...v)) < Math.cos(wide)) return false;
          for (let k = 1; k < l; k++) if (land.height(p.x + q[0] * k / l, p.z + q[2] * k / l) > p.y + q[1] * k / l) return false;
          return true;
        })) seen++;
      }
      expect(n, shot.name).toBeGreaterThan(50); expect(seen / n, shot.name).toBeGreaterThan(least);
    }
  });
  it('accepts shots from world.json and shrugs at missing or broken ones', () => {
    const p = track.at(900); expect(titleShots(track, undefined).length).toBeGreaterThanOrEqual(6);
    const list = titleShots(track, [{ name: 'cove', x: p.x + 30, y: p.y + 20, z: p.z, tx: p.x, ty: p.y, tz: p.z, s: 900 }, { name: 'broken', x: NaN, y: 0, z: 0, tx: 0, ty: 0, tz: 0, s: 1 }], ground); expect(list.filter(q => q.name === 'cove').length).toBe(1); expect(list.some(q => q.name === 'broken')).toBe(false);
  });
});
