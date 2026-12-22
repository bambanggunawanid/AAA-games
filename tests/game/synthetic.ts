/** A made-up course in the format of public/assets/world/track.json: straights, sweepers, S-bends, four hairpins, a bridge and crests. */
import type { Ground, Track, TrackData } from '../../src/game/types.ts';
import { TrackFlag as F } from '../../src/game/types.ts';
import { BLEND, SHOULDER } from '../../src/game/track.ts';

// straight before the bend (m), radius (m), angle (degrees, + = right), spiral length (m)
const COURSE: [number, number, number, number][] = [
  [210, 140, 35, 30], [70, 110, -48, 28], [120, 46, 78, 22], [80, 62, -72, 22], [230, 19, -146, 16],
  [190, 160, -14, 30], [70, 20, 158, 16], [230, 70, -52, 24], [35, 55, 62, 20], [30, 55, -60, 20], [260, 230, 24, 40],
  [90, 32, 108, 18], [130, 38, -96, 20], [300, 19, 150, 16], [120, 25, -160, 18], [190, 90, -42, 26], [420, 400, 10, 40],
];

export function syntheticTrack(count = 4460): TrackData {
  const bends = COURSE.map(([, r, a, t]) => Math.abs(a) * Math.PI / 180 * r + t);
  const fixed = bends.reduce((a, b) => a + b), loose = COURSE.reduce((a, b) => a + b[0], 0), k = (count - 60 - fixed) / loose;
  const kappa = new Float64Array(count), hairpin = new Uint8Array(count), grade = new Float64Array(count);
  let s = 0;
  const marks: { s0: number; s1: number; r: number }[] = [];
  COURSE.forEach(([straight, r, angle, t], j) => {
    s += straight * k;
    const len = bends[j], s0 = s;
    for (let i = Math.ceil(s0); i < Math.min(count, s0 + len); i++) {
      const u = Math.min(1, (i - s0) / t, (s0 + len - i) / t);
      kappa[i] = Math.sign(angle) / r * u;
      if (r < 30) hairpin[i] = 1;
    }
    marks.push({ s0, s1: s0 + len, r }); s += len;
  });
  // grade: 8 to 11 percent on the runs, gentler round the hairpins, two crests, flat by the beach
  for (let i = 0; i < count; i++) {
    let g = 0.088 + 0.016 * Math.sin(i / 173) + 0.008 * Math.sin(i / 61 + 1);
    for (const m of marks) if (m.r < 30) { const u = Math.max(0, 1 - Math.max(m.s0 - i, i - m.s1, 0) / 60); g += (0.055 - g) * u * u * (3 - 2 * u); }
    for (const c of [980, 2350, 3320]) { const u = (i - c) / 16; g += 0.05 * u * Math.exp(-u * u); }
    const end = Math.min(1, Math.max(0, (i - (count - 260)) / 120));
    grade[i] = g * (1 - end) + 0.004 * end;
  }
  const cols: TrackData['cols'] = { x: [], y: [], z: [], hwl: [], hwr: [], bank: [], line: [], vmax: [], flags: [] };
  const r3 = (v: number) => Math.round(v * 1000) / 1000;
  let x = 600, z = 900, yaw = 2.6, y = 0;
  const h = [0];
  for (let i = 1; i < count; i++) h.push(h[i - 1] - (grade[i - 1] + grade[i]) / 2);
  const line = racingLine(kappa);
  for (let i = 0; i < count; i++) {
    y = h[i] - h[count - 1] + 6;
    cols.x.push(r3(x)); cols.y.push(r3(y)); cols.z.push(r3(z));
    const c = Math.sqrt(1 - grade[i] ** 2), ka = kappa[i], kb = kappa[Math.min(count - 1, i + 1)];
    const mid = yaw - (ka * 3 + kb) / 8 * c;
    x += Math.sin(mid) * c; z += Math.cos(mid) * c; yaw -= (ka + kb) / 2 * c;
    cols.hwl.push(3.9); cols.hwr.push(3.9);
    cols.bank.push(r3(Math.max(-0.07, Math.min(0.07, ka * 2.2))));
    cols.line.push(r3(line[i]));
    const a = Math.max(0, i - 1), b = Math.min(count - 1, i + 1);
    const kl = ka / (1 - ka * line[i]) - (line[a] - 2 * line[i] + line[b]);
    cols.vmax.push(Math.round(Math.min(34, Math.sqrt(0.95 * 9.81 / Math.max(1e-4, Math.abs(kl)))) * 100) / 100);
    let f = hairpin[i] ? F.Hairpin : 0;
    if (i > 2440 && i < 2600) f |= F.Bridge | F.RailLeft | F.RailRight;
    if (i > 1500 && i < 1640) f |= F.CutLeft;
    if (i > 2750 && i < 2900) f |= F.RailLeft | F.SeaLeft;
    cols.flags.push(f);
  }
  const at = 2440;
  return {
    version: 1, step: 1, count, start: 30, finish: count - 170,
    sections: [['The Oaks', 60, 420], ['The Switchbacks', 900, 1500], ['The Esses', 1700, 2300], ['The Bridge', 2440, 2600], ['Sea Bends', 2700, 3300], ['The Drop', 3300, 3900], ['Beach Road', 4000, count - 170]]
      .map(([name, s0, s1]) => ({ name: name as string, s0: s0 as number, s1: s1 as number })),
    cols, bridge: { s0: at, s1: at + 160, x: cols.x[at], y: cols.y[at], z: cols.z[at], yaw: 0, pitch: 0 },
  };
}

/** Relaxes d(s) toward the least bending path inside the riders' part of the road. */
function racingLine(kappa: Float64Array): Float64Array {
  const n = kappa.length, d = new Float64Array(n).fill(1.6);
  for (let it = 0; it < 6000; it++) for (let i = 2 + (it % 3); i < n - 2; i += 3) {
    const w = (d[i - 1] + d[i + 1]) * 4 - d[i - 2] - d[i + 2];           // minimises the bending of the offset path
    const goal = (w + (-kappa[i - 1] + 2 * kappa[i] - kappa[i + 1]) * -1) / 6 + kappa[i] * 0.02;
    d[i] = Math.max(-0.8, Math.min(2.9, d[i] * 0.4 + goal * 0.6));
  }
  return d;
}

/** Land beside the road: a bank up to the left, a fall to the right, meeting the shoulder. */
export function syntheticGround(track: Track): Ground {
  let hint = 0;
  return {
    height(x, z) {
      const p = track.project(x, z, hint); hint = p.s;
      const hw = p.d < 0 ? track.at(p.s).hwl : track.at(p.s).hwr, a = Math.abs(p.d) - hw;
      if (a < SHOULDER) return track.surfaceY(p.s, p.d) - 0.35;
      const edge = track.surfaceY(p.s, Math.sign(p.d) * (hw + SHOULDER)), out = a - SHOULDER;
      return edge + (p.d < 0 ? 0.25 : -0.3) * Math.max(0, out - (BLEND - SHOULDER) * 0.5);
    },
  };
}
