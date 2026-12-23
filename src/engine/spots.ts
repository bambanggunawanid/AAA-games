/** Picks the lamps that throw shadows at night and keeps each at its place in the shadow map until another one matters clearly more, so that nothing pops:
 *  a lamp's shadow fades in when it gets a place and fades out before it loses it. The rider's own head lamp comes first. */
import { F, MAX_LAMPS, MAX_SPOTS } from './wgsl/common.ts';
import { type Mat4, type V3, frustumPlanes, m4 } from './math.ts';

const NEAR = 0.5, L = 12;

export interface Spots {
  /** What each part of the map sees, and the edges of its view; `on`: whether it is drawn this frame. */
  readonly views: Mat4[]; readonly planes: Float32Array[]; readonly on: boolean[];
  /** Writes the lamps of this frame and their number into the frame uniform `fu`, those with shadows first. */
  place(fu: Float32Array, list: Float32Array, count: number, most: number, eye: V3, ahead: V3, hero: V3, dt: number, fresh: boolean): void;
}

export function createSpots(): Spots {
  const views = Array.from({ length: MAX_SPOTS }, () => m4.make()), planes = views.map(() => new Float32Array(24)), on = views.map(() => false), proj = m4.make(), look = m4.make();
  /** Per place: position, colour (which lamp it is), strength of its shadow. */
  const held = new Float32Array(MAX_SPOTS * 4), power = new Float32Array(MAX_SPOTS), who = new Int32Array(MAX_SPOTS), score = new Float32Array(MAX_LAMPS), used = new Uint8Array(MAX_LAMPS);
  const at: V3 = [0, 0, 0], to: V3 = [0, 0, 0];
  return {
    views, planes, on,
    place(fu, list, count, most, eye, ahead, hero, dt, fresh) {
      on.fill(false); for (let i = 0; i < MAX_SPOTS; i++) fu[F.spot + i * 4] = 0;
      if (most > MAX_SPOTS) most = MAX_SPOTS; if (!most || !count) { fu.set(list.subarray(0, count * L), F.lamps); fu[F.night + 1] = count; power.fill(0); return; }
      const fx = eye[0] + ahead[0] * 9, fy = eye[1] + ahead[1] * 9 - 0.6, fz = eye[2] + ahead[2] * 9;
      // how much light a beam sends to where the camera looks
      for (let i = 0; i < count; i++) {
        const o = i * L; used[i] = 0; score[i] = 0; if (list[o + 7] <= -1) continue;
        const x = fx - list[o], y = fy - list[o + 1], z = fz - list[o + 2], d2 = x * x + y * y + z * z, d = Math.sqrt(d2) || 1, towards = (x * list[o + 8] + y * list[o + 9] + z * list[o + 10]) / d;
        const own = Math.hypot(list[o] - hero[0], list[o + 2] - hero[2]) < 1.6 && Math.abs(list[o + 1] - hero[1]) < 2.6 && list[o + 9] > -0.8;
        score[i] = Math.max(0, 1 - d / (list[o + 3] + 9)) * (list[o + 4] + list[o + 5] + list[o + 6]) / (d2 + 30) * (0.25 + Math.max(0, towards)) * (own ? 30 : 1);
      }
      // who still holds a place? A lamp moves less than two metres from one frame to the next
      for (let k = 0; k < MAX_SPOTS; k++) {
        who[k] = -1; if (power[k] <= 0 || k >= most || fresh) { power[k] = 0; continue; } let near = 4;
        for (let i = 0; i < count; i++) if (!used[i] && score[i] > 0) { const o = i * L, d = (list[o] - held[k * 4]) ** 2 + (list[o + 1] - held[k * 4 + 1]) ** 2 + (list[o + 2] - held[k * 4 + 2]) ** 2; if (d < near) { near = d; who[k] = i; } }
        if (who[k] >= 0) used[who[k]] = 1; else power[k] = 0;
      }
      for (let k = 0; k < most; k++) {
        let best = -1; for (let i = 0; i < count; i++) if (!used[i] && score[i] > 0.004 && (best < 0 || score[i] > score[best])) best = i;
        if (who[k] < 0) { if (best >= 0) { who[k] = best; used[best] = 1; power[k] = fresh ? 1 : 0.02; } }
        else if (best >= 0 && score[best] > score[who[k]] * 1.5) { let weakest = true; for (let j = 0; j < most; j++) if (j !== k && who[j] >= 0 && score[who[j]] < score[who[k]]) weakest = false; power[k] += (weakest ? -5 : 5) * dt; if (power[k] <= 0) { used[who[k]] = 0; who[k] = best; used[best] = 1; power[k] = 0.02; } }
        else power[k] += 5 * dt;
        power[k] = Math.min(1, power[k]);
      }
      // the lamps with shadows come first; a place without one takes any other lamp, or none: reach 0
      const all = Math.max(count, most); fu[F.night + 1] = all; let next = 0; for (let k = 0; k < all; k++) {
        let i = k < most ? who[k] : -1; const shadow = i >= 0; if (!shadow) { while (next < count && used[next]) next++; if (next >= count) { fu[F.lamps + k * L + 3] = 0; continue; } i = next; used[i] = 1; }
        const o = i * L, a = F.lamps + k * L; for (let j = 0; j < L; j++) fu[a + j] = list[o + j]; if (!shadow) continue;
        at[0] = held[k * 4] = list[o]; at[1] = held[k * 4 + 1] = list[o + 1]; at[2] = held[k * 4 + 2] = list[o + 2]; const down = Math.abs(list[o + 9]) > 0.99 ? 0.02 : 0; to[0] = at[0] + list[o + 8] + down; to[1] = at[1] + list[o + 9]; to[2] = at[2] + list[o + 10] + down * 0.7;
        const wide = Math.min(1.75, Math.tan(Math.acos(Math.max(0.05, Math.min(1, list[o + 7]))) + 0.03)), far = list[o + 3], strong = list[o + 4] + list[o + 5] + list[o + 6];
        proj.fill(0); proj[0] = proj[5] = 1 / wide; proj[10] = -far / (far - NEAR); proj[11] = -1; proj[14] = proj[10] * NEAR; m4.look(look, at, to); m4.mul(views[k], proj, look); frustumPlanes(views[k], planes[k]);
        fu.set(views[k], F.spotView + k * 16); fu[F.spot + k * 4] = power[k]; fu[F.spot + k * 4 + 1] = wide; fu[F.spot + k * 4 + 2] = wide > 1 ? 0.10 : strong > 150 ? 0.09 : 0.035; fu[F.spot + k * 4 + 3] = NEAR; on[k] = true;
      }
    },
  };
}
