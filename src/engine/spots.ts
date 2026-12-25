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
  /** Per place: where its lamp was and how it moved, strength of its shadow, which lamp of the list holds it now and held it when this picture began. */
  const held = new Float32Array(MAX_SPOTS * 3), pace = new Float32Array(MAX_SPOTS * 3), known = new Uint8Array(MAX_SPOTS), was = new Int32Array(MAX_SPOTS), power = new Float32Array(MAX_SPOTS), who = new Int32Array(MAX_SPOTS), score = new Float32Array(MAX_LAMPS), used = new Uint8Array(MAX_LAMPS);
  const at: V3 = [0, 0, 0], to: V3 = [0, 0, 0]; /** The place of the player's own lamp. */ let mine = -1;
  return {
    views, planes, on,
    place(fu, list, count, most, eye, ahead, hero, dt, fresh) {
      on.fill(false); for (let i = 0; i < MAX_SPOTS; i++) fu[F.spot + i * 4] = 0;
      if (most > MAX_SPOTS) most = MAX_SPOTS; if (!most || !count) { fu.set(list.subarray(0, count * L), F.lamps); fu[F.night + 1] = count; power.fill(0); mine = -1; return; }
      const fx = eye[0] + ahead[0] * 9, fy = eye[1] + ahead[1] * 9 - 0.6, fz = eye[2] + ahead[2] * 9;
      // how much light a beam sends to where the camera looks; the player's own comes first
      let own = -1, close = 1e9;
      for (let i = 0; i < count; i++) {
        const o = i * L; used[i] = 0; score[i] = 0; if (list[o + 7] <= -1) continue;
        const x = fx - list[o], y = fy - list[o + 1], z = fz - list[o + 2], d2 = x * x + y * y + z * z, d = Math.sqrt(d2) || 1, towards = (x * list[o + 8] + y * list[o + 9] + z * list[o + 10]) / d;
        const flat = Math.hypot(list[o] - hero[0], list[o + 2] - hero[2]); if (flat < 1.6 && flat < close && Math.abs(list[o + 1] - hero[1]) < 2.6 && list[o + 9] > -0.8) { close = flat; own = i; }
        score[i] = Math.max(0, 1 - d / (Math.abs(list[o + 3]) + 9)) * (list[o + 4] + list[o + 5] + list[o + 6]) / (d2 + 30) * (0.25 + Math.max(0, towards));
      } if (own >= 0) score[own] *= 30;
      // who still holds a place? The own lamp does, however long the last picture took; another one is looked for where it must be by now
      for (let k = 0; k < MAX_SPOTS; k++) { who[k] = -1; if (power[k] <= 0 || k >= most || fresh) { power[k] = 0; if (k === mine) mine = -1; } }
      if (mine >= 0 && own >= 0 && score[own] > 0) { who[mine] = own; used[own] = 1; }
      for (let k = 0; k < most; k++) {
        if (power[k] <= 0 || who[k] >= 0) continue; const h = k * 3, x = held[h] + pace[h] * dt, y = held[h + 1] + pace[h + 1] * dt, z = held[h + 2] + pace[h + 2] * dt; let near = (known[k] ? 2 : Math.max(2, 60 * dt)) ** 2;
        for (let i = 0; i < count; i++) if (!used[i] && score[i] > 0) { const o = i * L, d = (list[o] - x) ** 2 + (list[o + 1] - y) ** 2 + (list[o + 2] - z) ** 2; if (d < near) { near = d; who[k] = i; } }
        if (who[k] >= 0) used[who[k]] = 1; else power[k] = 0;
      }
      was.set(who);
      for (let k = 0; k < most; k++) {
        let best = -1; for (let i = 0; i < count; i++) if (!used[i] && score[i] > 0.004 && (best < 0 || score[i] > score[best])) best = i;
        if (who[k] < 0) { if (best >= 0) { who[k] = best; used[best] = 1; power[k] = fresh ? 1 : 0.02; } }
        else if (best >= 0 && score[best] > score[who[k]] * 1.5) { let weakest = true; for (let j = 0; j < most; j++) if (j !== k && who[j] >= 0 && score[who[j]] < score[who[k]]) weakest = false; power[k] += (weakest ? -5 : 5) * dt; if (power[k] <= 0) { used[who[k]] = 0; who[k] = best; used[best] = 1; power[k] = 0.02; } }
        else power[k] += 5 * dt;
        power[k] = Math.min(1, power[k]);
      }
      mine = own >= 0 ? who.indexOf(own) : -1;
      // the lamps with shadows come first; a place without one takes any other lamp, or none: reach 0
      const all = Math.max(count, most); fu[F.night + 1] = all; let next = 0; for (let k = 0; k < all; k++) {
        let i = k < most ? who[k] : -1; const shadow = i >= 0; if (!shadow) { while (next < count && used[next]) next++; if (next >= count) { fu[F.lamps + k * L + 3] = 0; continue; } i = next; used[i] = 1; }
        const o = i * L, a = F.lamps + k * L; for (let j = 0; j < L; j++) fu[a + j] = list[o + j]; if (!shadow) continue;
        known[k] = was[k] === i ? 1 : 0; for (let j = 0; j < 3; j++) { const x = list[o + j]; pace[k * 3 + j] = known[k] ? (x - held[k * 3 + j]) / Math.max(dt, 1e-3) : 0; at[j] = held[k * 3 + j] = x; } const down = Math.abs(list[o + 9]) > 0.99 ? 0.02 : 0; to[0] = at[0] + list[o + 8] + down; to[1] = at[1] + list[o + 9]; to[2] = at[2] + list[o + 10] + down * 0.7;
        const wide = Math.min(1.75, Math.tan(Math.acos(Math.max(0.05, Math.min(1, list[o + 7]))) + 0.03)), far = Math.abs(list[o + 3]), strong = list[o + 4] + list[o + 5] + list[o + 6];
        proj.fill(0); proj[0] = proj[5] = 1 / wide; proj[10] = -far / (far - NEAR); proj[11] = -1; proj[14] = proj[10] * NEAR; m4.look(look, at, to); m4.mul(views[k], proj, look); frustumPlanes(views[k], planes[k]);
        fu.set(views[k], F.spotView + k * 16); fu[F.spot + k * 4] = power[k]; fu[F.spot + k * 4 + 1] = wide; fu[F.spot + k * 4 + 2] = wide > 1 ? 0.10 : strong > 150 ? 0.09 : 0.035; fu[F.spot + k * 4 + 3] = NEAR; on[k] = true;
      }
    },
  };
}
