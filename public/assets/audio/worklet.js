// Written by art/audio/worklet.mjs from src/audio/dsp.ts
"use strict";
const K = (function kernels(sr        , cars        , riders        , ratio = 1)          {
  const PI = Math.PI, TAU = PI * 2, { exp, sin, cos, abs, min, max, pow, sqrt, tan, floor, ceil, log } = Math;
  const clamp = (x        , a        , b        ) => x < a ? a : x > b ? b : x;
  const ramp = (x        , a        , b        ) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
  const DENSE = sqrt(sr / 48000);              // white noise times this is equally loud at every rate
  const TINY = 1e-10;                          // a trace of noise keeps filter states out of the denormal range when a source falls silent

  /** White noise and random numbers. */
  class Rand {
    s        ;
    constructor(seed        ) { this.s = Math.imul(seed + 1, 0x9e3779b1) | 0; }
    n() { return (this.s = (Math.imul(this.s, 1664525) + 1013904223) | 0) * 4.656612873077393e-10; }     // -1..1
    u() { return this.n() * 0.5 + 0.5; }                                                                   // 0..1
    exp() { return -log(this.u() + 1e-9); }                                                                // mean 1
  }

  /** Trapezoidal state-variable filter: stays stable while its frequency moves. */
  class Svf {
    a = 0.1 * TINY; b = 0.1 * TINY; g = 0.1 * TINY; k = 1.1; c1 = 0.1; c2 = 0.1; c3 = 0.1;
    set(hz        , q        ) {
      const g = tan(PI * clamp(hz, 12, sr * 0.45) / sr), k = 1 / q;
      this.k = k; this.c1 = 1 / (1 + g * (g + k)); this.c2 = g * this.c1; this.c3 = g * this.c2;
      return this;
    }
    lp(x        ) {
      const v3 = x - this.b, v1 = this.c1 * this.a + this.c2 * v3, v2 = this.b + this.c2 * this.a + this.c3 * v3;
      this.a = 2 * v1 - this.a; this.b = 2 * v2 - this.b; this.g = v1;
      return v2;
    }
    bp(x        ) { this.lp(x); return this.g * this.k; }          // 0 dB at the centre
    hp(x        ) { const l = this.lp(x); return x - this.k * this.g - l; }
  }

  /** A struck body: parallel damped modes. */
  class Modes {
    n        ; b1              ; b2              ; g              ; y1              ; y2              ; x1 = 0.1 * TINY; x2 = 0.1 * TINY;
    constructor(f          , q          , g          ) {
      this.n = f.length;
      const A = () => new Float64Array(this.n);
      this.b1 = A(); this.b2 = A(); this.g = A(); this.y1 = A(); this.y2 = A();
      f.forEach((hz, i) => {
        const r = exp(-PI * hz / q[i] / sr);
        this.b1[i] = 2 * r * cos(TAU * hz / sr); this.b2[i] = -r * r; this.g[i] = g[i] * (1 - r * r) * 0.5;
      });
    }
    run(x        ) {
      const { n, b1, b2, g, y1, y2 } = this, d = x - this.x2;
      this.x2 = this.x1; this.x1 = x;
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const y = d * g[i] + b1[i] * y1[i] + b2[i] * y2[i];
        y2[i] = y1[i]; y1[i] = y; sum += y;
      }
      return sum;
    }
  }

  /** Slow random wander for gusts, load shifts and drift.  Advanced once per block, about unit variance, clipped at 2. */
  class Drift {
    v = 0; t = 0; r      ;
    constructor(r      ) { this.r = r; }
    step(hz        , n        ) {
      const k = 1 - exp(-TAU * hz * n / sr);
      this.t += this.r.n() * 1.732 * sqrt(k * (2 - k)) - this.t * k;
      this.v += (this.t - this.v) * min(1, k * 1.5);
      return clamp(this.v * 1.25, -2, 2);
    }
  }

  /** Smooths a parameter list block by block; `tau` in seconds, 0 = take it as it is.  Parameter `slow` falls with its own time `fall`. */
  const smoother = (tau          , slow = -1, fall = 0) => {
    const v = new Float64Array(tau.length);
    let first = true;
    return (p                   , n        ) => {
      for (let i = 0; i < v.length; i++) {
        const d = p[i] - v[i];
        v[i] = first || !tau[i] || abs(d) < 1e-9 ? p[i] : v[i] + d * (1 - exp(-n / (sr * (i === slow && d < 0 ? fall : tau[i]))));
      }
      first = false;
      return v;
    };
  };

  /** Tape-style slow motion: the inner voice renders its own time, the output reads it at `rate` (p[0]). */
  const varispeed = (inner       , channels        )        => {
    const N = 128, buf = Array.from({ length: channels }, () => new Float32Array(N + 4)), view = buf.map(b => b.subarray(4)), fresh = buf.map(() => new Float32Array(N));
    let pos = 0, on = false;
    const next = (p                   ) => { for (const b of buf) { b[0] = b[N]; b[1] = b[N + 1]; b[2] = b[N + 2]; b[3] = b[N + 3]; } inner(view, N, p); };
    return (out, n, p) => {
      const rate = clamp(p[0], 0.1, 1) * ratio;
      if (rate > 0.9995 && !on) {
        inner(out, n, p);
        for (let c = 0; c < channels; c++) for (let i = 0; i < 4; i++) buf[c][N + i] = out[c][n - 4 + i];      // so that slow motion starts without a step
        return;
      }
      if (!on) { on = true; pos = N + 2; }
      for (let i = 0; i < n; i++) {
        if (pos >= N) { pos -= N; next(p); }
        const k = pos | 0, f = pos - k;
        for (let c = 0; c < channels; c++) {
          const b = buf[c], a0 = b[k], a1 = b[k + 1], a2 = b[k + 2], a3 = b[k + 3];
          out[c][i] = a1 + 0.5 * f * (a2 - a0 + f * (2 * a0 - 5 * a1 + 4 * a2 - a3 + f * (3 * (a1 - a2) + a3 - a0)));
        }
        pos += rate;
      }
      if (rate > 0.9995) {                                                                                   // full speed again: fade over to the direct way within this block
        on = false; inner(fresh, n, p);
        for (let c = 0; c < channels; c++) {
          const o = out[c], q = fresh[c];
          for (let i = 0; i < n; i++) o[i] += (q[i] - o[i]) * (i + 1) / n;
          for (let i = 0; i < 4; i++) buf[c][N + i] = q[n - 4 + i];
        }
      }
    };
  };

  /** Equal-power pan as [left, right]. */
  const panL = (p        ) => cos((clamp(p, -1, 1) + 1) * PI / 4), panR = (p        ) => sin((clamp(p, -1, 1) + 1) * PI / 4);

  /** Stick-slip: a mass on a spring rubbing on a moving belt.  Gives the squeal of urethane its cracks and its hoarseness.
   *  Returns the friction force; `h` = angular step, `belt` = sliding speed, `N` = load, all without units. */
  class Rub {
    y = 0; w = 0.01; u = 0; dc = 0;
    run(h        , belt        , N        ) {
      const u = belt - this.w, f = 0.3 * u / (0.0225 + u * u) * N;
      this.w += h * (f - this.y - 0.05 * this.w); this.y += h * this.w; this.u = u;
      this.dc += (f - this.dc) * 0.01;
      return f - this.dc;
    }
  }

  /* ------------------------------------------------------------------ the board on the road, and the wind */
  const ride = (seed        )        => {
    const r = new Rand(seed), N = 128, WHEELBASE = 0.74;
    const smooth = smoother([0, .05, .03, .03, .03, .03, .1, .008, .014, .05, .06, .03, .12, .12, .15, .08, .1, .05], 8, .05);

    // One set per side.  Deck, trucks and stones differ a little between them, as on a real board.
    const side = [0, 1].map(e => {
      const k = e ? 1.034 : 0.977;
      return {
        rand: new Rand(seed * 7 + e + 1), k, next: [0, 5], phase: [e * 77, 128 + e * 50], spin: e ? [1.0031, 0.9957] : [0.9976, 1.0052],
        patch: new Svf(), macro: new Svf(), grit: new Svf(), scrub: new Svf(), swish: new Svf(), pebble: [new Svf(), new Svf(), new Svf()],
        clack: new Svf().set(1500 * k, 0.7), tick: new Svf().set(3900 * k, 0.8), slow: 0, far: 0, load: 0, crunch: new Drift(r), tuft: new Drift(r), patchy: new Drift(r),
        deck: new Modes([112, 171, 238, 322, 418, 610, 960, 1730].map(f => f * k), [4, 5.5, 6.5, 7, 7.5, 5, 6, 5], [1.1, 1.1, 1, .9, .75, .34, .2, .1]),
        frame: new Modes([655, 1010, 1590, 2480].map(f => f * k), [7, 8, 8, 6], [1, .9, .7, .4]),                    // the metal frame below a shoe
        soil: new Modes([58 * k, 92 * k, 141 * k], [2.2, 2.4, 2.6], [1.2, 1, .5]),
        force: new Float64Array(N), click: new Float64Array(N),
        // urethane at this end of the axles
        rub: [new Rub(), new Rub()], h: [0, 0], grip: [new Drift(r), new Drift(r)], bend: [new Drift(r), new Drift(r)], raw: new Svf(),
        mouth: new Svf(), bark: new Svf(), hiss: new Svf(), dull: 0,
        // wind at this ear
        roar: new Svf(), rush: new Svf(), rush2: 0, whistle: new Svf(), air: new Svf(), gust: new Drift(r), buff: new Drift(r), wander: new Drift(r),
        flap: new Svf().set(560 * k, 0.9), flapEnv: 0, flapGain: 0, gw: 0,
      };
    });
    const gust = new Drift(r), swell = new Drift(r), chatter = new Drift(r);
    // Flat spots and pour marks: how a wheel's push on the road varies over one turn.
    const worn = Float32Array.from({ length: 256 }, (_, i) => { const a = TAU * i / 256; return 0.62 * sin(a) + 0.4 * sin(2 * a + 1.1) + 0.3 * sin(3 * a + 2.3) + 0.2 * sin(5 * a + .4) + 0.12 * sin(8 * a + 4); });

    // Knocks: cracks and joints, front axle first, rear axle a wheelbase later.  `kT` counts down to the hit and then on below zero.
    const K = 16, kOn = new Uint8Array(K), kT = new Float64Array(K), kA = new Float64Array(K), kS = new Float64Array(K), kL = new Float64Array(K);
    let crack = 4, joint = 3, base = WHEELBASE;
    const knock = (wait        , amp        , skew        , len        ) => {
      const i = kOn.indexOf(0);
      if (i >= 0) { kOn[i] = 1; kT[i] = wait; kA[i] = amp; kS[i] = skew; kL[i] = len; }
    };
    const edge = (wait        , v        , amp        ) => {
      const len = clamp(0.02 / v, 0.0008, 0.005) * sr, skew = r.n(), rear = 0.75 + 0.35 * r.u();
      knock(wait, amp, skew, len); knock(wait + base / v * sr, amp * rear, skew, len);
    };

    const spread = [1, 1.33, 1.17, 1.62];
    let chirp = 0, was = 0, gh = 0, gs = 0, hop = 0, hopLen = 1, hopDeep = 0;
    let gg = 0, puck = 0, flapNext = 0, flapSide = 0, idle = 0;
    const nail = new Modes([1840, 2620, 3350, 5100, 6900], [9, 8, 10, 8, 7], [1, .8, .8, .6, .35]);

    return varispeed((out, n, p) => {
      const q = smooth(p, n), v = max(q[1], 0), vv = max(v, 0.25), contact = q[7], slide = clamp(q[8], 0, 1), lean = clamp(q[10], -1, 1), T = n / sr;
      idle = v < 0.02 && q[12] < 1e-4 && slide < 0.004 && q[11] < 1e-3 ? idle + T : 0;
      if (idle > 0.5) { for (const o of out) o.fill(0, 0, n); return; }                                // standing still costs nothing
      const roll = v / 20, turn = vv / 0.226;                                                         // 72 mm wheels
      const asphalt = q[2], gravel = q[3], grass = q[4], concrete = q[5], hard = asphalt + concrete, angle = clamp(abs(q[9]), 0, 1.6);
      const skate = q[17]; base = WHEELBASE - 0.5 * skate;

      /* knocks into the deck */
      const travel = v * T;
      crack -= travel * asphalt * (0.03 + 0.25 * q[6] + 1.4 * q[6] * q[6]);
      while (crack < 0) { crack += 0.12 + 1.9 * r.exp(); edge(r.u() * n, vv, (0.2 + 0.9 * pow(r.u(), 3)) * (0.3 + 0.8 * q[6])); }
      joint -= travel * concrete;
      while (joint < 0) { edge(0, vv, 0.42 + 0.1 * r.n()); joint += 7.6 * (1 + 0.012 * r.n()); }
      let busy = false;
      for (let i = 0; i < K; i++) {
        if (!kOn[i]) continue;
        if (!busy) { busy = true; for (const S of side) { S.force.fill(0); S.click.fill(0); } }
        const a = kA[i] * contact * pow(roll, 0.6), len = kL[i], tail = len + 0.012 * sr;
        for (let e = 0; e < 2; e++) {
          const S = side[e], ga = a * (1 + (e ? 0.4 : -0.4) * kS[i]), t = kT[i] + 60 * max(0, e ? kS[i] : -kS[i]);     // an oblique crack meets one wheel first
          for (let j = max(0, ceil(t)); j < n && j - t < tail; j++) {
            const age = j - t;
            if (age < len) S.force[j] += ga * sin(PI * age / len) * 26 / sqrt(len);
            S.click[j] += ga * exp(-age / (0.0013 * sr));
          }
        }
        kT[i] -= n;
        if (kT[i] < -tail - 60) kOn[i] = 0;
      }

      /* urethane: the slow hop of the trucks and the fast stick-slip of each wheel */
      const sliding = slide > 0.004 || gh > 1e-5 || gs > 1e-5;
      let dgh = 0, dgs = 0, belt = 1, dHop = 0, f0 = 0;
      if (sliding) {
        if (slide > was + 0.02 && was < 0.3) chirp = max(chirp, min(1, (slide - was) * 12));
        was += (slide - was) * (1 - exp(-T / 0.12)); chirp *= exp(-T / 0.09);
        const cross = clamp(v * (0.3 + 0.7 * sin(angle)) / 14, 0, 1.7);                                // sliding speed of the contact patch
        f0 = (300 + 23 * min(v, 30)) * (0.82 + 0.32 * sin(angle)) * (1 + 0.6 * chirp) * (1 + 0.15 * concrete) * (1 + 0.35 * skate);
        const howl = hard * ramp(slide, 0.12, 0.85) * clamp(cross * 1.6, 0, 1) * (1 + 0.8 * chirp + 0.4 * concrete) * 1.05 * (1 - 0.45 * skate);
        const breath = (asphalt * (0.4 + 0.6 * slide) + concrete * 0.55 + gravel * 1.2 + grass * 0.35) * slide * pow(cross + 0.02, 0.8) * 0.4;
        dgh = (howl - gh) / n; dgs = (breath - gs) / n; belt = 0.62 + 0.55 * cross;
        dHop = (34 + 3.1 * v) / sr;
        for (let e = 0; e < 2; e++) {
          const S = side[e];
          S.raw.set(90 + 9 * v, 0.7); S.mouth.set(f0 * (e ? 1.55 : 1.4), 0.8); S.bark.set(2100 + 32 * v + (e ? 240 : 0), 1); S.hiss.set(1900 + 45 * v + (e ? 230 : 0), 0.6);
        }
      } else was = 0;

      /* each side: wheels, deck, slide */
      for (let e = 0; e < 2; e++) {
        const S = side[e], o = out[e], R = S.rand, sign = e ? 1 : -1;
        const patchy = 1 + 0.16 * S.patchy.step(0.1 + v / 9, n), load1 = contact * (1 + 0.3 * sign * lean) * (1 - 0.4 * slide), dl = (load1 - S.load) / n;
        const spacing = (asphalt * 0.0126 + concrete * 0.0066 + gravel * 0.021 + grass * 0.03 + 1e-4) * S.k * (1 - 0.3 * skate), rate = vv / spacing;
        const per = sr / rate, irregular = 0.72 + 0.15 * gravel, loud = 1.55 * pow(roll, 0.7) * (1 - 0.15 * skate);
        const stone = (asphalt * 0.62 + concrete * 0.4) * loud * sqrt(per) * 0.26 * patchy;
        S.patch.set(rate * 1.15, 0.95); const soft = 1 - exp(-TAU * rate * 1.9 / sr);
        S.macro.set(18 + vv * 6, 0.6); S.grit.set(3600 * S.k + 55 * v, 1.3); S.scrub.set(1300 + 40 * v, 0.7);
        const rumble = (asphalt * (0.62 + 0.6 * q[6]) + concrete * 0.42 + gravel * 1.7 + grass * 0.4) * loud * patchy * (1 - 0.55 * skate);
        const gritP = 1 - 2 * min(0.45, vv * (1.6 + 5 * q[6]) * hard / sr), gritA = (asphalt + concrete * 0.3) * loud * 2.6 * (1 + 0.45 * skate);
        const scrub = lean * lean * loud * 0.07 * hard, airy = 0.009 * loud * hard;
        const crunch = 1 + 0.55 * S.crunch.step(6, n), pebbleP = 1 - 2 * min(0.4, vv * 62 / sr), pebbles = gravel * pow(roll, 0.7) * 6 * max(crunch, 0.15);
        const tuft = max(0.1, 1 + 0.55 * S.tuft.step(2 + v * 0.5, n)), swish = grass * pow(roll, 1.1) * 0.13 * tuft, thud = grass * pow(roll, .7) * 2.6 * tuft;
        if (gravel > 0.001) { S.pebble[0].set(620 * S.k, 1.6); S.pebble[1].set(1500 * S.k, 1.8); S.pebble[2].set(3500 * S.k, 1.5); }
        if (grass > 0.001) S.swish.set(2300 * S.k + 40 * v, 0.6);
        const wear = 0.26 * asphalt + 0.6 * concrete + 0.1 * gravel, whirr = (0.02 * asphalt + 0.05 * concrete) * loud * (1 + 2 * skate);
        const i0 = turn * S.spin[0] / sr * 256, i1 = turn * S.spin[1] / sr * 256, wood = (hard + gravel * 0.75 + grass * 0.12) * (1 - 0.82 * skate), frame = skate * (hard + gravel * 0.7 + grass * 0.1);
        const r0 = S.rub[0], r1 = S.rub[1];
        let h0 = 0, h1 = 0, dh0 = 0, dh1 = 0, N0 = 0, N1 = 0;
        if (sliding) {
          const g0 = clamp(1 + 0.42 * S.grip[0].step(5, n), 0.1, 1.9), g1 = clamp(1 + 0.42 * S.grip[1].step(6.5, n), 0.1, 1.9);
          N0 = (0.24 + 0.4 * slide + 0.25 * chirp) * g0; N1 = (0.22 + 0.4 * slide + 0.25 * chirp) * g1;
          h0 = S.h[0]; h1 = S.h[1];
          dh0 = (TAU * f0 * spread[e] * (0.88 + 0.13 * g0 + 0.035 * S.bend[0].step(4, n)) / sr - h0) / n;
          dh1 = (TAU * f0 * spread[e + 2] * (0.88 + 0.13 * g1 + 0.035 * S.bend[1].step(4, n)) / sr - h1) / n;
          if (!h0) { h0 += dh0 * n; h1 += dh1 * n; dh0 = dh1 = 0; }
        }
        let n0 = S.next[0], n1 = S.next[1], p0 = S.phase[0], p1 = S.phase[1], ld = S.load, slow = S.slow, far = S.far, dull = S.dull;
        let hp = hop, hl = hopLen, hd = hopDeep, a = gh, b = gs;
        for (let i = 0; i < n; i++) {
          ld += dl;
          p0 += i0; if (p0 >= 256) p0 -= 256;
          p1 += i1; if (p1 >= 256) p1 -= 256;
          const m0 = worn[p0 | 0], m1 = worn[p1 | 0], noise = R.n(), u = R.n(), eps = noise * TINY;
          let hit = 0;
          if (--n0 <= 0) { const z = R.n(); n0 += per * max(0.05, 1 + irregular * R.n()); hit += z * (0.5 + z * z * 1.5) * (1 + wear * m0); }
          if (--n1 <= 0) { const z = R.n(); n1 += per * max(0.05, 1 + irregular * R.n()); hit += z * (0.5 + z * z * 1.5) * (1 + wear * m1); }
          far += (S.patch.lp(hit * stone + eps) - far) * soft;                   // the contact patch cannot follow stones shorter than itself
          slow += (far - slow) * 0.035;                                      // what the wood takes up
          let body = slow * 1.5 + S.macro.lp(noise) * rumble + (m0 + m1) * whirr + eps, top = eps;
          if (u > gritP) { const z = R.n(); top += z * z * z * gritA; }
          top = S.grit.bp(top + noise * airy);
          if (scrub > 1e-4) top += S.scrub.bp(noise) * scrub;
          if (gravel > 0.001) {
            let z = eps, c = 0.5;
            if (R.n() > pebbleP) { z = R.n(); z *= abs(z) * pebbles; c = R.u(); }
            top += S.pebble[0].bp(c < 0.45 ? z * 1.5 : z * 0.2) + S.pebble[1].bp(c > 0.25 && c < 0.8 ? z : z * 0.15) + S.pebble[2].bp(c > 0.6 ? z * 0.8 : z * 0.06);
            body += z * 0.6;
          }
          if (busy) { body += S.force[i]; const c = S.click[i] * noise; top += S.clack.bp(c) * 2.8 + S.tick.bp(c) * 0.9; }
          if (sliding) {
            hp += dHop * hl; if (hp >= 1) { hp -= 1; hl = 0.75 + 0.5 * R.u(); hd = R.u(); }
            a += dgh; b += dgs; h0 += dh0; h1 += dh1;
            const grab = 1 - (0.25 + 0.5 * hd) * (hp < 0.3 ? hp / 0.3 : (1 - hp) / 0.7), raw = 1 + S.raw.lp(u) * 2.6;           // trucks hop: "skrrr"
            const x = r0.run(h0 * (0.985 + 0.015 * raw), belt, N0 * max(raw, 0.05) * grab) + r1.run(h1 * (0.985 + 0.015 * raw), belt, N1 * max(raw, 0.05) * grab);
            const slip = 0.35 + 0.35 * (abs(r0.u) + abs(r1.u)), z = S.hiss.bp(noise) * slip * b * (0.4 + 0.8 * grab);
            dull += (z - dull) * 0.6;
            top += (S.mouth.bp(x) + S.bark.bp(x) * 0.42 + x * 0.06) * a + dull;
            body += (grab - 0.7) * b * 0.8;
          }
          let x = S.deck.run(body) * wood + (far * 0.8 + top);
          if (frame > 1e-3) x += S.frame.run(body + top * 0.5) * frame;
          if (grass > 0.001) x += S.swish.bp(noise) * swish + S.soil.run(body * thud);
          o[i] = x * ld;
        }
        S.next[0] = n0; S.next[1] = n1; S.phase[0] = p0; S.phase[1] = p1; S.slow = slow; S.far = far; S.dull = dull; S.load = load1; S.h[0] = h0; S.h[1] = h1;
        if (e) { hop = hp; hopLen = hl; hopDeep = hd; gh = a; gs = b; }
      }

      /* the glove's puck */
      const g1 = q[11] * pow(clamp(v / 16, 0, 1.4), 0.8) * max(0.2, 0.7 + 0.3 * chatter.step(22, n)) * 0.5;
      if (g1 > 1e-4 || gg > 1e-5) {
        const dg = (g1 - gg) / n, per = sr / (vv / 0.0085), l = panL(lean * 0.8), rr = panR(lean * 0.8), cL = out[0], cR = out[1];
        for (let i = 0; i < n; i++) {
          gg += dg;
          let x = r.n() * 0.1;
          if (--puck <= 0) { puck += per * (1 + 0.6 * r.n()); x += r.n() * sqrt(per) * 0.55; }
          const z = nail.run(x) * gg * 3 + x * gg * 0.12;
          cL[i] += z * l; cR[i] += z * rr;
        }
      }

      /* wind */
      const level = q[12], hz = q[13], buffet = q[14], pan = q[15], g0 = gust.step(0.3, n), g2 = swell.step(1.2, n);
      flapNext -= n;
      if (flapNext <= 0) {
        flapNext += sr / (4 + 0.5 * v) * (1 + 0.45 * r.n());
        if (r.u() > 0.35) flapSide ^= 1;
        side[flapSide].flapGain = q[16] * (0.35 + 0.65 * r.u()); side[flapSide].flapEnv = 1;
      }
      const fd = exp(-1 / (0.011 * sr));
      for (let e = 0; e < 2; e++) {
        const S = side[e], o = out[e + 2], R = S.rand, lee = clamp((e ? -1 : 1) * pan, -1, 1);           // pan > 0: more wind on the right, the left ear in the lee
        const lift = 0.2 * g0 + 0.13 * g2 + 0.12 * S.gust.step(0.7, n), wub = max(0.12, 1 + buffet * 0.55 * S.buff.step(7 + 0.2 * v, n));
        const to = level * exp(lift) * (1 - 0.42 * max(lee, 0) + 0.16 * max(-lee, 0)), dg = (to - S.gw) / n;
        const bend = hz * exp(0.4 * lift) * (1 - 0.3 * max(lee, 0)), open = 1 - exp(-TAU * bend * 1.9 / sr);
        S.roar.set(50 + bend * 0.26, 0.6); S.rush.set(bend * 0.8, 0.5); S.whistle.set(bend * 1.55 * (1 + 0.06 * S.wander.step(0.8, n)), 10); S.air.set(3200 + bend, 0.5);
        let g = S.gw, env = S.flapEnv, r2 = S.rush2;
        const fg = S.flapGain;
        for (let i = 0; i < n; i++) {
          g += dg; env *= fd;
          const x = R.n(), z = R.n();
          r2 += (S.rush.bp(z) - r2) * open;
          o[i] = g * (S.roar.lp(x) * 1.55 * wub + r2 * 0.62 + S.whistle.bp(x) * 0.16 + S.air.bp(z) * 0.02) + S.flap.bp(x) * env * fg;
        }
        S.gw = g; S.rush2 = r2; S.flapEnv = env;
      }
    }, 4);
  };

  /** Places a mono voice between the ears: level, arrival time, the shadow of the head, and air that swallows the top with distance. */
  class Place {
    ring = new Float32Array(64); w = 0; l = 0; r = 0; dl = 0; dr = 0; far = 0; sl = 0; sr = 0;
    gl = 0; gr = 0; hl = 1; hr = 1; tl = 0; tr = 0; kl = 1; kr = 1; ka = 1;
    aim(gain        , pan        , dist        , n        ) {
      const late = 0.00064 * sr;
      this.gl = (gain * panL(pan * 0.85) * 1.3 - this.l) / n; this.gr = (gain * panR(pan * 0.85) * 1.3 - this.r) / n;
      this.tl = (max(0, pan) * late - this.dl) / n; this.tr = (max(0, -pan) * late - this.dr) / n;
      this.kl = 1 - exp(-TAU * (17000 - 13500 * max(0, pan)) / sr); this.kr = 1 - exp(-TAU * (17000 - 13500 * max(0, -pan)) / sr);
      this.ka = 1 - exp(-TAU * (700 + 17000 * exp(-dist / 28)) / sr);
    }
    add(x        , L              , R              , i        ) {
      const ring = this.ring, w = this.w = (this.w + 1) & 63;
      ring[w] = this.far += (x - this.far) * this.ka;
      this.l += this.gl; this.r += this.gr; const a = this.dl += this.tl, b = this.dr += this.tr, ai = a | 0, bi = b | 0;
      const xl = ring[(w - ai) & 63], xr = ring[(w - bi) & 63];
      this.sl += (xl + (ring[(w - ai - 1) & 63] - xl) * (a - ai) - this.sl) * this.kl;
      this.sr += (xr + (ring[(w - bi - 1) & 63] - xr) * (b - bi) - this.sr) * this.kr;
      L[i] += this.sl * this.l; R[i] += this.sr * this.r;
    }
    below(level        ) { return this.l < level && this.r < level; }
  }

  /* ------------------------------------------------------------------ cars and other riders */
  const movers = (seed        )        => {
    const r = new Rand(seed + 101), CP = 7, RP = 6, base = 1 + cars * CP;
    const tau = [0];
    for (let i = 0; i < cars; i++) tau.push(.03, .025, .02, .04, .2, 0, .012);
    for (let i = 0; i < riders; i++) tau.push(.03, .025, .02, .04, .06, .02);
    const smooth = smoother(tau);
    // Cylinders are never alike; that is what makes an idle burble instead of hum.  Order: wagon, pickup (V8), van (rear boxer).
    const kinds = [
      { fire: [1, .84, .95, .88], idle: 1150, rev: 118, pipe: [94, 208, 455], mix: [1.1, .8, .42], clatter: .1, tyre: 1, tread: 0.3, air: .8, horn: [415, 523] },
      { fire: [1, .62, .9, .74, .97, .56, .93, .8], idle: 900, rev: 82, pipe: [72, 152, 335], mix: [1.6, 1.15, .5], clatter: .05, tyre: 1.1, tread: 0.75, air: 1, horn: [349, 440] },
      { fire: [1, .9, .97, .78], idle: 1250, rev: 140, pipe: [118, 262, 640], mix: [.8, .9, .7], clatter: .5, tyre: .9, tread: 0.25, air: 1.35, horn: [466, 466 * 1.26] },
    ];
    const car = Array.from({ length: cars }, (_, i) => ({
      rand: new Rand(seed * 13 + i + 20), at: new Place(), ph: r.u(), cyl: 0, env: 0, slow: 0, kind: 0,
      pipe: [new Svf(), new Svf(), new Svf()], tick: new Svf(), roar: new Svf(), hum: new Svf(), rush: new Svf(), hp: [0, 0], he: [0, 0], h1: new Svf(), h2: new Svf(), load: new Drift(r),
    }));
    const rider = Array.from({ length: riders }, (_, i) => ({
      rand: new Rand(seed * 17 + i + 40), at: new Place(), next: 0, patch: new Svf(), wood: new Svf(), rub: [new Rub(), new Rub()], mouth: new Svf(), hiss: new Svf(), hop: 0, grip: new Drift(r),
    }));

    return varispeed((out, n, p) => {
      const q = smooth(p, n), L = out[0], R = out[1];
      L.fill(0, 0, n); R.fill(0, 0, n);
      for (let c = 0; c < cars; c++) {
        const C = car[c], o = 1 + c * CP, dist = q[o + 3], horn = q[o + 6];
        let gain = q[o];
        if (C.kind !== q[o + 5]) { if (C.at.below(0.004)) C.kind = q[o + 5]; else gain = 0; }      // another kind of car takes over once the last one is out of hearing
        if (gain < 1e-5 && C.at.below(1e-5)) continue;
        const K = kinds[C.kind | 0] ?? kinds[0], d = q[o + 2], v = q[o + 4], N = K.fire.length, rnd = C.rand;
        C.at.aim(gain, q[o + 1], dist, n);
        const inc = (K.idle + K.rev * v) * (1 + 0.012 * C.load.step(0.7, n)) / 120 * N * d / sr, dec = exp(-d / (0.0024 * sr));
        C.pipe[0].set(K.pipe[0] * d, 1.7); C.pipe[1].set(K.pipe[1] * d, 1.5); C.pipe[2].set(K.pipe[2] * d, 1.2); C.tick.set(1850 * d, 1.1);
        C.roar.set(980 * d, 0.75); C.hum.set(360 * d, 1); C.rush.set(520 * d, 0.6);
        const tyre = K.tyre * pow(v / 14, 1.6) * 0.62 * DENSE, tread = tyre * K.tread, near = clamp(3.4 / (dist + 0.4), 0, 1), rush = near * near * K.air * 2.1 * DENSE;
        const [m0, m1, m2] = K.mix, tk = K.clatter * 2.4 * DENSE, rough = 0.35 * DENSE, lag = 192 / sr;
        let { ph, env, slow } = C, [q0, q1] = C.hp, [e0, e1] = C.he;
        const i0 = K.horn[0] * d / sr, i1 = K.horn[1] * d / sr, hd = exp(-d / (0.0004 * sr)), mean = (i0 + i1) * hd / (1 - hd);
        if (horn > 1e-3) { C.h1.set(2350 * d, 1.1); C.h2.set(820 * d, 0.9); }
        for (let i = 0; i < n; i++) {
          const w = rnd.n(), z = rnd.n();
          ph += inc;
          if (ph >= 1) { ph -= 1; C.cyl = (C.cyl + 1) % N; env += K.fire[C.cyl] * (1 + 0.07 * w); }
          env *= dec; slow += (env - slow) * lag;
          const e = env - slow + z * env * rough;
          let x = C.pipe[0].bp(e) * m0 + C.pipe[1].bp(e) * m1 + C.pipe[2].bp(e) * m2 + C.tick.bp(z * env * env) * tk;
          x = x * 0.42 + C.roar.bp(w) * tyre * (1 + 0.5 * near) + C.hum.bp(w) * tread + C.rush.lp(z) * rush;
          if (horn > 1e-3) {
            q0 += i0; if (q0 >= 1) { q0 -= 1; e0 += 1 + 0.05 * w; }
            q1 += i1; if (q1 >= 1) { q1 -= 1; e1 += 1 + 0.05 * z; }
            e0 *= hd; e1 *= hd;
            const b = e0 + e1 - mean;
            x += (C.h1.bp(b) * 1.5 + C.h2.bp(b) * 1.1 + b * 0.2) * horn * 0.62;
          }
          C.at.add(x, L, R, i);
        }
        C.ph = ph; C.env = env; C.slow = slow; C.hp[0] = q0; C.hp[1] = q1; C.he[0] = e0; C.he[1] = e1;
      }
      for (let c = 0; c < riders; c++) {
        const S = rider[c], o = base + c * RP, gain = q[o], rnd = S.rand;
        if (gain < 1e-5 && S.at.below(1e-5)) continue;
        const d = q[o + 2], dist = q[o + 3], v = max(q[o + 4], 0.3), slide = clamp(q[o + 5], 0, 1), roll = pow(v / 20, 1.1);
        S.at.aim(gain, q[o + 1], dist, n);
        const rate = v / 0.0125, per = sr / rate, stone = roll * sqrt(per) * 0.34 * DENSE, wood = roll * 0.16 * DENSE, bang = slide > 0.01;
        S.patch.set(rate * 1.15 * d, 0.95); S.wood.set(195 * d, 1.1);
        const howl = ramp(slide, 0.15, 0.8) * min(1, v / 9) * 0.9, hiss = slide * pow(v / 16, 0.7) * 0.6 * DENSE, grip = clamp(1 + 0.4 * S.grip.step(5, n), .2, 1.8), h = TAU * (320 + 22 * v) * (0.86 + 0.14 * grip) * d / sr;
        if (bang) { S.mouth.set((320 + 22 * v) * 1.5 * d, 0.8); S.hiss.set((1900 + 45 * v) * d, 0.6); }
        const hop = (34 + 3.1 * v) * d / sr;
        for (let i = 0; i < n; i++) {
          const w = rnd.n(), z = rnd.n();
          let hit = z * TINY;
          if (--S.next <= 0) { S.next += per * max(0.05, 1 + 0.7 * w); hit += z * (0.5 + z * z * 1.5) * stone; }
          const f = S.patch.lp(hit);
          let x = f + S.wood.bp(f * 1.6 + w * wood) * 0.9;
          if (bang) {
            S.hop += hop; if (S.hop >= 1) S.hop -= 1;
            const g = 1 - 0.45 * S.hop, N = (0.3 + 0.35 * slide) * grip * g;
            const s = S.rub[0].run(h, 1.05, N) + S.rub[1].run(h * 1.27, 1.05, N);
            x += (S.mouth.bp(s) + s * 0.12) * howl + S.hiss.bp(w) * hiss * g;
          }
          S.at.add(x, L, R, i);
        }
      }
    }, 2);
  };

  /* ------------------------------------------------------------------ the place: surf, grass and leaves in the wind, crickets */
  const place = (seed        )        => {
    const r = new Rand(seed + 301), smooth = smoother([0, .1, .5, .5, .5, .5]);
    const wave = [0, 1, 2].map(i => ({
      rand: new Rand(seed * 19 + i + 60), age: 0.6 - i * 3.1, build: 1.5, amp: .8, from: -0.4 + 0.4 * i, to: 0.3 - 0.3 * i, size: 1, soft: 0.2, again: 0.9, more: 0.5, churn: new Drift(r),
      low: new Svf(), boom: new Svf(), body: [new Svf(), new Svf()], fizz: [new Svf(), new Svf()], g: new Float64Array(5),
    }));
    const ear = [0, 1].map(e => ({ rand: new Rand(seed * 23 + e + 80), wash: new Svf().set(e ? 400 : 370, 0.4), grass: new Svf(), leaf: new Svf(), stalk: new Svf(), gust: new Drift(r), breath: new Drift(r), ga: 0, gb: 0, gc: 0 }));
    const gust = new Drift(r), lull = new Drift(r);
    // Crickets sit beside the road, so they pass by.  Field crickets chirp in threes and fours, tree crickets trill.
    const bug = Array.from({ length: 6 }, (_, i) => ({ x: (r.u() * 2 - 0.6) * 28, z: (i & 1 ? 1 : -1) * (2.5 + 9 * r.u()), hz: i < 4 ? 4350 + 800 * r.u() : 2950 + 350 * r.u(), trill: i >= 4,
      rate: i < 4 ? 1.9 + 1.1 * r.u() : 0, pulse: i < 4 ? 33 + 8 * r.u() : 44 + 7 * r.u(), beats: 3 + (r.u() * 2 | 0), t: r.u(), ph: 0, gl: 0, gr: 0, on: 1 }));

    return varispeed((out, n, p) => {
      const q = smooth(p, n), v = q[1], sea = clamp(q[2], 0, 1), trees = clamp(q[3], 0, 1), field = clamp(q[4], 0, 1), night = clamp(q[5], 0, 1), L = out[0], R = out[1], T = n / sr;
      L.fill(0, 0, n); R.fill(0, 0, n);
      const g0 = gust.step(0.12, n), g1 = lull.step(0.45, n);

      if (sea > 0.003) {
        const near = pow(sea, 1.35) * DENSE * (1 + 0.35 * night), clear = min(1.1, 0.3 + 0.7 * sea + 0.2 * night);      // still air carries further
        for (const W of wave) {
          W.age += T;
          if (W.age < 0) continue;
          // A wave breaks along its length, so it comes down over half a second, and often a second stretch follows.
          const t = W.age - W.build, u = t - W.again, late = u > 0 ? W.more * pow(1 - exp(-u / (W.soft * 1.4)), 2) : 0, hit = t > 0 ? pow(1 - exp(-t / W.soft), 2) : 0, s = min(1, W.age / W.build);
          if (t > 9) { W.age = -r.u() * 3.5; W.build = 1.1 + 1.1 * r.u(); W.amp = 0.45 + 0.75 * r.u(); W.size = 0.8 + 0.5 * r.u(); W.soft = 0.1 + 0.2 * r.u() + 0.12 * (1 - sea); W.again = 0.5 + 1.3 * r.u(); W.more = 0.7 * r.u(); W.from = r.n() * 0.8; W.to = clamp(W.from + r.n() * 0.9, -0.9, 0.9); W.g.fill(0); continue; }
          const churn = 1 + 0.3 * W.churn.step(9, n), a = W.amp * near;
          const body = a * churn * (t < 0 ? 0.16 * s * s * s : 0.16 * exp(-t / 0.3) + hit * (0.7 * exp(-t / 0.8) + 0.32 * exp(-t / 2.4)) + late * 0.7 * exp(-u / 0.7));
          const fizz = a * (t < 0 ? 0 : (1 - exp(-t / 0.35)) * exp(-t / 2.3) * 0.2), boom = a * (hit * exp(-t / 0.45) * 1.25 + late * exp(-u / 0.4) * 0.8), low = a * (t < 0 ? 0.55 * s * s : 0.55 * exp(-t / 1.2));
          const where = W.from + (W.to - W.from) * clamp(t / 3, 0, 1), pl = panL(where) * 1.2, pr = panR(where) * 1.2;
          const fc = ((t < 0 ? 380 + 420 * s : 750 + hit * 2900 * exp(-t / 0.75) + late * 1500 * exp(-u / 0.6) + 800 * exp(-t / 2.5)) / W.size) * clear;
          W.low.set(120 / W.size, 0.6); W.boom.set(62 / W.size, 0.9);
          for (let e = 0; e < 2; e++) { W.body[e].set(fc * (1 + 0.06 * e), 0.6); W.fizz[e].set((3300 + 400 * e) * clear, 0.55); }
          const G = W.g, to0 = body, to1 = fizz, to2 = boom, to3 = low, d0 = (to0 - G[0]) / n, d1 = (to1 - G[1]) / n, d2 = (to2 - G[2]) / n, d3 = (to3 - G[3]) / n, rnd = W.rand;
          const [b0, b1] = W.body, [f0, f1] = W.fizz;
          let a0 = G[0], a1 = G[1], a2 = G[2], a3 = G[3];
          for (let i = 0; i < n; i++) {
            a0 += d0; a1 += d1; a2 += d2; a3 += d3;
            const x = rnd.n(), y = rnd.n(), m = W.low.lp(x) * a3 * 1.7 + W.boom.lp(y) * a2 * 2.2;
            L[i] += (b0.lp(x) * a0 + f0.bp(x) * a1 + m) * pl; R[i] += (b1.lp(y) * a0 + f1.bp(y) * a1 + m) * pr;
          }
          G[0] = a0; G[1] = a1; G[2] = a2; G[3] = a3;
        }
      }

      for (let e = 0; e < 2; e++) {
        const E = ear[e], o = out[e], rnd = E.rand, lift = 0.42 * g0 + 0.22 * g1 + 0.18 * E.gust.step(0.6, n), g = exp(lift) * (1 - 0.4 * night);
        const wash = pow(sea, 1.35) * 0.2 * DENSE * (1 + 0.25 * E.breath.step(0.2, n)), grass = field * 0.034 * g * DENSE, leaves = trees * 0.06 * g * DENSE;
        if (wash + grass + leaves < 1e-5 && E.ga + E.gb + E.gc < 1e-5) continue;
        E.grass.set(2500 * exp(0.3 * lift), 0.6); E.leaf.set(1250 * exp(0.35 * lift), 0.5); E.stalk.set(4700, 1.3);
        const da = (wash - E.ga) / n, db = (grass - E.gb) / n, dc = (leaves - E.gc) / n, few = 1 - 2 * clamp(g * g * 260 / sr, 0, 0.3), tick = 4.5 * DENSE;
        for (let i = 0; i < n; i++) {
          const x = rnd.n(), y = rnd.n(), a = E.ga += da, b = E.gb += db, c = E.gc += dc;
          o[i] += E.wash.bp(x) * a + E.grass.bp(y) * b + E.leaf.bp(y) * c + E.stalk.bp(y > few ? x * tick : x * TINY) * (b + c * 0.35);      // stalks and leaves ticking together
        }
      }

      const song = (max(trees, field) + 1.2 * night) * 0.04;
      if (song > 1e-4) for (const B of bug) {
        B.x -= v * T;
        if (B.x < -26) { B.x += 60 + 30 * r.u(); B.z = (r.u() < 0.5 ? -1 : 1) * (2.5 + 9 * r.u()); B.on = r.u() < 0.8 ? 1 : 0; }
        const d = sqrt(B.x * B.x + B.z * B.z), g = B.on * song * (B.trill ? 0.6 : 1) * clamp(1 - d / 60, 0, 1) * 5 / (d + 3), pan = B.z / d;
        const gl = g * panL(pan * 0.85), gr = g * panR(pan * 0.85), dl = (gl - B.gl) / n, dr = (gr - B.gr) / n, inc = TAU * B.hz * (1 + v * B.x / (d * 343)) / sr;
        const step = 1 / sr, edge = 0.004;
        for (let i = 0; i < n; i++) {
          B.gl += dl; B.gr += dr; B.t += step;
          let env = 0;
          if (B.trill) { const k = B.t * B.pulse, f = k - floor(k); env = f < 0.5 ? sin(f * TAU) : 0; if (B.t > 9) B.t = -0.7 * r.u(); if (B.t < 0) env = 0; }
          else {
            if (B.t * B.rate >= 1) B.t = -0.12 * r.u() * (r.u() < 0.1 ? 14 : 1);
            const k = B.t * B.pulse;
            if (k >= 0 && k < B.beats) { const f = (k - floor(k)) / B.pulse, len = 0.62 / B.pulse; env = f < len ? min(1, f / edge, (len - f) / edge) : 0; }
          }
          if (env > 0) { B.ph += inc; if (B.ph > TAU) B.ph -= TAU; const s = sin(B.ph) * env; L[i] += s * B.gl; R[i] += s * B.gr; }
        }
      }
    }, 2);
  };

  /* ------------------------------------------------------------------ master limiter */
  const limiter = (ceiling        ) => {
    const H = 64, D = 3 * H, buf = [new Float32Array(D), new Float32Array(D)], soon = new Float64Array(3).fill(1), back = 1 - exp(-H / (sr * 0.14));
    let w = 0, g = 1, at = 0;
    return (inp                , out                , n        ) => {
      const [a, b] = inp, [x, y] = out, [p, q] = buf;
      for (let o = 0; o < n; o += H) {
        let peak = 0;
        for (let i = o; i < o + H; i++) { const u = abs(a[i]), v = abs(b[i]); if (u > peak) peak = u; if (v > peak) peak = v; }
        // What leaves now came in three hops ago; the targets of that hop and the two behind it are known, so the gain is down before the peak arrives.
        const need = min(soon[0], soon[1], soon[2]);
        const to = min(need, g + (1 - g) * back), d = (to - g) / H;
        soon[at] = peak > ceiling ? ceiling / peak : 1; at = (at + 1) % 3;
        for (let i = o; i < o + H; i++) {
          g += d;
          const u = p[w], v = q[w];
          p[w] = a[i]; q[w] = b[i]; w = w + 1 === D ? 0 : w + 1;
          x[i] = u * g; y[i] = v * g;
        }
        g = to;
      }
    };
  };

  return { ride, movers, place, limiter };
})(sampleRate, 4, 4);
const H = (function kernels(sr        , cars        , riders        , ratio = 1)          {
  const PI = Math.PI, TAU = PI * 2, { exp, sin, cos, abs, min, max, pow, sqrt, tan, floor, ceil, log } = Math;
  const clamp = (x        , a        , b        ) => x < a ? a : x > b ? b : x;
  const ramp = (x        , a        , b        ) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
  const DENSE = sqrt(sr / 48000);              // white noise times this is equally loud at every rate
  const TINY = 1e-10;                          // a trace of noise keeps filter states out of the denormal range when a source falls silent

  /** White noise and random numbers. */
  class Rand {
    s        ;
    constructor(seed        ) { this.s = Math.imul(seed + 1, 0x9e3779b1) | 0; }
    n() { return (this.s = (Math.imul(this.s, 1664525) + 1013904223) | 0) * 4.656612873077393e-10; }     // -1..1
    u() { return this.n() * 0.5 + 0.5; }                                                                   // 0..1
    exp() { return -log(this.u() + 1e-9); }                                                                // mean 1
  }

  /** Trapezoidal state-variable filter: stays stable while its frequency moves. */
  class Svf {
    a = 0.1 * TINY; b = 0.1 * TINY; g = 0.1 * TINY; k = 1.1; c1 = 0.1; c2 = 0.1; c3 = 0.1;
    set(hz        , q        ) {
      const g = tan(PI * clamp(hz, 12, sr * 0.45) / sr), k = 1 / q;
      this.k = k; this.c1 = 1 / (1 + g * (g + k)); this.c2 = g * this.c1; this.c3 = g * this.c2;
      return this;
    }
    lp(x        ) {
      const v3 = x - this.b, v1 = this.c1 * this.a + this.c2 * v3, v2 = this.b + this.c2 * this.a + this.c3 * v3;
      this.a = 2 * v1 - this.a; this.b = 2 * v2 - this.b; this.g = v1;
      return v2;
    }
    bp(x        ) { this.lp(x); return this.g * this.k; }          // 0 dB at the centre
    hp(x        ) { const l = this.lp(x); return x - this.k * this.g - l; }
  }

  /** A struck body: parallel damped modes. */
  class Modes {
    n        ; b1              ; b2              ; g              ; y1              ; y2              ; x1 = 0.1 * TINY; x2 = 0.1 * TINY;
    constructor(f          , q          , g          ) {
      this.n = f.length;
      const A = () => new Float64Array(this.n);
      this.b1 = A(); this.b2 = A(); this.g = A(); this.y1 = A(); this.y2 = A();
      f.forEach((hz, i) => {
        const r = exp(-PI * hz / q[i] / sr);
        this.b1[i] = 2 * r * cos(TAU * hz / sr); this.b2[i] = -r * r; this.g[i] = g[i] * (1 - r * r) * 0.5;
      });
    }
    run(x        ) {
      const { n, b1, b2, g, y1, y2 } = this, d = x - this.x2;
      this.x2 = this.x1; this.x1 = x;
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const y = d * g[i] + b1[i] * y1[i] + b2[i] * y2[i];
        y2[i] = y1[i]; y1[i] = y; sum += y;
      }
      return sum;
    }
  }

  /** Slow random wander for gusts, load shifts and drift.  Advanced once per block, about unit variance, clipped at 2. */
  class Drift {
    v = 0; t = 0; r      ;
    constructor(r      ) { this.r = r; }
    step(hz        , n        ) {
      const k = 1 - exp(-TAU * hz * n / sr);
      this.t += this.r.n() * 1.732 * sqrt(k * (2 - k)) - this.t * k;
      this.v += (this.t - this.v) * min(1, k * 1.5);
      return clamp(this.v * 1.25, -2, 2);
    }
  }

  /** Smooths a parameter list block by block; `tau` in seconds, 0 = take it as it is.  Parameter `slow` falls with its own time `fall`. */
  const smoother = (tau          , slow = -1, fall = 0) => {
    const v = new Float64Array(tau.length);
    let first = true;
    return (p                   , n        ) => {
      for (let i = 0; i < v.length; i++) {
        const d = p[i] - v[i];
        v[i] = first || !tau[i] || abs(d) < 1e-9 ? p[i] : v[i] + d * (1 - exp(-n / (sr * (i === slow && d < 0 ? fall : tau[i]))));
      }
      first = false;
      return v;
    };
  };

  /** Tape-style slow motion: the inner voice renders its own time, the output reads it at `rate` (p[0]). */
  const varispeed = (inner       , channels        )        => {
    const N = 128, buf = Array.from({ length: channels }, () => new Float32Array(N + 4)), view = buf.map(b => b.subarray(4)), fresh = buf.map(() => new Float32Array(N));
    let pos = 0, on = false;
    const next = (p                   ) => { for (const b of buf) { b[0] = b[N]; b[1] = b[N + 1]; b[2] = b[N + 2]; b[3] = b[N + 3]; } inner(view, N, p); };
    return (out, n, p) => {
      const rate = clamp(p[0], 0.1, 1) * ratio;
      if (rate > 0.9995 && !on) {
        inner(out, n, p);
        for (let c = 0; c < channels; c++) for (let i = 0; i < 4; i++) buf[c][N + i] = out[c][n - 4 + i];      // so that slow motion starts without a step
        return;
      }
      if (!on) { on = true; pos = N + 2; }
      for (let i = 0; i < n; i++) {
        if (pos >= N) { pos -= N; next(p); }
        const k = pos | 0, f = pos - k;
        for (let c = 0; c < channels; c++) {
          const b = buf[c], a0 = b[k], a1 = b[k + 1], a2 = b[k + 2], a3 = b[k + 3];
          out[c][i] = a1 + 0.5 * f * (a2 - a0 + f * (2 * a0 - 5 * a1 + 4 * a2 - a3 + f * (3 * (a1 - a2) + a3 - a0)));
        }
        pos += rate;
      }
      if (rate > 0.9995) {                                                                                   // full speed again: fade over to the direct way within this block
        on = false; inner(fresh, n, p);
        for (let c = 0; c < channels; c++) {
          const o = out[c], q = fresh[c];
          for (let i = 0; i < n; i++) o[i] += (q[i] - o[i]) * (i + 1) / n;
          for (let i = 0; i < 4; i++) buf[c][N + i] = q[n - 4 + i];
        }
      }
    };
  };

  /** Equal-power pan as [left, right]. */
  const panL = (p        ) => cos((clamp(p, -1, 1) + 1) * PI / 4), panR = (p        ) => sin((clamp(p, -1, 1) + 1) * PI / 4);

  /** Stick-slip: a mass on a spring rubbing on a moving belt.  Gives the squeal of urethane its cracks and its hoarseness.
   *  Returns the friction force; `h` = angular step, `belt` = sliding speed, `N` = load, all without units. */
  class Rub {
    y = 0; w = 0.01; u = 0; dc = 0;
    run(h        , belt        , N        ) {
      const u = belt - this.w, f = 0.3 * u / (0.0225 + u * u) * N;
      this.w += h * (f - this.y - 0.05 * this.w); this.y += h * this.w; this.u = u;
      this.dc += (f - this.dc) * 0.01;
      return f - this.dc;
    }
  }

  /* ------------------------------------------------------------------ the board on the road, and the wind */
  const ride = (seed        )        => {
    const r = new Rand(seed), N = 128, WHEELBASE = 0.74;
    const smooth = smoother([0, .05, .03, .03, .03, .03, .1, .008, .014, .05, .06, .03, .12, .12, .15, .08, .1, .05], 8, .05);

    // One set per side.  Deck, trucks and stones differ a little between them, as on a real board.
    const side = [0, 1].map(e => {
      const k = e ? 1.034 : 0.977;
      return {
        rand: new Rand(seed * 7 + e + 1), k, next: [0, 5], phase: [e * 77, 128 + e * 50], spin: e ? [1.0031, 0.9957] : [0.9976, 1.0052],
        patch: new Svf(), macro: new Svf(), grit: new Svf(), scrub: new Svf(), swish: new Svf(), pebble: [new Svf(), new Svf(), new Svf()],
        clack: new Svf().set(1500 * k, 0.7), tick: new Svf().set(3900 * k, 0.8), slow: 0, far: 0, load: 0, crunch: new Drift(r), tuft: new Drift(r), patchy: new Drift(r),
        deck: new Modes([112, 171, 238, 322, 418, 610, 960, 1730].map(f => f * k), [4, 5.5, 6.5, 7, 7.5, 5, 6, 5], [1.1, 1.1, 1, .9, .75, .34, .2, .1]),
        frame: new Modes([655, 1010, 1590, 2480].map(f => f * k), [7, 8, 8, 6], [1, .9, .7, .4]),                    // the metal frame below a shoe
        soil: new Modes([58 * k, 92 * k, 141 * k], [2.2, 2.4, 2.6], [1.2, 1, .5]),
        force: new Float64Array(N), click: new Float64Array(N),
        // urethane at this end of the axles
        rub: [new Rub(), new Rub()], h: [0, 0], grip: [new Drift(r), new Drift(r)], bend: [new Drift(r), new Drift(r)], raw: new Svf(),
        mouth: new Svf(), bark: new Svf(), hiss: new Svf(), dull: 0,
        // wind at this ear
        roar: new Svf(), rush: new Svf(), rush2: 0, whistle: new Svf(), air: new Svf(), gust: new Drift(r), buff: new Drift(r), wander: new Drift(r),
        flap: new Svf().set(560 * k, 0.9), flapEnv: 0, flapGain: 0, gw: 0,
      };
    });
    const gust = new Drift(r), swell = new Drift(r), chatter = new Drift(r);
    // Flat spots and pour marks: how a wheel's push on the road varies over one turn.
    const worn = Float32Array.from({ length: 256 }, (_, i) => { const a = TAU * i / 256; return 0.62 * sin(a) + 0.4 * sin(2 * a + 1.1) + 0.3 * sin(3 * a + 2.3) + 0.2 * sin(5 * a + .4) + 0.12 * sin(8 * a + 4); });

    // Knocks: cracks and joints, front axle first, rear axle a wheelbase later.  `kT` counts down to the hit and then on below zero.
    const K = 16, kOn = new Uint8Array(K), kT = new Float64Array(K), kA = new Float64Array(K), kS = new Float64Array(K), kL = new Float64Array(K);
    let crack = 4, joint = 3, base = WHEELBASE;
    const knock = (wait        , amp        , skew        , len        ) => {
      const i = kOn.indexOf(0);
      if (i >= 0) { kOn[i] = 1; kT[i] = wait; kA[i] = amp; kS[i] = skew; kL[i] = len; }
    };
    const edge = (wait        , v        , amp        ) => {
      const len = clamp(0.02 / v, 0.0008, 0.005) * sr, skew = r.n(), rear = 0.75 + 0.35 * r.u();
      knock(wait, amp, skew, len); knock(wait + base / v * sr, amp * rear, skew, len);
    };

    const spread = [1, 1.33, 1.17, 1.62];
    let chirp = 0, was = 0, gh = 0, gs = 0, hop = 0, hopLen = 1, hopDeep = 0;
    let gg = 0, puck = 0, flapNext = 0, flapSide = 0, idle = 0;
    const nail = new Modes([1840, 2620, 3350, 5100, 6900], [9, 8, 10, 8, 7], [1, .8, .8, .6, .35]);

    return varispeed((out, n, p) => {
      const q = smooth(p, n), v = max(q[1], 0), vv = max(v, 0.25), contact = q[7], slide = clamp(q[8], 0, 1), lean = clamp(q[10], -1, 1), T = n / sr;
      idle = v < 0.02 && q[12] < 1e-4 && slide < 0.004 && q[11] < 1e-3 ? idle + T : 0;
      if (idle > 0.5) { for (const o of out) o.fill(0, 0, n); return; }                                // standing still costs nothing
      const roll = v / 20, turn = vv / 0.226;                                                         // 72 mm wheels
      const asphalt = q[2], gravel = q[3], grass = q[4], concrete = q[5], hard = asphalt + concrete, angle = clamp(abs(q[9]), 0, 1.6);
      const skate = q[17]; base = WHEELBASE - 0.5 * skate;

      /* knocks into the deck */
      const travel = v * T;
      crack -= travel * asphalt * (0.03 + 0.25 * q[6] + 1.4 * q[6] * q[6]);
      while (crack < 0) { crack += 0.12 + 1.9 * r.exp(); edge(r.u() * n, vv, (0.2 + 0.9 * pow(r.u(), 3)) * (0.3 + 0.8 * q[6])); }
      joint -= travel * concrete;
      while (joint < 0) { edge(0, vv, 0.42 + 0.1 * r.n()); joint += 7.6 * (1 + 0.012 * r.n()); }
      let busy = false;
      for (let i = 0; i < K; i++) {
        if (!kOn[i]) continue;
        if (!busy) { busy = true; for (const S of side) { S.force.fill(0); S.click.fill(0); } }
        const a = kA[i] * contact * pow(roll, 0.6), len = kL[i], tail = len + 0.012 * sr;
        for (let e = 0; e < 2; e++) {
          const S = side[e], ga = a * (1 + (e ? 0.4 : -0.4) * kS[i]), t = kT[i] + 60 * max(0, e ? kS[i] : -kS[i]);     // an oblique crack meets one wheel first
          for (let j = max(0, ceil(t)); j < n && j - t < tail; j++) {
            const age = j - t;
            if (age < len) S.force[j] += ga * sin(PI * age / len) * 26 / sqrt(len);
            S.click[j] += ga * exp(-age / (0.0013 * sr));
          }
        }
        kT[i] -= n;
        if (kT[i] < -tail - 60) kOn[i] = 0;
      }

      /* urethane: the slow hop of the trucks and the fast stick-slip of each wheel */
      const sliding = slide > 0.004 || gh > 1e-5 || gs > 1e-5;
      let dgh = 0, dgs = 0, belt = 1, dHop = 0, f0 = 0;
      if (sliding) {
        if (slide > was + 0.02 && was < 0.3) chirp = max(chirp, min(1, (slide - was) * 12));
        was += (slide - was) * (1 - exp(-T / 0.12)); chirp *= exp(-T / 0.09);
        const cross = clamp(v * (0.3 + 0.7 * sin(angle)) / 14, 0, 1.7);                                // sliding speed of the contact patch
        f0 = (300 + 23 * min(v, 30)) * (0.82 + 0.32 * sin(angle)) * (1 + 0.6 * chirp) * (1 + 0.15 * concrete) * (1 + 0.35 * skate);
        const howl = hard * ramp(slide, 0.12, 0.85) * clamp(cross * 1.6, 0, 1) * (1 + 0.8 * chirp + 0.4 * concrete) * 1.05 * (1 - 0.45 * skate);
        const breath = (asphalt * (0.4 + 0.6 * slide) + concrete * 0.55 + gravel * 1.2 + grass * 0.35) * slide * pow(cross + 0.02, 0.8) * 0.4;
        dgh = (howl - gh) / n; dgs = (breath - gs) / n; belt = 0.62 + 0.55 * cross;
        dHop = (34 + 3.1 * v) / sr;
        for (let e = 0; e < 2; e++) {
          const S = side[e];
          S.raw.set(90 + 9 * v, 0.7); S.mouth.set(f0 * (e ? 1.55 : 1.4), 0.8); S.bark.set(2100 + 32 * v + (e ? 240 : 0), 1); S.hiss.set(1900 + 45 * v + (e ? 230 : 0), 0.6);
        }
      } else was = 0;

      /* each side: wheels, deck, slide */
      for (let e = 0; e < 2; e++) {
        const S = side[e], o = out[e], R = S.rand, sign = e ? 1 : -1;
        const patchy = 1 + 0.16 * S.patchy.step(0.1 + v / 9, n), load1 = contact * (1 + 0.3 * sign * lean) * (1 - 0.4 * slide), dl = (load1 - S.load) / n;
        const spacing = (asphalt * 0.0126 + concrete * 0.0066 + gravel * 0.021 + grass * 0.03 + 1e-4) * S.k * (1 - 0.3 * skate), rate = vv / spacing;
        const per = sr / rate, irregular = 0.72 + 0.15 * gravel, loud = 1.55 * pow(roll, 0.7) * (1 - 0.15 * skate);
        const stone = (asphalt * 0.62 + concrete * 0.4) * loud * sqrt(per) * 0.26 * patchy;
        S.patch.set(rate * 1.15, 0.95); const soft = 1 - exp(-TAU * rate * 1.9 / sr);
        S.macro.set(18 + vv * 6, 0.6); S.grit.set(3600 * S.k + 55 * v, 1.3); S.scrub.set(1300 + 40 * v, 0.7);
        const rumble = (asphalt * (0.62 + 0.6 * q[6]) + concrete * 0.42 + gravel * 1.7 + grass * 0.4) * loud * patchy * (1 - 0.55 * skate);
        const gritP = 1 - 2 * min(0.45, vv * (1.6 + 5 * q[6]) * hard / sr), gritA = (asphalt + concrete * 0.3) * loud * 2.6 * (1 + 0.45 * skate);
        const scrub = lean * lean * loud * 0.07 * hard, airy = 0.009 * loud * hard;
        const crunch = 1 + 0.55 * S.crunch.step(6, n), pebbleP = 1 - 2 * min(0.4, vv * 62 / sr), pebbles = gravel * pow(roll, 0.7) * 6 * max(crunch, 0.15);
        const tuft = max(0.1, 1 + 0.55 * S.tuft.step(2 + v * 0.5, n)), swish = grass * pow(roll, 1.1) * 0.13 * tuft, thud = grass * pow(roll, .7) * 2.6 * tuft;
        if (gravel > 0.001) { S.pebble[0].set(620 * S.k, 1.6); S.pebble[1].set(1500 * S.k, 1.8); S.pebble[2].set(3500 * S.k, 1.5); }
        if (grass > 0.001) S.swish.set(2300 * S.k + 40 * v, 0.6);
        const wear = 0.26 * asphalt + 0.6 * concrete + 0.1 * gravel, whirr = (0.02 * asphalt + 0.05 * concrete) * loud * (1 + 2 * skate);
        const i0 = turn * S.spin[0] / sr * 256, i1 = turn * S.spin[1] / sr * 256, wood = (hard + gravel * 0.75 + grass * 0.12) * (1 - 0.82 * skate), frame = skate * (hard + gravel * 0.7 + grass * 0.1);
        const r0 = S.rub[0], r1 = S.rub[1];
        let h0 = 0, h1 = 0, dh0 = 0, dh1 = 0, N0 = 0, N1 = 0;
        if (sliding) {
          const g0 = clamp(1 + 0.42 * S.grip[0].step(5, n), 0.1, 1.9), g1 = clamp(1 + 0.42 * S.grip[1].step(6.5, n), 0.1, 1.9);
          N0 = (0.24 + 0.4 * slide + 0.25 * chirp) * g0; N1 = (0.22 + 0.4 * slide + 0.25 * chirp) * g1;
          h0 = S.h[0]; h1 = S.h[1];
          dh0 = (TAU * f0 * spread[e] * (0.88 + 0.13 * g0 + 0.035 * S.bend[0].step(4, n)) / sr - h0) / n;
          dh1 = (TAU * f0 * spread[e + 2] * (0.88 + 0.13 * g1 + 0.035 * S.bend[1].step(4, n)) / sr - h1) / n;
          if (!h0) { h0 += dh0 * n; h1 += dh1 * n; dh0 = dh1 = 0; }
        }
        let n0 = S.next[0], n1 = S.next[1], p0 = S.phase[0], p1 = S.phase[1], ld = S.load, slow = S.slow, far = S.far, dull = S.dull;
        let hp = hop, hl = hopLen, hd = hopDeep, a = gh, b = gs;
        for (let i = 0; i < n; i++) {
          ld += dl;
          p0 += i0; if (p0 >= 256) p0 -= 256;
          p1 += i1; if (p1 >= 256) p1 -= 256;
          const m0 = worn[p0 | 0], m1 = worn[p1 | 0], noise = R.n(), u = R.n(), eps = noise * TINY;
          let hit = 0;
          if (--n0 <= 0) { const z = R.n(); n0 += per * max(0.05, 1 + irregular * R.n()); hit += z * (0.5 + z * z * 1.5) * (1 + wear * m0); }
          if (--n1 <= 0) { const z = R.n(); n1 += per * max(0.05, 1 + irregular * R.n()); hit += z * (0.5 + z * z * 1.5) * (1 + wear * m1); }
          far += (S.patch.lp(hit * stone + eps) - far) * soft;                   // the contact patch cannot follow stones shorter than itself
          slow += (far - slow) * 0.035;                                      // what the wood takes up
          let body = slow * 1.5 + S.macro.lp(noise) * rumble + (m0 + m1) * whirr + eps, top = eps;
          if (u > gritP) { const z = R.n(); top += z * z * z * gritA; }
          top = S.grit.bp(top + noise * airy);
          if (scrub > 1e-4) top += S.scrub.bp(noise) * scrub;
          if (gravel > 0.001) {
            let z = eps, c = 0.5;
            if (R.n() > pebbleP) { z = R.n(); z *= abs(z) * pebbles; c = R.u(); }
            top += S.pebble[0].bp(c < 0.45 ? z * 1.5 : z * 0.2) + S.pebble[1].bp(c > 0.25 && c < 0.8 ? z : z * 0.15) + S.pebble[2].bp(c > 0.6 ? z * 0.8 : z * 0.06);
            body += z * 0.6;
          }
          if (busy) { body += S.force[i]; const c = S.click[i] * noise; top += S.clack.bp(c) * 2.8 + S.tick.bp(c) * 0.9; }
          if (sliding) {
            hp += dHop * hl; if (hp >= 1) { hp -= 1; hl = 0.75 + 0.5 * R.u(); hd = R.u(); }
            a += dgh; b += dgs; h0 += dh0; h1 += dh1;
            const grab = 1 - (0.25 + 0.5 * hd) * (hp < 0.3 ? hp / 0.3 : (1 - hp) / 0.7), raw = 1 + S.raw.lp(u) * 2.6;           // trucks hop: "skrrr"
            const x = r0.run(h0 * (0.985 + 0.015 * raw), belt, N0 * max(raw, 0.05) * grab) + r1.run(h1 * (0.985 + 0.015 * raw), belt, N1 * max(raw, 0.05) * grab);
            const slip = 0.35 + 0.35 * (abs(r0.u) + abs(r1.u)), z = S.hiss.bp(noise) * slip * b * (0.4 + 0.8 * grab);
            dull += (z - dull) * 0.6;
            top += (S.mouth.bp(x) + S.bark.bp(x) * 0.42 + x * 0.06) * a + dull;
            body += (grab - 0.7) * b * 0.8;
          }
          let x = S.deck.run(body) * wood + (far * 0.8 + top);
          if (frame > 1e-3) x += S.frame.run(body + top * 0.5) * frame;
          if (grass > 0.001) x += S.swish.bp(noise) * swish + S.soil.run(body * thud);
          o[i] = x * ld;
        }
        S.next[0] = n0; S.next[1] = n1; S.phase[0] = p0; S.phase[1] = p1; S.slow = slow; S.far = far; S.dull = dull; S.load = load1; S.h[0] = h0; S.h[1] = h1;
        if (e) { hop = hp; hopLen = hl; hopDeep = hd; gh = a; gs = b; }
      }

      /* the glove's puck */
      const g1 = q[11] * pow(clamp(v / 16, 0, 1.4), 0.8) * max(0.2, 0.7 + 0.3 * chatter.step(22, n)) * 0.5;
      if (g1 > 1e-4 || gg > 1e-5) {
        const dg = (g1 - gg) / n, per = sr / (vv / 0.0085), l = panL(lean * 0.8), rr = panR(lean * 0.8), cL = out[0], cR = out[1];
        for (let i = 0; i < n; i++) {
          gg += dg;
          let x = r.n() * 0.1;
          if (--puck <= 0) { puck += per * (1 + 0.6 * r.n()); x += r.n() * sqrt(per) * 0.55; }
          const z = nail.run(x) * gg * 3 + x * gg * 0.12;
          cL[i] += z * l; cR[i] += z * rr;
        }
      }

      /* wind */
      const level = q[12], hz = q[13], buffet = q[14], pan = q[15], g0 = gust.step(0.3, n), g2 = swell.step(1.2, n);
      flapNext -= n;
      if (flapNext <= 0) {
        flapNext += sr / (4 + 0.5 * v) * (1 + 0.45 * r.n());
        if (r.u() > 0.35) flapSide ^= 1;
        side[flapSide].flapGain = q[16] * (0.35 + 0.65 * r.u()); side[flapSide].flapEnv = 1;
      }
      const fd = exp(-1 / (0.011 * sr));
      for (let e = 0; e < 2; e++) {
        const S = side[e], o = out[e + 2], R = S.rand, lee = clamp((e ? -1 : 1) * pan, -1, 1);           // pan > 0: more wind on the right, the left ear in the lee
        const lift = 0.2 * g0 + 0.13 * g2 + 0.12 * S.gust.step(0.7, n), wub = max(0.12, 1 + buffet * 0.55 * S.buff.step(7 + 0.2 * v, n));
        const to = level * exp(lift) * (1 - 0.42 * max(lee, 0) + 0.16 * max(-lee, 0)), dg = (to - S.gw) / n;
        const bend = hz * exp(0.4 * lift) * (1 - 0.3 * max(lee, 0)), open = 1 - exp(-TAU * bend * 1.9 / sr);
        S.roar.set(50 + bend * 0.26, 0.6); S.rush.set(bend * 0.8, 0.5); S.whistle.set(bend * 1.55 * (1 + 0.06 * S.wander.step(0.8, n)), 10); S.air.set(3200 + bend, 0.5);
        let g = S.gw, env = S.flapEnv, r2 = S.rush2;
        const fg = S.flapGain;
        for (let i = 0; i < n; i++) {
          g += dg; env *= fd;
          const x = R.n(), z = R.n();
          r2 += (S.rush.bp(z) - r2) * open;
          o[i] = g * (S.roar.lp(x) * 1.55 * wub + r2 * 0.62 + S.whistle.bp(x) * 0.16 + S.air.bp(z) * 0.02) + S.flap.bp(x) * env * fg;
        }
        S.gw = g; S.rush2 = r2; S.flapEnv = env;
      }
    }, 4);
  };

  /** Places a mono voice between the ears: level, arrival time, the shadow of the head, and air that swallows the top with distance. */
  class Place {
    ring = new Float32Array(64); w = 0; l = 0; r = 0; dl = 0; dr = 0; far = 0; sl = 0; sr = 0;
    gl = 0; gr = 0; hl = 1; hr = 1; tl = 0; tr = 0; kl = 1; kr = 1; ka = 1;
    aim(gain        , pan        , dist        , n        ) {
      const late = 0.00064 * sr;
      this.gl = (gain * panL(pan * 0.85) * 1.3 - this.l) / n; this.gr = (gain * panR(pan * 0.85) * 1.3 - this.r) / n;
      this.tl = (max(0, pan) * late - this.dl) / n; this.tr = (max(0, -pan) * late - this.dr) / n;
      this.kl = 1 - exp(-TAU * (17000 - 13500 * max(0, pan)) / sr); this.kr = 1 - exp(-TAU * (17000 - 13500 * max(0, -pan)) / sr);
      this.ka = 1 - exp(-TAU * (700 + 17000 * exp(-dist / 28)) / sr);
    }
    add(x        , L              , R              , i        ) {
      const ring = this.ring, w = this.w = (this.w + 1) & 63;
      ring[w] = this.far += (x - this.far) * this.ka;
      this.l += this.gl; this.r += this.gr; const a = this.dl += this.tl, b = this.dr += this.tr, ai = a | 0, bi = b | 0;
      const xl = ring[(w - ai) & 63], xr = ring[(w - bi) & 63];
      this.sl += (xl + (ring[(w - ai - 1) & 63] - xl) * (a - ai) - this.sl) * this.kl;
      this.sr += (xr + (ring[(w - bi - 1) & 63] - xr) * (b - bi) - this.sr) * this.kr;
      L[i] += this.sl * this.l; R[i] += this.sr * this.r;
    }
    below(level        ) { return this.l < level && this.r < level; }
  }

  /* ------------------------------------------------------------------ cars and other riders */
  const movers = (seed        )        => {
    const r = new Rand(seed + 101), CP = 7, RP = 6, base = 1 + cars * CP;
    const tau = [0];
    for (let i = 0; i < cars; i++) tau.push(.03, .025, .02, .04, .2, 0, .012);
    for (let i = 0; i < riders; i++) tau.push(.03, .025, .02, .04, .06, .02);
    const smooth = smoother(tau);
    // Cylinders are never alike; that is what makes an idle burble instead of hum.  Order: wagon, pickup (V8), van (rear boxer).
    const kinds = [
      { fire: [1, .84, .95, .88], idle: 1150, rev: 118, pipe: [94, 208, 455], mix: [1.1, .8, .42], clatter: .1, tyre: 1, tread: 0.3, air: .8, horn: [415, 523] },
      { fire: [1, .62, .9, .74, .97, .56, .93, .8], idle: 900, rev: 82, pipe: [72, 152, 335], mix: [1.6, 1.15, .5], clatter: .05, tyre: 1.1, tread: 0.75, air: 1, horn: [349, 440] },
      { fire: [1, .9, .97, .78], idle: 1250, rev: 140, pipe: [118, 262, 640], mix: [.8, .9, .7], clatter: .5, tyre: .9, tread: 0.25, air: 1.35, horn: [466, 466 * 1.26] },
    ];
    const car = Array.from({ length: cars }, (_, i) => ({
      rand: new Rand(seed * 13 + i + 20), at: new Place(), ph: r.u(), cyl: 0, env: 0, slow: 0, kind: 0,
      pipe: [new Svf(), new Svf(), new Svf()], tick: new Svf(), roar: new Svf(), hum: new Svf(), rush: new Svf(), hp: [0, 0], he: [0, 0], h1: new Svf(), h2: new Svf(), load: new Drift(r),
    }));
    const rider = Array.from({ length: riders }, (_, i) => ({
      rand: new Rand(seed * 17 + i + 40), at: new Place(), next: 0, patch: new Svf(), wood: new Svf(), rub: [new Rub(), new Rub()], mouth: new Svf(), hiss: new Svf(), hop: 0, grip: new Drift(r),
    }));

    return varispeed((out, n, p) => {
      const q = smooth(p, n), L = out[0], R = out[1];
      L.fill(0, 0, n); R.fill(0, 0, n);
      for (let c = 0; c < cars; c++) {
        const C = car[c], o = 1 + c * CP, dist = q[o + 3], horn = q[o + 6];
        let gain = q[o];
        if (C.kind !== q[o + 5]) { if (C.at.below(0.004)) C.kind = q[o + 5]; else gain = 0; }      // another kind of car takes over once the last one is out of hearing
        if (gain < 1e-5 && C.at.below(1e-5)) continue;
        const K = kinds[C.kind | 0] ?? kinds[0], d = q[o + 2], v = q[o + 4], N = K.fire.length, rnd = C.rand;
        C.at.aim(gain, q[o + 1], dist, n);
        const inc = (K.idle + K.rev * v) * (1 + 0.012 * C.load.step(0.7, n)) / 120 * N * d / sr, dec = exp(-d / (0.0024 * sr));
        C.pipe[0].set(K.pipe[0] * d, 1.7); C.pipe[1].set(K.pipe[1] * d, 1.5); C.pipe[2].set(K.pipe[2] * d, 1.2); C.tick.set(1850 * d, 1.1);
        C.roar.set(980 * d, 0.75); C.hum.set(360 * d, 1); C.rush.set(520 * d, 0.6);
        const tyre = K.tyre * pow(v / 14, 1.6) * 0.62 * DENSE, tread = tyre * K.tread, near = clamp(3.4 / (dist + 0.4), 0, 1), rush = near * near * K.air * 2.1 * DENSE;
        const [m0, m1, m2] = K.mix, tk = K.clatter * 2.4 * DENSE, rough = 0.35 * DENSE, lag = 192 / sr;
        let { ph, env, slow } = C, [q0, q1] = C.hp, [e0, e1] = C.he;
        const i0 = K.horn[0] * d / sr, i1 = K.horn[1] * d / sr, hd = exp(-d / (0.0004 * sr)), mean = (i0 + i1) * hd / (1 - hd);
        if (horn > 1e-3) { C.h1.set(2350 * d, 1.1); C.h2.set(820 * d, 0.9); }
        for (let i = 0; i < n; i++) {
          const w = rnd.n(), z = rnd.n();
          ph += inc;
          if (ph >= 1) { ph -= 1; C.cyl = (C.cyl + 1) % N; env += K.fire[C.cyl] * (1 + 0.07 * w); }
          env *= dec; slow += (env - slow) * lag;
          const e = env - slow + z * env * rough;
          let x = C.pipe[0].bp(e) * m0 + C.pipe[1].bp(e) * m1 + C.pipe[2].bp(e) * m2 + C.tick.bp(z * env * env) * tk;
          x = x * 0.42 + C.roar.bp(w) * tyre * (1 + 0.5 * near) + C.hum.bp(w) * tread + C.rush.lp(z) * rush;
          if (horn > 1e-3) {
            q0 += i0; if (q0 >= 1) { q0 -= 1; e0 += 1 + 0.05 * w; }
            q1 += i1; if (q1 >= 1) { q1 -= 1; e1 += 1 + 0.05 * z; }
            e0 *= hd; e1 *= hd;
            const b = e0 + e1 - mean;
            x += (C.h1.bp(b) * 1.5 + C.h2.bp(b) * 1.1 + b * 0.2) * horn * 0.62;
          }
          C.at.add(x, L, R, i);
        }
        C.ph = ph; C.env = env; C.slow = slow; C.hp[0] = q0; C.hp[1] = q1; C.he[0] = e0; C.he[1] = e1;
      }
      for (let c = 0; c < riders; c++) {
        const S = rider[c], o = base + c * RP, gain = q[o], rnd = S.rand;
        if (gain < 1e-5 && S.at.below(1e-5)) continue;
        const d = q[o + 2], dist = q[o + 3], v = max(q[o + 4], 0.3), slide = clamp(q[o + 5], 0, 1), roll = pow(v / 20, 1.1);
        S.at.aim(gain, q[o + 1], dist, n);
        const rate = v / 0.0125, per = sr / rate, stone = roll * sqrt(per) * 0.34 * DENSE, wood = roll * 0.16 * DENSE, bang = slide > 0.01;
        S.patch.set(rate * 1.15 * d, 0.95); S.wood.set(195 * d, 1.1);
        const howl = ramp(slide, 0.15, 0.8) * min(1, v / 9) * 0.9, hiss = slide * pow(v / 16, 0.7) * 0.6 * DENSE, grip = clamp(1 + 0.4 * S.grip.step(5, n), .2, 1.8), h = TAU * (320 + 22 * v) * (0.86 + 0.14 * grip) * d / sr;
        if (bang) { S.mouth.set((320 + 22 * v) * 1.5 * d, 0.8); S.hiss.set((1900 + 45 * v) * d, 0.6); }
        const hop = (34 + 3.1 * v) * d / sr;
        for (let i = 0; i < n; i++) {
          const w = rnd.n(), z = rnd.n();
          let hit = z * TINY;
          if (--S.next <= 0) { S.next += per * max(0.05, 1 + 0.7 * w); hit += z * (0.5 + z * z * 1.5) * stone; }
          const f = S.patch.lp(hit);
          let x = f + S.wood.bp(f * 1.6 + w * wood) * 0.9;
          if (bang) {
            S.hop += hop; if (S.hop >= 1) S.hop -= 1;
            const g = 1 - 0.45 * S.hop, N = (0.3 + 0.35 * slide) * grip * g;
            const s = S.rub[0].run(h, 1.05, N) + S.rub[1].run(h * 1.27, 1.05, N);
            x += (S.mouth.bp(s) + s * 0.12) * howl + S.hiss.bp(w) * hiss * g;
          }
          S.at.add(x, L, R, i);
        }
      }
    }, 2);
  };

  /* ------------------------------------------------------------------ the place: surf, grass and leaves in the wind, crickets */
  const place = (seed        )        => {
    const r = new Rand(seed + 301), smooth = smoother([0, .1, .5, .5, .5, .5]);
    const wave = [0, 1, 2].map(i => ({
      rand: new Rand(seed * 19 + i + 60), age: 0.6 - i * 3.1, build: 1.5, amp: .8, from: -0.4 + 0.4 * i, to: 0.3 - 0.3 * i, size: 1, soft: 0.2, again: 0.9, more: 0.5, churn: new Drift(r),
      low: new Svf(), boom: new Svf(), body: [new Svf(), new Svf()], fizz: [new Svf(), new Svf()], g: new Float64Array(5),
    }));
    const ear = [0, 1].map(e => ({ rand: new Rand(seed * 23 + e + 80), wash: new Svf().set(e ? 400 : 370, 0.4), grass: new Svf(), leaf: new Svf(), stalk: new Svf(), gust: new Drift(r), breath: new Drift(r), ga: 0, gb: 0, gc: 0 }));
    const gust = new Drift(r), lull = new Drift(r);
    // Crickets sit beside the road, so they pass by.  Field crickets chirp in threes and fours, tree crickets trill.
    const bug = Array.from({ length: 6 }, (_, i) => ({ x: (r.u() * 2 - 0.6) * 28, z: (i & 1 ? 1 : -1) * (2.5 + 9 * r.u()), hz: i < 4 ? 4350 + 800 * r.u() : 2950 + 350 * r.u(), trill: i >= 4,
      rate: i < 4 ? 1.9 + 1.1 * r.u() : 0, pulse: i < 4 ? 33 + 8 * r.u() : 44 + 7 * r.u(), beats: 3 + (r.u() * 2 | 0), t: r.u(), ph: 0, gl: 0, gr: 0, on: 1 }));

    return varispeed((out, n, p) => {
      const q = smooth(p, n), v = q[1], sea = clamp(q[2], 0, 1), trees = clamp(q[3], 0, 1), field = clamp(q[4], 0, 1), night = clamp(q[5], 0, 1), L = out[0], R = out[1], T = n / sr;
      L.fill(0, 0, n); R.fill(0, 0, n);
      const g0 = gust.step(0.12, n), g1 = lull.step(0.45, n);

      if (sea > 0.003) {
        const near = pow(sea, 1.35) * DENSE * (1 + 0.35 * night), clear = min(1.1, 0.3 + 0.7 * sea + 0.2 * night);      // still air carries further
        for (const W of wave) {
          W.age += T;
          if (W.age < 0) continue;
          // A wave breaks along its length, so it comes down over half a second, and often a second stretch follows.
          const t = W.age - W.build, u = t - W.again, late = u > 0 ? W.more * pow(1 - exp(-u / (W.soft * 1.4)), 2) : 0, hit = t > 0 ? pow(1 - exp(-t / W.soft), 2) : 0, s = min(1, W.age / W.build);
          if (t > 9) { W.age = -r.u() * 3.5; W.build = 1.1 + 1.1 * r.u(); W.amp = 0.45 + 0.75 * r.u(); W.size = 0.8 + 0.5 * r.u(); W.soft = 0.1 + 0.2 * r.u() + 0.12 * (1 - sea); W.again = 0.5 + 1.3 * r.u(); W.more = 0.7 * r.u(); W.from = r.n() * 0.8; W.to = clamp(W.from + r.n() * 0.9, -0.9, 0.9); W.g.fill(0); continue; }
          const churn = 1 + 0.3 * W.churn.step(9, n), a = W.amp * near;
          const body = a * churn * (t < 0 ? 0.16 * s * s * s : 0.16 * exp(-t / 0.3) + hit * (0.7 * exp(-t / 0.8) + 0.32 * exp(-t / 2.4)) + late * 0.7 * exp(-u / 0.7));
          const fizz = a * (t < 0 ? 0 : (1 - exp(-t / 0.35)) * exp(-t / 2.3) * 0.2), boom = a * (hit * exp(-t / 0.45) * 1.25 + late * exp(-u / 0.4) * 0.8), low = a * (t < 0 ? 0.55 * s * s : 0.55 * exp(-t / 1.2));
          const where = W.from + (W.to - W.from) * clamp(t / 3, 0, 1), pl = panL(where) * 1.2, pr = panR(where) * 1.2;
          const fc = ((t < 0 ? 380 + 420 * s : 750 + hit * 2900 * exp(-t / 0.75) + late * 1500 * exp(-u / 0.6) + 800 * exp(-t / 2.5)) / W.size) * clear;
          W.low.set(120 / W.size, 0.6); W.boom.set(62 / W.size, 0.9);
          for (let e = 0; e < 2; e++) { W.body[e].set(fc * (1 + 0.06 * e), 0.6); W.fizz[e].set((3300 + 400 * e) * clear, 0.55); }
          const G = W.g, to0 = body, to1 = fizz, to2 = boom, to3 = low, d0 = (to0 - G[0]) / n, d1 = (to1 - G[1]) / n, d2 = (to2 - G[2]) / n, d3 = (to3 - G[3]) / n, rnd = W.rand;
          const [b0, b1] = W.body, [f0, f1] = W.fizz;
          let a0 = G[0], a1 = G[1], a2 = G[2], a3 = G[3];
          for (let i = 0; i < n; i++) {
            a0 += d0; a1 += d1; a2 += d2; a3 += d3;
            const x = rnd.n(), y = rnd.n(), m = W.low.lp(x) * a3 * 1.7 + W.boom.lp(y) * a2 * 2.2;
            L[i] += (b0.lp(x) * a0 + f0.bp(x) * a1 + m) * pl; R[i] += (b1.lp(y) * a0 + f1.bp(y) * a1 + m) * pr;
          }
          G[0] = a0; G[1] = a1; G[2] = a2; G[3] = a3;
        }
      }

      for (let e = 0; e < 2; e++) {
        const E = ear[e], o = out[e], rnd = E.rand, lift = 0.42 * g0 + 0.22 * g1 + 0.18 * E.gust.step(0.6, n), g = exp(lift) * (1 - 0.4 * night);
        const wash = pow(sea, 1.35) * 0.2 * DENSE * (1 + 0.25 * E.breath.step(0.2, n)), grass = field * 0.034 * g * DENSE, leaves = trees * 0.06 * g * DENSE;
        if (wash + grass + leaves < 1e-5 && E.ga + E.gb + E.gc < 1e-5) continue;
        E.grass.set(2500 * exp(0.3 * lift), 0.6); E.leaf.set(1250 * exp(0.35 * lift), 0.5); E.stalk.set(4700, 1.3);
        const da = (wash - E.ga) / n, db = (grass - E.gb) / n, dc = (leaves - E.gc) / n, few = 1 - 2 * clamp(g * g * 260 / sr, 0, 0.3), tick = 4.5 * DENSE;
        for (let i = 0; i < n; i++) {
          const x = rnd.n(), y = rnd.n(), a = E.ga += da, b = E.gb += db, c = E.gc += dc;
          o[i] += E.wash.bp(x) * a + E.grass.bp(y) * b + E.leaf.bp(y) * c + E.stalk.bp(y > few ? x * tick : x * TINY) * (b + c * 0.35);      // stalks and leaves ticking together
        }
      }

      const song = (max(trees, field) + 1.2 * night) * 0.04;
      if (song > 1e-4) for (const B of bug) {
        B.x -= v * T;
        if (B.x < -26) { B.x += 60 + 30 * r.u(); B.z = (r.u() < 0.5 ? -1 : 1) * (2.5 + 9 * r.u()); B.on = r.u() < 0.8 ? 1 : 0; }
        const d = sqrt(B.x * B.x + B.z * B.z), g = B.on * song * (B.trill ? 0.6 : 1) * clamp(1 - d / 60, 0, 1) * 5 / (d + 3), pan = B.z / d;
        const gl = g * panL(pan * 0.85), gr = g * panR(pan * 0.85), dl = (gl - B.gl) / n, dr = (gr - B.gr) / n, inc = TAU * B.hz * (1 + v * B.x / (d * 343)) / sr;
        const step = 1 / sr, edge = 0.004;
        for (let i = 0; i < n; i++) {
          B.gl += dl; B.gr += dr; B.t += step;
          let env = 0;
          if (B.trill) { const k = B.t * B.pulse, f = k - floor(k); env = f < 0.5 ? sin(f * TAU) : 0; if (B.t > 9) B.t = -0.7 * r.u(); if (B.t < 0) env = 0; }
          else {
            if (B.t * B.rate >= 1) B.t = -0.12 * r.u() * (r.u() < 0.1 ? 14 : 1);
            const k = B.t * B.pulse;
            if (k >= 0 && k < B.beats) { const f = (k - floor(k)) / B.pulse, len = 0.62 / B.pulse; env = f < len ? min(1, f / edge, (len - f) / edge) : 0; }
          }
          if (env > 0) { B.ph += inc; if (B.ph > TAU) B.ph -= TAU; const s = sin(B.ph) * env; L[i] += s * B.gl; R[i] += s * B.gr; }
        }
      }
    }, 2);
  };

  /* ------------------------------------------------------------------ master limiter */
  const limiter = (ceiling        ) => {
    const H = 64, D = 3 * H, buf = [new Float32Array(D), new Float32Array(D)], soon = new Float64Array(3).fill(1), back = 1 - exp(-H / (sr * 0.14));
    let w = 0, g = 1, at = 0;
    return (inp                , out                , n        ) => {
      const [a, b] = inp, [x, y] = out, [p, q] = buf;
      for (let o = 0; o < n; o += H) {
        let peak = 0;
        for (let i = o; i < o + H; i++) { const u = abs(a[i]), v = abs(b[i]); if (u > peak) peak = u; if (v > peak) peak = v; }
        // What leaves now came in three hops ago; the targets of that hop and the two behind it are known, so the gain is down before the peak arrives.
        const need = min(soon[0], soon[1], soon[2]);
        const to = min(need, g + (1 - g) * back), d = (to - g) / H;
        soon[at] = peak > ceiling ? ceiling / peak : 1; at = (at + 1) % 3;
        for (let i = o; i < o + H; i++) {
          g += d;
          const u = p[w], v = q[w];
          p[w] = a[i]; q[w] = b[i]; w = w + 1 === D ? 0 : w + 1;
          x[i] = u * g; y[i] = v * g;
        }
        g = to;
      }
    };
  };

  return { ride, movers, place, limiter };
})(sampleRate / 2, 4, 4, 0.5);
const seed = o => (o.processorOptions && o.processorOptions.seed) || 1;
const voice = (from, kind, params, channels) => registerProcessor('dk-' + kind, class extends AudioWorkletProcessor {
  static get parameterDescriptors() { return params.map(name => ({ name, automationRate: 'k-rate', defaultValue: name === 'rate' ? 1 : 0 })); }
  constructor(o) {
    super();
    this.run = from[kind](seed(o)); this.p = new Float32Array(params.length); this.o = []; this.live = true;
    this.port.onmessage = () => { this.live = false; };
  }
  process(_, outputs, values) {
    const { p, o } = this;
    for (let i = 0; i < params.length; i++) p[i] = values[params[i]][0];
    for (let c = 0; c < channels; c++) o[c] = outputs[c >> 1][c & 1];
    this.run(o, o[0].length, p);
    return this.live;
  }
});
voice(K, 'ride', ["rate","speed","asphalt","gravel","grass","concrete","rough","contact","slide","angle","lean","glove","wind","windHz","buffet","windPan","flap","skate"], 4);
voice(H, 'movers', ["rate","c0gain","c0pan","c0doppler","c0dist","c0speed","c0kind","c0horn","c1gain","c1pan","c1doppler","c1dist","c1speed","c1kind","c1horn","c2gain","c2pan","c2doppler","c2dist","c2speed","c2kind","c2horn","c3gain","c3pan","c3doppler","c3dist","c3speed","c3kind","c3horn","r0gain","r0pan","r0doppler","r0dist","r0speed","r0slide","r1gain","r1pan","r1doppler","r1dist","r1speed","r1slide","r2gain","r2pan","r2doppler","r2dist","r2speed","r2slide","r3gain","r3pan","r3doppler","r3dist","r3speed","r3slide"], 2);
voice(H, 'place', ["rate","speed","sea","trees","field","night"], 2);
registerProcessor('dk-limit', class extends AudioWorkletProcessor {
  constructor(o) { super(); this.run = K.limiter(o.processorOptions.ceiling); this.live = true; this.port.onmessage = () => { this.live = false; }; }
  process(inputs, outputs) {
    const a = inputs[0], b = outputs[0];
    if (a.length === 2) this.run(a, b, b[0].length);
    return this.live;
  }
});
