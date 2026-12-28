// The slow part of tools/shade-cast.ts: draws triangles as the light sees them, and asks the pictures whether places lie behind something. build.sh makes draw.wasm of it.
// Everything is counted from the middle of a page, in metres; a picture is W points wide and H high and holds the depth of what is nearest to the light.
#include <wasm_simd128.h>
typedef unsigned char u8; typedef unsigned int u32;
#define API __attribute__((visibility("default")))
static inline float lo3(float a, float b, float c) { float m = a < b ? a : b; return m < c ? m : c; }
static inline float hi3(float a, float b, float c) { float m = a > b ? a : b; return m > c ? m : c; }
static inline int up(float x) { int i = (int)x; return (float)i < x ? i + 1 : i; }            // the next whole number that is not below
static inline int down(float x) { int i = (int)x; return (float)i > x ? i - 1 : i; }
extern u8 __heap_base; static u32 top = 0;
/** Room for something that stays; `reset` gives back what was taken since. */
API u32 room(u32 bytes) { if (!top) top = (u32)&__heap_base; top = (top + 15) & ~15u; u32 at = top; top += bytes; u32 have = __builtin_wasm_memory_size(0) << 16; if (top > have) __builtin_wasm_memory_grow(0, ((top - have) >> 16) + 1); return at; }
API void reset(u32 to) { top = to; }

/** Corners as the light sees them: across, up, away. m: three rows of four. */
API void see(const float* V, u32 n, const float* m, float* S) { for (u32 i = 0; i < n; i++, V += 3, S += 3) { float x = V[0], y = V[1], z = V[2]; S[0] = x * m[0] + y * m[1] + z * m[2] + m[3]; S[1] = x * m[4] + y * m[5] + z * m[6] + m[7]; S[2] = x * m[8] + y * m[9] + z * m[10] + m[11]; } }

/** A picture with holes: twelve levels, each its width, height and place. */
typedef struct { u32 w, h; const u8* px; } Level;
/** O: which picture a triangle has (0: none), 64 for things that are only there for every second look, 128 for the cards that stand for far trees and are as dense as a crown.
 *  lots: 64 by 64 numbers of chance: each point draws lots for holes that are smaller than itself. */
API void draw(const u32* I, const u8* O, u32 nt, const float* S, const float* T, float* Z, int W, int H, int look, const Level* pictures, const u8* lots) {
  const int lx = look * 17 & 63, ly = look * 29 & 63; for (int i = 0; i < W * H; i++) Z[i] = 1e9f;
  for (u32 t = 0; t < nt; t++) {
    const u32 o = O[t]; if ((o & 64) && (look & 1)) continue; const float *a = S + I[t * 3] * 3, *b = S + I[t * 3 + 1] * 3, *c = S + I[t * 3 + 2] * 3; const float left = lo3(a[0], b[0], c[0]), right = hi3(a[0], b[0], c[0]), low = lo3(a[1], b[1], c[1]), high = hi3(a[1], b[1], c[1]);
    if (right < 0.5f || left > W - 0.5f || high < 0.5f || low > H - 0.5f) continue; int y0 = up(low - 0.5f), y1 = up(high - 0.5f) - 1; if (y0 < 0) y0 = 0; if (y1 > H - 1) y1 = H - 1; if (y0 > y1) continue;
    const float bx = b[0] - a[0], by = b[1] - a[1], bz = b[2] - a[2], cx = c[0] - a[0], cy = c[1] - a[1], cz = c[2] - a[2], area = bx * cy - cx * by; if (area < 1e-9f && area > -1e-9f) continue; const float k = 1.0f / area, zx = (bz * cy - cz * by) * k, zy = (cz * bx - bz * cx) * k;
    // the slopes of the three sides
    const float ab = by != 0.0f ? bx / by : 0.0f, ac = cy != 0.0f ? cx / cy : 0.0f, bcy = c[1] - b[1], bc = bcy != 0.0f ? (c[0] - b[0]) / bcy : 0.0f;
    const u8* px = 0; int pw = 0, ph = 0; float ux = 0, uy = 0, vx = 0, vy = 0, u0 = 0, v0 = 0, cut = 0, span = 0; const u32 pic = o & 63;
    if (pic) { // the level of the picture where one of its texels is as large as one point
      const Level* l = pictures + pic * 12; const float *ta = T + I[t * 3] * 2, *tb = T + I[t * 3 + 1] * 2, *tc = T + I[t * 3 + 2] * 2, du = tb[0] - ta[0], dv = tb[1] - ta[1], eu = tc[0] - ta[0], ev = tc[1] - ta[1]; float r = (du * ev - eu * dv) * (float)l->w * (float)l->h * k; if (r < 0) r = -r; int n = 0; while (r > 2.0f && n < 11 && l[1].w) { r *= 0.25f; l++; n++; } px = l->px; pw = l->w; ph = l->h;
      ux = (du * cy - eu * by) * k * pw; uy = (eu * bx - du * cx) * k * pw; vx = (dv * cy - ev * by) * k * ph; vy = (ev * bx - dv * cx) * k * ph; u0 = ta[0] * pw; v0 = ta[1] * ph; cut = o & 128 ? 38.0f : 18.0f; span = o & 128 ? 0.1f : 0.7f;
    }
    for (int y = y0; y <= y1; y++) {
      const float yc = (float)y + 0.5f, fy = yc - a[1]; float l = 1e9f, r = -1e9f; if ((a[1] <= yc) != (b[1] <= yc)) { const float x = a[0] + ab * fy; if (x < l) l = x; if (x > r) r = x; } if ((b[1] <= yc) != (c[1] <= yc)) { const float x = b[0] + bc * (yc - b[1]); if (x < l) l = x; if (x > r) r = x; } if ((c[1] <= yc) != (a[1] <= yc)) { const float x = a[0] + ac * fy; if (x < l) l = x; if (x > r) r = x; }
      int x0 = l < 0.5f ? 0 : up(l - 0.5f), x1 = r > W ? W - 1 : up(r - 0.5f) - 1; float* row = Z + y * W; const u8* chance = lots + (((y + ly) & 63) << 6); const float z0 = a[2] + zy * fy - zx * a[0], us = u0 + uy * fy - ux * a[0], vs = v0 + vy * fy - vx * a[0];
      // most of what is drawn lies behind something already: four points are looked at together, and mostly left at once
      const v128_t z4 = wasm_f32x4_splat(z0), zx4 = wasm_f32x4_splat(zx), half4 = wasm_f32x4_make(0.5f, 1.5f, 2.5f, 3.5f);
      for (int x = x0; x <= x1; x++) {
        while (x + 3 <= x1 && !wasm_v128_any_true(wasm_f32x4_lt(wasm_f32x4_add(z4, wasm_f32x4_mul(zx4, wasm_f32x4_add(half4, wasm_f32x4_splat((float)x)))), wasm_v128_load(row + x)))) x += 4; if (x > x1) break;
        const float xc = (float)x + 0.5f, z = z0 + zx * xc; if (z >= row[x]) continue;
        if (px) { const int iu = down(us + ux * xc) & (pw - 1), iv = down(vs + vx * xc) & (ph - 1); if ((float)px[iv * pw + iu] < cut + span * (float)chance[(x + lx) & 63]) continue; }
        row[x] = z;
      }
    }
  }
}
/** Adds to `sum` how much of each place the light sees: nu by nv places from (u0, v0) in steps of du, dv, `lift` above the ground, which is known at `grid` points a side. m as in `see`, but for (u, height, v). */
API void ask(float* sum, u32 every, int nu, int nv, float u0, float v0, float du, float dv, float lift, const float* high, int grid, float step, float half, const float* m, const float* Z, int W, int H) {
  const float most = (float)grid - 1.001f, w1 = (float)W - 1.001f, h1 = (float)H - 1.001f;
  for (int y = 0; y < nv; y++) for (int x = 0; x < nu; x++, sum += every) {
    const float u = u0 + (float)x * du, v = v0 + (float)y * dv; float a = u * step, b = v * step; a = a < 0 ? 0 : a > most ? most : a; b = b < 0 ? 0 : b > most ? most : b; const int i = (int)a, j = (int)b; const float p = a - i, q = b - j; const float* g = high + j * grid + i; const float h = (g[0] * (1 - p) + g[1] * p) * (1 - q) + (g[grid] * (1 - p) + g[grid + 1] * p) * q + lift, U = u - half, V = v - half;
    float X = U * m[0] + h * m[1] + V * m[2] + m[3] - 0.5f, Y = U * m[4] + h * m[5] + V * m[6] + m[7] - 0.5f; const float d = U * m[8] + h * m[9] + V * m[10] + m[11]; X = X < 0 ? 0 : X > w1 ? w1 : X; Y = Y < 0 ? 0 : Y > h1 ? h1 : Y; const int r = (int)X, s = (int)Y; const float e = X - r, f = Y - s; const float* z = Z + s * W + r;
    *sum += ((d <= z[0] ? 1 - e : 0) + (d <= z[1] ? e : 0)) * (1 - f) + ((d <= z[W] ? 1 - e : 0) + (d <= z[W + 1] ? e : 0)) * f;
  }
}
