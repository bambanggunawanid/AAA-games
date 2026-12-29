// The slow part of tools/shade-cast.ts: draws triangles as the light sees them, and asks the pictures whether places lie behind something. build.sh makes draw.wasm of it.
// Everything is counted from the middle of a page, in metres; a picture is W points wide and H high and holds the depth of what is nearest to the light. It lies on its side: x goes up, y across, because
// the light comes in so low that the points are much closer together upwards, and rows that are long are quick.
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

/** Corners as the light sees them: up, across, away. m: three rows of four. */
API void see(const float* V, u32 n, const float* m, float* S) { for (u32 i = 0; i < n; i++, V += 3, S += 3) { float x = V[0], y = V[1], z = V[2]; S[0] = x * m[0] + y * m[1] + z * m[2] + m[3]; S[1] = x * m[4] + y * m[5] + z * m[6] + m[7]; S[2] = x * m[8] + y * m[9] + z * m[10] + m[11]; } }

/** A picture with holes: twelve levels, each its width, height and place. */
typedef struct { u32 w, h; const u8* px; } Level;
/** Four points, those of them that are meant. */
static const u32 which[16][4] = { { 0, 0, 0, 0 }, { ~0u, 0, 0, 0 }, { 0, ~0u, 0, 0 }, { ~0u, ~0u, 0, 0 }, { 0, 0, ~0u, 0 }, { ~0u, 0, ~0u, 0 }, { 0, ~0u, ~0u, 0 }, { ~0u, ~0u, ~0u, 0 }, { 0, 0, 0, ~0u }, { ~0u, 0, 0, ~0u }, { 0, ~0u, 0, ~0u }, { ~0u, ~0u, 0, ~0u }, { 0, 0, ~0u, ~0u }, { ~0u, 0, ~0u, ~0u }, { 0, ~0u, ~0u, ~0u }, { ~0u, ~0u, ~0u, ~0u } };
/** O: which picture a triangle has (0: none), 64 for things that are only there for every second look, 128 for the cards that stand for far trees and are as dense as a crown.
 *  lots: 64 by 64 numbers of chance: each point draws lots for holes that are smaller than itself. */
API void draw(const u32* I, const u8* O, u32 nt, const float* S, const float* T, float* Z, int W, int H, int look, const Level* pictures, const u8* lots) {
  const int lx = look * 17 & 63, ly = look * 29 & 63, S4 = (W + 3) & ~3; for (int i = 0; i < S4 * H; i++) Z[i] = 1e9f; const v128_t none = wasm_f32x4_splat(0), one = wasm_f32x4_splat(1), step = wasm_f32x4_make(0, 1, 2, 3);
  for (u32 t = 0; t < nt; t++) {
    const u32 o = O[t]; if ((o & 64) && (look & 1)) continue; const float *a = S + I[t * 3] * 3, *b = S + I[t * 3 + 1] * 3, *c = S + I[t * 3 + 2] * 3; const float left = lo3(a[0], b[0], c[0]), right = hi3(a[0], b[0], c[0]), low = lo3(a[1], b[1], c[1]), high = hi3(a[1], b[1], c[1]);
    if (right < 0.5f || left > W - 0.5f || high < 0.5f || low > H - 0.5f) continue; int y0 = up(low - 0.5f), y1 = up(high - 0.5f) - 1, x0 = up(left - 0.5f), x1 = up(right - 0.5f) - 1; if (y0 < 0) y0 = 0; if (y1 > H - 1) y1 = H - 1; if (x0 < 0) x0 = 0; if (x1 > W - 1) x1 = W - 1; if (y0 > y1 || x0 > x1) continue;
    const float bx = b[0] - a[0], by = b[1] - a[1], cx = c[0] - a[0], cy = c[1] - a[1], area = bx * cy - cx * by; if (area < 1e-9f && area > -1e-9f) continue; const float k = 1.0f / area;
    const u8* px = 0; int pw = 0, ph = 0; float du = 0, dv = 0, eu = 0, ev = 0, u0 = 0, v0 = 0, cut = 0, span = 0; const u32 pic = o & 63;
    if (pic) { // the level of the picture where one of its texels is as large as one point
      const Level* l = pictures + pic * 12; const float *ta = T + I[t * 3] * 2, *tb = T + I[t * 3 + 1] * 2, *tc = T + I[t * 3 + 2] * 2; du = tb[0] - ta[0]; dv = tb[1] - ta[1]; eu = tc[0] - ta[0]; ev = tc[1] - ta[1]; float r = (du * ev - eu * dv) * (float)l->w * (float)l->h * k; if (r < 0) r = -r; int n = 0; while (r > 2.0f && n < 11 && l[1].w) { r *= 0.25f; l++; n++; } px = l->px; pw = l->w; ph = l->h;
      du *= pw; eu *= pw; dv *= ph; ev *= ph; u0 = ta[0] * pw; v0 = ta[1] * ph; cut = o & 128 ? 38.0f : 18.0f; span = o & 128 ? 0.1f : 0.7f;
    }
    // each point of the rectangle around it is told how much of the second and of the third corner it has: inside if no share is below nothing. Triangles are small here, so that is quicker than to walk along
    // their sides. Four points at a time, always the same four
    const int from = x0 & ~3; const float bX = k * cy, bY = -k * cx, cX = -k * by, cY = k * bx, dx = (float)from + 0.5f - a[0], dy = (float)y0 + 0.5f - a[1]; float B = bX * dx + bY * dy, C = cX * dx + cY * dy; const v128_t bs = wasm_f32x4_mul(wasm_f32x4_splat(bX), step), cs = wasm_f32x4_mul(wasm_f32x4_splat(cX), step), b4 = wasm_f32x4_splat(4 * bX), c4 = wasm_f32x4_splat(4 * cX), za = wasm_f32x4_splat(a[2]), zb = wasm_f32x4_splat(b[2] - a[2]), zc = wasm_f32x4_splat(c[2] - a[2]);
    for (int y = y0; y <= y1; y++, B += bY, C += cY) {
      float* row = Z + y * S4; v128_t p = wasm_f32x4_add(wasm_f32x4_splat(B), bs), q = wasm_f32x4_add(wasm_f32x4_splat(C), cs); for (int x = from; x <= x1; x += 4, p = wasm_f32x4_add(p, b4), q = wasm_f32x4_add(q, c4)) {
        const v128_t z = wasm_f32x4_add(za, wasm_f32x4_add(wasm_f32x4_mul(zb, p), wasm_f32x4_mul(zc, q))), was = wasm_v128_load(row + x); const v128_t in = wasm_v128_and(wasm_v128_and(wasm_f32x4_ge(p, none), wasm_f32x4_ge(q, none)), wasm_v128_and(wasm_f32x4_le(wasm_f32x4_add(p, q), one), wasm_f32x4_lt(z, was)));
        u32 bits = wasm_i32x4_bitmask(in); if (!bits) continue; if (x1 - x < 3) { bits &= (2u << (x1 - x)) - 1; if (!bits) continue; }
        if (px) { for (u32 rest = bits; rest; rest &= rest - 1) { const int g = __builtin_ctz(rest), i = x + g; const float f = B + bX * (float)(i - from), e = C + cX * (float)(i - from); const int iu = down(u0 + du * f + eu * e) & (pw - 1), iv = down(v0 + dv * f + ev * e) & (ph - 1); if ((float)px[iv * pw + iu] < cut + span * (float)lots[((i + ly) & 63) << 6 | ((y + lx) & 63)]) bits &= ~(1u << g); } if (!bits) continue; }
        wasm_v128_store(row + x, wasm_v128_bitselect(z, was, wasm_v128_load(which[bits])));
      }
    }
  }
}
/** Adds to `sum` how much of each place the light sees: nu by nv places from (u0, v0) in steps of du, dv, `lift` above the ground, which is known at `grid` points a side. m as in `see`, but for (u, height, v). */
API void ask(float* sum, u32 every, int nu, int nv, float u0, float v0, float du, float dv, float lift, const float* high, int grid, float step, float half, const float* m, const float* Z, int W, int H) {
  const int S4 = (W + 3) & ~3; const float most = (float)grid - 1.001f, w1 = (float)W - 1.001f, h1 = (float)H - 1.001f;
  for (int y = 0; y < nv; y++) for (int x = 0; x < nu; x++, sum += every) {
    const float u = u0 + (float)x * du, v = v0 + (float)y * dv; float a = u * step, b = v * step; a = a < 0 ? 0 : a > most ? most : a; b = b < 0 ? 0 : b > most ? most : b; const int i = (int)a, j = (int)b; const float p = a - i, q = b - j; const float* g = high + j * grid + i; const float h = (g[0] * (1 - p) + g[1] * p) * (1 - q) + (g[grid] * (1 - p) + g[grid + 1] * p) * q + lift, U = u - half, V = v - half;
    float X = U * m[0] + h * m[1] + V * m[2] + m[3] - 0.5f, Y = U * m[4] + h * m[5] + V * m[6] + m[7] - 0.5f; const float d = U * m[8] + h * m[9] + V * m[10] + m[11]; X = X < 0 ? 0 : X > w1 ? w1 : X; Y = Y < 0 ? 0 : Y > h1 ? h1 : Y; const int r = (int)X, s = (int)Y; const float e = X - r, f = Y - s; const float* z = Z + s * S4 + r;
    *sum += ((d <= z[0] ? 1 - e : 0) + (d <= z[1] ? e : 0)) * (1 - f) + ((d <= z[S4] ? 1 - e : 0) + (d <= z[S4 + 1] ? e : 0)) * f;
  }
}
