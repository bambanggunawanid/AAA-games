/** The fastest times of everybody who played on this server, one per browser, kept in a small JSON file.
 *    GET  /times?me=<word>                          -> {times: [{id, name, ms, color}]}, fastest first; the asker's own row has the id "me"
 *    POST /times {me, name, ms, color}              -> the same list, with the new time in it if it is the player's best
 *  A browser says its own time, so this is a list among friends and not a court. The words that stand for browsers never leave the server. */
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';

const KEEP = 1000, NEW_A_DAY = 20, SHOW = 60, FASTEST = 90_000, SLOWEST = 3_600_000, BODY = 600, PER_MINUTE = 20;
const word = v => typeof v === 'string' && /^[a-z0-9]{16,40}$/.test(v) ? v : '';
const shown = w => createHash('sha256').update(w).digest('base64url').slice(0, 12);

export function createTimes({ file, now = Date.now } = {}) {
  let rows = new Map(), saving = null, again = false; const asked = new Map(), added = new Map();
  const loaded = !file ? Promise.resolve() : readFile(file, 'utf8').then(t => { for (const r of JSON.parse(t)) if (word(r.me) && clean(r)) rows.set(r.me, { me: r.me, ...clean(r) }); }).catch(() => {});
  function clean(r) {
    const ms = Math.round(Number(r?.ms)), color = Number(r?.color); if (!(ms >= FASTEST && ms <= SLOWEST)) return null;
    const name = [...String(r?.name ?? '').normalize('NFC').replace(/[\p{C}\p{Default_Ignorable_Code_Point}<>"`\\]/gu, '').replace(/\s+/g, ' ').trim()].slice(0, 16).join('').trim() || 'Rider';
    return { name, ms, color: Number.isInteger(color) && color >= 0 && color <= 0xffffff ? color : 0xeee4d0 };
  }
  async function save() {
    if (!file) return; if (saving) { again = true; return; }
    saving = (async () => { do { again = false; try { await mkdir(dirname(file), { recursive: true }); await writeFile(`${file}.new`, JSON.stringify([...rows.values()])); await rename(`${file}.new`, file); } catch (e) { console.warn('The fastest times cannot be kept:', e.message); file = undefined; } } while (again && file); saving = null; })();
  }
  const sorted = () => [...rows.values()].sort((a, b) => a.ms - b.ms);
  function list(me) { const all = sorted(), out = all.slice(0, SHOW); const own = rows.get(me); if (own && !out.includes(own)) out.push(own); return { times: out.map(r => ({ id: r.me === me ? 'me' : shown(r.me), name: r.name, ms: r.ms, color: r.color })) }; }
  /** True while this visitor may write; counts per minute. */
  function allowed(who) { const t = now(), a = asked.get(who); if (!a || t - a.t > 60_000) { if (asked.size > 5000) asked.clear(); asked.set(who, { t, n: 1 }); return true; } return ++a.n <= PER_MINUTE; }
  /** New players per visitor and day: enough for a full room behind one address, too few to flush the list. */
  function welcome(who) { const day = Math.floor(now() / 86_400_000), a = added.get(who); if (!a || a.day !== day) { if (added.size > 5000) added.clear(); added.set(who, { day, n: 1 }); return true; } return ++a.n <= NEW_A_DAY; }
  const read = req => new Promise((done, fail) => { let s = ''; req.setEncoding('utf8'); req.on('data', d => { s += d; if (s.length > BODY) { fail(new Error('too long')); req.destroy(); } }); req.on('end', () => done(s)); req.on('error', fail); });

  return {
    loaded, count: () => rows.size,
    /** Answers a request for /times with `reply(status, object)`. `who` tells visitors apart for the limit. */
    async serve(req, url, who, reply) {
      await loaded; if (req.method === 'GET' || req.method === 'HEAD') return reply(200, list(word(url.searchParams.get('me'))));
      if (req.method !== 'POST') return reply(405, { error: 'GET or POST' }); if (!allowed(who)) return reply(429, { error: 'Too many times at once' });
      let raw; try { raw = JSON.parse(await read(req)); } catch { return reply(400, { error: 'Not a time' }); }
      const me = word(raw?.me), r = clean(raw); if (!me || !r) return reply(400, { error: 'Not a time' });
      if (!rows.has(me) && !welcome(who)) return reply(429, { error: 'Too many new players today' });
      const old = rows.get(me); if (!old || r.ms < old.ms || r.name !== old.name || r.color !== old.color) { rows.set(me, { me, ...r, ms: Math.min(r.ms, old?.ms ?? Infinity) }); if (rows.size > KEEP) rows = new Map(sorted().slice(0, KEEP).map(x => [x.me, x])); void save(); }
      return reply(200, list(me));
    },
    async close() { while (saving) await saving; },
  };
}
