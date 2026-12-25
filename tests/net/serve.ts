/** Which server the tests talk to: ours in Node, or with JAVA_SERVER=1 the one inside the Android app, run by the java on this computer.
 *  Both have to pass the same tests, so a friend who rides over somebody's phone notices no difference. */
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createInterface } from 'node:readline';
import type { RunningServer, ServerOptions as Options } from '../../server/index.mjs';

export type { RunningServer };
/** `slow`: ms that the phone needs for each piece of a file. */
export type ServerOptions = Options & { slow?: number };
export const JAVA = !!process.env.JAVA_SERVER;

const SOURCES = 'android/app/src/main/java/id/bambanggunawan/duskline', DESK = 'tests/net/phone/Desk.java', ANDROID = 'tests/net/phone/android.txt';
/** Everything in the app that needs no more of Android than there is of cardboard, compiled once per state of the files, and with no more than Java 8 has: that is what old phones offer. */
function classes(): string {
  const android = new Map(readFileSync(ANDROID, 'utf8').split(/^=== /m).slice(1).map((t) => [t.slice(0, t.indexOf('\n')).trim(), t.slice(t.indexOf('\n') + 1)] as const));
  const known = (f: string) => [...readFileSync(f, 'utf8').matchAll(/^import ((?:android|dalvik)[\w.]+);/gm)].every((m) => android.has(`${m[1].replaceAll('.', '/')}.java`));
  const files = [...readdirSync(SOURCES).filter((f) => f.endsWith('.java')).map((f) => join(SOURCES, f)).filter(known), DESK].sort();
  const hash = createHash('sha256'); for (const f of [...files, ANDROID]) hash.update(f).update(readFileSync(f));
  const dir = join(tmpdir(), `duskline-java-${hash.digest('hex').slice(0, 16)}`); if (existsSync(dir)) return dir;
  const work = mkdtempSync(join(tmpdir(), 'duskline-javac-')), made = join(work, 'classes'), cut = [...android].map(([name, text]) => { const f = join(work, name); mkdirSync(dirname(f), { recursive: true }); writeFileSync(f, text); return f; });
  try {
    execFileSync('javac', ['--release', '8', '-Xlint:-options', '-encoding', 'UTF-8', '-d', made, ...files, ...cut], { stdio: ['ignore', 'inherit', 'inherit'] });
    try { renameSync(made, dir); } catch { /* another test was quicker */ }
  } finally { rmSync(work, { recursive: true, force: true }); }
  return dir;
}
/** Before the first test begins: on a busy computer this may take longer than a test has time for. */
const CLASSES = JAVA ? classes() : '';

type Told = Record<string, any>;
let desk: { child: ChildProcess; ask(m: Told, hear: (t: Told) => boolean): void } | null = null, count = 0;
/** One Java program serves a whole test file. It ends when its input does. */
export function phone() {
  if (desk) return desk;
  const child = spawn('java', ['-cp', CLASSES, 'id.bambanggunawan.duskline.Desk'], { stdio: ['pipe', 'pipe', 'pipe'], env: { ...process.env, LC_ALL: 'C.UTF-8' } }), waiting = new Map<number, (t: Told) => boolean>();
  createInterface({ input: child.stderr! }).on('line', (l) => { if (!/^Picked up /.test(l)) console.error(`[java] ${l}`); });
  createInterface({ input: child.stdout! }).on('line', (l) => { const t = JSON.parse(l) as Told, hear = waiting.get(t.id); if (hear && !hear(t)) waiting.delete(t.id); });
  child.on('exit', (code) => { if (code) throw new Error(`The program that plays the phone is gone (${code}), as the app would be on a phone.`); });
  child.unref(); for (const s of [child.stdin, child.stdout, child.stderr]) (s as unknown as { unref?(): void }).unref?.();
  return desk = { child, ask(m, hear) { const id = ++count; waiting.set(m.id ??= id, hear); child.stdin!.write(`${JSON.stringify(m)}\n`); } };
}

async function startPhone(o: ServerOptions): Promise<RunningServer> {
  const d = phone(), m: Told = { do: 'start', port: o.port ?? 8787, host: o.host, dist: o.dist, trustProxy: o.trustProxy, data: o.data, limits: o.limits, slow: o.slow };
  let stats = { rooms: 0, players: 0 }, closed: Promise<void> | null = null;
  const port = await new Promise<number>((done, fail) => d.ask(m, (t) => {
    if (t.error) { fail(Object.assign(new Error(t.error), { code: t.error })); return false; }
    if (t.port) done(t.port); else if (t.rooms !== undefined) stats = { rooms: t.rooms, players: t.players };
    return true;
  }));
  return { port, stats: () => ({ ...stats }), close: () => closed ??= new Promise<void>((done) => d.ask({ do: 'close', id: m.id }, () => { done(); return false; })) };
}
export const startServer = async (o: ServerOptions = {}): Promise<RunningServer> => (JAVA ? startPhone(o) : (await import('../../server/index.mjs')).startServer(o));
