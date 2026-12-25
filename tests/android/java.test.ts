/** The parts of the Android app that need no phone: run on the JVM of this machine, where there is one. */
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

const root = join(import.meta.dirname, '../..'), main = join(root, 'android/app/src/main'), java = spawnSync('javac', ['-version']).status === 0, out = mkdtempSync(join(tmpdir(), 'duskline-java-'));
const run = (...a: string[]) => execFileSync('java', ['-cp', out, 'id.bambanggunawan.duskline.SiteTest', ...a], { encoding: 'utf8', stdio: 'pipe' }).trim();
afterAll(() => rmSync(out, { recursive: true, force: true }));

describe.skipIf(!java)('addresses inside the app', () => {
  beforeAll(() => { execFileSync('javac', ['--release', '17', '-encoding', 'UTF-8', '-d', out, join(main, 'java/id/bambanggunawan/duskline/Site.java'), join(import.meta.dirname, 'SiteTest.java')], { stdio: 'pipe' }); });
  it('lead to files of the game and nowhere else', () => { expect(run()).toBe('all right'); });
  it('have the same content types as on the server', () => {
    const table = /const TYPES = \{([\s\S]*?)\n\};/.exec(readFileSync(join(root, 'server/static.mjs'), 'utf8'))![1].replaceAll('${TEXT}', ''), types = [...table.matchAll(/(\w+): (['`])([^'`]+)\2/g)].map(m => [m[1], m[3]]);
    expect(types.length).toBeGreaterThan(25); expect(run('types', ...types.map(t => t[0])).split('\n')).toEqual(types.map(t => t[1]));
  });
  it('name every file of the game', () => {
    const walk = (d: string, p = ''): string[] => readdirSync(join(d, p), { withFileTypes: true }).flatMap(e => (e.name.startsWith('.') ? [] : e.isDirectory() ? walk(d, `${p}${e.name}/`) : [p + e.name])), files = walk(join(root, 'public'));
    expect(run('files', ...files.map(f => `https://appassets.androidplatform.net/${f}?v=abc`)).split('\n')).toEqual(files.map(f => `www/${f}`));
  });
});

/** What stands in two places has to be the same. */
describe('the two ways to build the app', () => {
  const read = (p: string) => readFileSync(join(root, p), 'utf8'), gradle = read('android/app/build.gradle'), script = read('android/build.sh'), manifest = read('android/app/src/main/AndroidManifest.xml');
  it('agree about package, Android versions and what is left unpacked', () => {
    const [, id, min, target] = /^id=(\S+) min=(\d+) target=(\d+)$/m.exec(script)!;
    expect(gradle).toContain(`namespace = '${id}'`); expect(gradle).toContain(`applicationId = '${id}'`); expect(gradle).toContain(`minSdk = ${min}\n`); expect(gradle).toContain(`targetSdk = ${target}\n`); expect(gradle).toContain(`compileSdk = ${target}\n`);
    expect(/noCompress\.addAll\(\[([^\]]+)\]\)/.exec(gradle)![1].match(/\w+/g)).toEqual([...script.matchAll(/ -0 (\w+)/g)].map(m => m[1]));
    const since = /1767225600/; expect(gradle).toMatch(since); expect(script).toMatch(since); expect(new Date(1767225600 * 1000).toISOString()).toBe('2026-01-01T00:00:00.000Z');
  });
  it('take the package from there, not from the manifest', () => { expect(manifest).toMatch(/^<manifest xmlns:android/m); expect(manifest).not.toContain('package="'); });
});
