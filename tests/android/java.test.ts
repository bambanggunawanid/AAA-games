/** The parts of the Android app that need no phone: run on the JVM of this machine, where there is one. */
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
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

/** As much of Android as Sound.java asks for: every request is written down, and the test decides about the answer. */
const STAND_IN: Record<string, string> = {
  'android/media/AudioManager.java': `package android.media; public class AudioManager { public interface OnAudioFocusChangeListener { void onAudioFocusChange(int change); }
    public static final int AUDIOFOCUS_GAIN = 1, AUDIOFOCUS_LOSS = -1, AUDIOFOCUS_LOSS_TRANSIENT = -2, AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK = -3, AUDIOFOCUS_REQUEST_FAILED = 0, AUDIOFOCUS_REQUEST_GRANTED = 1, AUDIOFOCUS_REQUEST_DELAYED = 2; public static int answer = 1; public static String asked = "";
    public int requestAudioFocus(AudioFocusRequest r) { asked += " +"; return answer; } public int abandonAudioFocusRequest(AudioFocusRequest r) { asked += " -"; return 1; } }`,
  'android/media/AudioAttributes.java': 'package android.media; public class AudioAttributes { public static final int USAGE_GAME = 14, CONTENT_TYPE_MUSIC = 2; public static class Builder { public Builder setUsage(int u) { return this; } public Builder setContentType(int t) { return this; } public AudioAttributes build() { return new AudioAttributes(); } } }',
  'android/media/AudioFocusRequest.java': 'package android.media; public class AudioFocusRequest { public static class Builder { public Builder(int gain) {} public Builder setAudioAttributes(AudioAttributes a) { return this; } public Builder setAcceptsDelayedFocusGain(boolean b) { return this; } public Builder setWillPauseWhenDucked(boolean b) { return this; } public Builder setOnAudioFocusChangeListener(AudioManager.OnAudioFocusChangeListener l) { return this; } public AudioFocusRequest build() { return new AudioFocusRequest(); } } }',
  'id/bambanggunawan/duskline/MainActivity.java': 'package id.bambanggunawan.duskline; class MainActivity { String told = ""; void tell(String name, String what) { told += " " + (name.equals("dusklineSound") ? what : name); } <T> T getSystemService(Class<T> c) { try { return c.getConstructor().newInstance(); } catch (ReflectiveOperationException e) { throw new RuntimeException(e); } } }',
};
describe.skipIf(!java)('the speaker, which all apps share', () => {
  it('belongs to the game while its music plays, and to calls and other music whenever they want it', () => {
    const at = join(out, 'sound'), files = Object.entries(STAND_IN).map(([f, code]) => { const p = join(at, f); mkdirSync(dirname(p), { recursive: true }); writeFileSync(p, code); return p; });
    execFileSync('javac', ['--release', '17', '-encoding', 'UTF-8', '-d', at, ...files, join(main, 'java/id/bambanggunawan/duskline/Sound.java'), join(import.meta.dirname, 'SoundTest.java')], { stdio: 'pipe' });
    expect(execFileSync('java', ['-cp', at, 'id.bambanggunawan.duskline.SoundTest'], { encoding: 'utf8', stdio: 'pipe' }).trim()).toBe('all right');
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
  it('ask Android for what a ride needs: the whole screen lying on its side, never half of it', () => { expect(manifest).toMatch(/android:screenOrientation="sensorLandscape"/); expect(manifest).toMatch(/android:resizeableActivity="false"/); expect(manifest).toMatch(/android:appCategory="game"/); });
  it('let the display go dark and the speaker go to others once the page has ended and only words are left', () => {
    const app = read('android/app/src/main/java/id/bambanggunawan/duskline/MainActivity.java'), close = /private void close\(\) \{([\s\S]*?)\n  \}/.exec(app)![1], gone = app.slice(app.indexOf('boolean onRenderProcessGone('));
    expect(close).toContain('screen("");'); expect(close).toContain('sound.wanted(false);'); expect(gone.indexOf('close();')).toBeGreaterThan(0); expect(gone.indexOf('close();')).toBeLessThan(gone.indexOf('notice(R.string.full'));
  });
  it('take the package from there, not from the manifest', () => { expect(manifest).toMatch(/^<manifest xmlns:android/m); expect(manifest).not.toContain('package="'); });
});
