/** Films the canvas (and the sound, where it can be tapped) and hands over a video file. */
import { host as phone } from './host.ts';
type Host = { use(name: string): Promise<any> };

export interface Clip { readonly on: boolean; start(sound?: MediaStream | null): boolean; stop(): void }
export function createClip(canvas: HTMLCanvasElement, limit: number, done: (r: { ok: boolean; text: string }) => void): Clip {
  let rec: MediaRecorder | null = null, timer = 0;
  const kinds = ['video/mp4;codecs=avc1.640033,mp4a.40.2', 'video/mp4', 'video/webm;codecs=vp9,opus', 'video/webm'];
  return {
    get on() { return rec !== null; },
    start(sound) {
      if (rec || typeof MediaRecorder !== 'function' || !canvas.captureStream) return false;
      const type = kinds.find(k => MediaRecorder.isTypeSupported(k)), parts: Blob[] = []; if (!type) return false;
      try {
        const stream = canvas.captureStream(60); for (const t of sound?.getAudioTracks() ?? []) stream.addTrack(t);
        const r = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 18e6 }); rec = r;
        r.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
        r.onstop = () => { stream.getVideoTracks().forEach(t => t.stop()); rec = null; clearTimeout(timer); const b = new Blob(parts, { type: type.split(';')[0] }), at = new Date(), two = (n: number) => String(n).padStart(2, '0'); if (b.size) void save(`duskline-${at.getFullYear()}-${two(at.getMonth() + 1)}-${two(at.getDate())}-${two(at.getHours())}${two(at.getMinutes())}.${/mp4/.test(type) ? 'mp4' : 'webm'}`, b).then(done); else done({ ok: false, text: 'The clip came out empty' }); };
        r.onerror = () => { rec = null; done({ ok: false, text: 'Filming stopped' }); }; r.start(1000); timer = window.setTimeout(() => this.stop(), limit * 1000); return true;
      } catch { rec = null; return false; }
    },
    stop() { if (rec?.state === 'recording') rec.stop(); },
  };
}
/** Pages inside a frame may not start downloads themselves, the site around them does it. In our app the phone puts the clip into its gallery. */
export async function save(name: string, blob: Blob): Promise<{ ok: boolean; text: string }> {
  if (phone.app) return phone.save(name, blob);
  const host = (globalThis as { claude?: Host }).claude;
  if (typeof host?.use === 'function') {
    try { const d = await host.use('downloads'); if (d) { await d.save({ filename: name, data: blob }); return { ok: true, text: 'Clip saved' }; } } catch { return { ok: false, text: 'The clip was not saved' }; }
  }
  const a = document.createElement('a'), url = URL.createObjectURL(blob); a.href = url; a.download = name; a.style.display = 'none'; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 60000);
  return { ok: true, text: 'Clip saved' };
}
