package id.bambanggunawan.duskline;

import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.Arrays;
import java.util.Base64;

/** A WebSocket over a wire, either end of it. Mistakes of the other side, the goodbye and all close codes are dealt with as the `ws` package of the Node server does it. */
final class Line implements Wire.User {
  interface Ear {
    /** A message, or null for one that is no text. */
    void heard(String text);
    /** The other end has knocked or answered a knock. */
    void beat();
    /** Everything that was said has left. */
    default void drained() { }
    /** It is over. 1006: without a goodbye. */
    void closed(int code, String why);
  }
  static final int OPEN = 1, CLOSING = 2, CLOSED = 3, NO_CODE = 1005, LOST = 1006;
  private static final int GOODBYE = 30000, FRAGMENTS = 16384;                         // ms for the other end to answer it, pieces of one message
  private static final int UNREAD = 1 << 16, UNHEARD = 1 << 18;                        // bytes of answers that nobody fetches, and of talk that goes on after the goodbye
  private static final int TEXT = 1, BINARY = 2, CLOSE = 8, PING = 9, PONG = 10;
  private static final SecureRandom RANDOM = new SecureRandom();

  private final Wire wire; private final Ear ear; private final boolean client; private final int most;
  private int state = OPEN, code = LOST, kind, pieces; private String why = ""; private byte[] parts = {};
  private boolean deaf, said, answered, wrong; private long after; private Loop.Timer late;

  /** `client`: which end this is. `most`: bytes of the longest message that is taken. */
  Line(Wire wire, boolean client, int most, Ear ear) { this.wire = wire; this.client = client; this.most = most; this.ear = ear; }

  int state() { return state; }
  long waiting() { return wire.waiting(); }
  void pause() { wire.pause(); }
  void resume() { wire.resume(); }

  void send(String text) { if (state == OPEN) frame(TEXT, text.getBytes(StandardCharsets.UTF_8)); }
  void ping() { if (state == OPEN) frame(PING, new byte[0]); }
  void close(int code, String why) {
    if (state == CLOSED) return;
    if (state == OPEN) {
      state = CLOSING; late = wire.loop.after(GOODBYE, this::terminate);
      byte[] w = why.getBytes(StandardCharsets.UTF_8), b = new byte[code == NO_CODE ? 0 : 2 + Math.min(123, w.length)];
      if (b.length > 0) { b[0] = (byte) (code >> 8); b[1] = (byte) code; System.arraycopy(w, 0, b, 2, b.length - 2); }
      frame(CLOSE, b); said = true;
    }
    if (said && (answered || wrong)) wire.end();
  }
  void terminate() { if (state != CLOSED) { state = CLOSING; wire.destroy(); } }

  private void frame(int op, byte[] data) {
    int n = data.length, mask = client ? RANDOM.nextInt() : 0; ByteBuffer b = ByteBuffer.allocate(n + 14);
    b.put((byte) (0x80 | op)); int m = client ? 0x80 : 0;
    if (n < 126) b.put((byte) (m | n)); else if (n < 65536) b.put((byte) (m | 126)).putShort((short) n); else b.put((byte) (m | 127)).putLong(n);
    if (client) { b.putInt(mask); for (int i = 0; i < n; i++) data[i] ^= (byte) (mask >> (24 - 8 * (i & 3))); }
    b.put(data).flip(); wire.send(b);
  }

  /* ---------- hearing ---------- */

  @Override public void data(ByteBuffer in) {
    if (said && (after += in.remaining()) > UNHEARD) { terminate(); return; }
    while (!deaf && state != CLOSED && next(in)) { /* one frame after the other */ }
    if (deaf) in.position(in.limit());
  }
  @Override public void drained() { ear.drained(); }
  @Override public void ended() { if (state == OPEN) state = CLOSING; if (late == null) late = wire.loop.after(GOODBYE, this::terminate); wire.end(); }
  @Override public void closed() { state = CLOSED; if (late != null) late.cancel(); ear.closed(code, why); }

  /** The other end does not keep to the rules: it is told so and heard no more. */
  private boolean mistake(int code) { deaf = wrong = true; close(code, ""); return false; }

  /** Takes one frame out of `in`. False when it is not all there yet, or when nothing more is wanted. */
  private boolean next(ByteBuffer in) {
    int have = in.remaining(), p = in.position(); if (have < 2) return false;
    int a = in.get(p), b = in.get(p + 1), op = a & 15, head = 2; boolean fin = a < 0; long n = b & 127;
    if ((a & 0x70) != 0) return mistake(1002);
    if (op == 0 ? kind == 0 : op == TEXT || op == BINARY ? kind != 0 : op < CLOSE || op > PONG || !fin || n > 125 || (op == CLOSE && n == 1)) return mistake(1002);
    if ((b < 0) == client) return mistake(1002);                                                       // clients mask what they say, servers do not
    if (n == 126) { if (have < 4) return false; n = in.getShort(p + 2) & 0xffff; head = 4; } else if (n == 127) { if (have < 10) return false; n = in.getLong(p + 2); head = 10; }
    if (op < CLOSE && (n < 0 || n + parts.length > most)) return mistake(1009);
    if (!client) head += 4;
    if (have < head + n) return false;
    byte[] d = new byte[(int) n]; int mask = client ? 0 : in.getInt(p + head - 4); in.position(p + head); in.get(d);
    if (mask != 0) for (int i = 0; i < d.length; i++) d[i] ^= (byte) (mask >> (24 - 8 * (i & 3)));
    if (op >= CLOSE) return control(op, d);
    if (++pieces > FRAGMENTS) return mistake(1008);
    if (op != 0) kind = op;
    if (parts.length == 0) parts = d; else if (d.length > 0) { int old = parts.length; parts = Arrays.copyOf(parts, old + d.length); System.arraycopy(d, 0, parts, old, d.length); }
    if (!fin) return true;
    byte[] all = parts; int what = kind; parts = new byte[0]; kind = pieces = 0;
    String text = what == TEXT ? decode(all, 0) : null; if (what == TEXT && text == null) return mistake(1007);
    ear.heard(text); return true;
  }

  private boolean control(int op, byte[] d) {
    if (op != CLOSE) { if (op == PING && state == OPEN) { if (wire.waiting() > UNREAD) terminate(); else frame(PONG, d); } ear.beat(); return true; }
    int c = d.length == 0 ? NO_CODE : (d[0] & 255) << 8 | d[1] & 255; String w = decode(d, Math.min(2, d.length));
    if (d.length > 0 && !(c >= 1000 && c <= 1014 && (c < 1004 || c > 1006) || c >= 3000 && c <= 4999)) return mistake(1002);
    if (w == null) return mistake(1007);
    code = c; why = w; answered = deaf = true; close(c, w); return false;
  }

  private static String decode(byte[] d, int from) {
    try { CharBuffer c = StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT).onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(d, from, d.length - from)); return c.toString(); } catch (CharacterCodingException e) { return null; }
  }

  /* ---------- shaking hands ---------- */

  static String key() { byte[] b = new byte[16]; RANDOM.nextBytes(b); return Base64.getEncoder().encodeToString(b); }
  /** What a server answers to this key, so that nothing else can be taken for a WebSocket server. */
  static String accept(String key) {
    try { return Base64.getEncoder().encodeToString(MessageDigest.getInstance("SHA-1").digest((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").getBytes(StandardCharsets.US_ASCII))); } catch (java.security.NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
  }
}
