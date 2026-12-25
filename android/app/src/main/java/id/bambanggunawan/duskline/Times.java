package id.bambanggunawan.duskline;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executor;
import java.util.regex.Pattern;

/** The fastest times of everybody who rode over this phone: server/times.mjs in Java. The words that stand for browsers never leave the phone. */
final class Times {
  interface Reply { void say(int status, String json); }
  private static final int KEEP = 1000, NEW_A_DAY = 20, SHOW = 60, FASTEST = 90_000, SLOWEST = 3_600_000, PER_MINUTE = 20, USUAL = 0xeee4d0;
  static final int BODY = 600;                             // letters of a time somebody sends
  private static final Pattern WORD = Pattern.compile("[a-z0-9]{16,40}");

  private static final class Row { final String me, name; final long ms; final int color; Row(String me, String name, long ms, int color) { this.me = me; this.name = name; this.ms = ms; this.color = color; } }
  /** How often somebody has asked since then, or today. */
  private static final class Count { long at; int n; Count(long at) { this.at = at; n = 1; } }

  private final File file; private final Executor worker; private LinkedHashMap<String, Row> rows = new LinkedHashMap<>(); private final HashMap<String, Count> asked = new HashMap<>(), added = new HashMap<>();
  private final Object writing = new Object(); private long made, written;

  /** Reads what is there, so this must not happen where nothing may wait. `file` null: only in memory. */
  Times(File file, Executor worker) {
    this.file = file; this.worker = worker; if (file == null || !file.isFile()) return;
    try (InputStream in = new FileInputStream(file)) {
      byte[] all = new byte[(int) Math.min(file.length(), 1 << 20)]; int n = 0; for (int k; n < all.length && (k = in.read(all, n, all.length - n)) > 0; ) n += k;
      List<Object> old = Json.list(Json.parse(new String(all, 0, n, StandardCharsets.UTF_8)));
      if (old != null) for (Object o : old) { Row r = clean(o); if (r != null) rows.put(r.me, r); }
    } catch (IOException | Json.Bad e) { /* starts fresh */ }
  }

  private static String word(Object v) { return v instanceof String && WORD.matcher((String) v).matches() ? (String) v : ""; }
  private static String shown(String word) {
    byte[] hash; try { hash = MessageDigest.getInstance("SHA-256").digest(word.getBytes(StandardCharsets.UTF_8)); } catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    return Base64.getUrlEncoder().withoutPadding().encodeToString(hash).substring(0, 12);
  }

  /** The time somebody claims, with everything in order, or null when it is none. */
  private static Row clean(Object said) {
    Map<String, Object> r = Json.map(said); if (r == null) return null;
    double ms = number(r.get("ms")), color = number(r.get("color")); String me = word(r.get("me")); long whole = Math.round(ms);
    if (me.isEmpty() || whole < FASTEST || whole > SLOWEST) return null;                  // no number at all is rounded to 0
    return new Row(me, name(r.get("name")), whole, color == Math.rint(color) && color >= 0 && color <= 0xffffff ? (int) color : USUAL);
  }
  private static double number(Object v) { if (v instanceof String) try { return Double.parseDouble(((String) v).trim()); } catch (NumberFormatException e) { return Double.NaN; } return Json.num(v); }
  /** 1 to 16 letters that can be seen, nothing that reads as markup. */
  private static String name(Object v) {
    String raw = v instanceof String ? Normalizer.normalize((String) v, Normalizer.Form.NFC) : v instanceof Json.Num ? ((Json.Num) v).text : ""; StringBuilder b = new StringBuilder(); int letters = 0; boolean gap = false;
    for (int i = 0, c; i < raw.length() && letters < 16; i += Character.charCount(c)) {
      c = raw.codePointAt(i); int type = Character.getType(c);
      if (type == Character.CONTROL || type == Character.FORMAT || type == Character.SURROGATE || type == Character.PRIVATE_USE || type == Character.UNASSIGNED || unseen(c) || "<>\"`\\".indexOf(c) >= 0) continue;
      if (Character.isWhitespace(c) || Character.isSpaceChar(c)) { gap = letters > 0; continue; }
      if (gap) { gap = false; b.append(' '); if (++letters == 16) break; }
      b.appendCodePoint(c); letters++;
    }
    String s = b.toString().trim(); return s.isEmpty() ? "Rider" : s;
  }
  /** What Unicode calls ignorable: letters that take no room and show nothing. */
  private static boolean unseen(int c) {
    return c == 0xad || c == 0x34f || c == 0x61c || c == 0x115f || c == 0x1160 || c == 0x17b4 || c == 0x17b5 || (c >= 0x180b && c <= 0x180f) || (c >= 0x200b && c <= 0x200f) || (c >= 0x202a && c <= 0x202e) || (c >= 0x2060 && c <= 0x206f)
      || c == 0x3164 || (c >= 0xfe00 && c <= 0xfe0f) || c == 0xfeff || c == 0xffa0 || (c >= 0xfff0 && c <= 0xfff8) || (c >= 0x1bca0 && c <= 0x1bca3) || (c >= 0x1d173 && c <= 0x1d17a) || (c >= 0xe0000 && c <= 0xe0fff);
  }

  private List<Row> sorted() { ArrayList<Row> all = new ArrayList<>(rows.values()); all.sort((a, b) -> Long.compare(a.ms, b.ms)); return all; }
  /** Fastest first. The own row of whoever asks has the id "me" and is there however slow it is. */
  String list(String asker) {
    String me = word(asker); List<Row> all = sorted(); ArrayList<Row> out = new ArrayList<>(all.subList(0, Math.min(SHOW, all.size()))); Row own = rows.get(me); if (own != null && !out.contains(own)) out.add(own);
    ArrayList<Object> times = new ArrayList<>();
    for (Row r : out) { LinkedHashMap<String, Object> t = new LinkedHashMap<>(); t.put("id", r.me.equals(me) ? "me" : shown(r.me)); t.put("name", r.name); t.put("ms", r.ms); t.put("color", r.color); times.add(t); }
    return "{\"times\":" + Json.text(times) + "}";
  }

  /** True while this visitor may write; counts per minute. */
  boolean allowed(String who) {
    long t = System.currentTimeMillis(); Count a = asked.get(who); if (a != null && Math.abs(t - a.at) <= 60_000) return ++a.n <= PER_MINUTE;
    if (asked.size() > 5000) asked.clear(); asked.put(who, new Count(t)); return true;
  }
  /** New players per visitor and day: enough for a full room behind one address, too few to flush the list. */
  private boolean welcome(String who) {
    long day = System.currentTimeMillis() / 86_400_000; Count a = added.get(who); if (a != null && a.at == day) return ++a.n <= NEW_A_DAY;
    if (added.size() > 5000) added.clear(); added.put(who, new Count(day)); return true;
  }

  /** Somebody says how fast he was. */
  void put(String text, String who, Reply reply) {
    Row r = text.length() > BODY ? null : clean(Json.object(text));
    if (r == null) { reply.say(400, "{\"error\":\"Not a time\"}"); return; }
    if (!rows.containsKey(r.me) && !welcome(who)) { reply.say(429, "{\"error\":\"Too many new players today\"}"); return; }
    Row old = rows.get(r.me);
    if (old == null || r.ms < old.ms || !r.name.equals(old.name) || r.color != old.color) {
      rows.put(r.me, new Row(r.me, r.name, old == null ? r.ms : Math.min(r.ms, old.ms), r.color));
      if (rows.size() > KEEP) { LinkedHashMap<String, Row> kept = new LinkedHashMap<>(); for (Row x : sorted().subList(0, KEEP)) kept.put(x.me, x); rows = kept; }
      save();
    }
    reply.say(200, list(r.me));
  }

  /** The newest state goes to the disk in one piece, or not at all. */
  private void save() {
    if (file == null) return;
    ArrayList<Object> all = new ArrayList<>(); for (Row r : rows.values()) { LinkedHashMap<String, Object> o = new LinkedHashMap<>(); o.put("me", r.me); o.put("name", r.name); o.put("ms", r.ms); o.put("color", r.color); all.add(o); }
    byte[] text = Json.text(all).getBytes(StandardCharsets.UTF_8); long mine = ++made;
    worker.execute(() -> {
      synchronized (writing) {
        if (mine < written) return;
        File next = new File(file.getPath() + ".new"), dir = file.getParentFile(); if (dir != null && !dir.isDirectory() && !dir.mkdirs()) System.err.println("The fastest times cannot be kept: no folder");
        try (FileOutputStream out = new FileOutputStream(next)) { out.write(text); out.getFD().sync(); } catch (IOException e) { System.err.println("The fastest times cannot be kept: " + e.getMessage()); return; }
        if (next.renameTo(file)) written = mine;
      }
    });
  }
}
