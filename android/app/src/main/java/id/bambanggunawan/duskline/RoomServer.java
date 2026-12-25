package id.bambanggunawan.duskline;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.SelectionKey;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.function.Predicate;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.GZIPOutputStream;

/** The room server inside the phone: what server/index.mjs does on a computer, with the same answers, limits and close codes. It keeps the rooms on /ws, lists the open ones on /rooms and the
 *  fastest times on /times, and hands out the game itself, so that friends without the app only need a browser.
 *  Nothing in here knows Android. tests/net/server.test.ts and static.test.ts run against this one too, see tests/net/serve.ts. */
public final class RoomServer {
  /** Where the files of the game come from. Asked on a thread that may read from the disk, never for anything hidden or outside. */
  public interface Files {
    /** The file with this name ("index.html", "assets/world/track.json") or null. The same object for as long as the file stays the same: what the server finds out about a file is kept in it. */
    Entry find(String name) throws IOException;
  }
  public abstract static class Entry {
    final long size; private String tag; private byte[] small; private boolean tried;
    protected Entry(long size) { this.size = size; }
    protected abstract InputStream open() throws IOException;
  }
  /** How to run. The usual values are those for a phone. */
  static final class Options {
    int port = 8787, trustProxy = 0; String host = null; Files files = name -> null; File data = null; Rooms.Limits limits = new Rooms.Limits();
    /** Whether others may come in by this address of the phone. Asked on the server's own thread. */
    Predicate<InetAddress> home = a -> true;
  }

  private static final int HEAD = 16384, CHUNK = 65536;                                     // bytes of a request before its body, bytes read from the disk at once
  private static final int FIRST = 15000, IDLE = 5000, STUCK = 30000, LAST = 2000;          // ms for a whole request, between two requests (as promised), without a byte getting through, and for goodbyes
  private static final int CONNECTIONS = 400;                                               // of everybody together: a phone runs out of handles before it runs out of anything else

  private final Options o; private final Loop loop; private final Rooms rooms; private final Times times; private final ServerSocketChannel door; private final double begun = Loop.now();
  /** Reads and packs files. Somebody rides on this very phone meanwhile, so this work steps back behind the picture. What still comes when it has ended is done at once: a file wants to be closed. */
  private final ThreadPoolExecutor worker = new ThreadPoolExecutor(2, 2, 10, TimeUnit.SECONDS, new LinkedBlockingQueue<>(),
    r -> { Thread t = new Thread(r, "duskline-files"); t.setDaemon(true); t.setPriority(Thread.NORM_PRIORITY - 1); return t; }, (r, ended) -> r.run());
  private final HashSet<Visit> visits = new HashSet<>(); private final HashMap<String, Integer> from = new HashMap<>(); private int open;
  private volatile int[] inside = {0, 0}; private volatile double guestAt = -1e12; private boolean closing;

  /** Takes the port or throws. Everything else happens on threads of its own. */
  RoomServer(Options o) throws IOException {
    this.o = o; worker.allowCoreThreadTimeOut(true); door = ServerSocketChannel.open();
    InetSocketAddress at = o.host == null ? new InetSocketAddress(o.port) : new InetSocketAddress(InetAddress.getByName(o.host), o.port);
    try { door.socket().setReuseAddress(true); door.socket().bind(at, 128); } catch (IOException | RuntimeException e) { door.close(); throw e; }
    try { loop = new Loop("duskline-rooms"); } catch (IOException e) { door.close(); throw e; }
    times = new Times(o.data == null ? null : new File(o.data, "times.json"), worker);
    Rooms[] made = {null}; rooms = made[0] = new Rooms(loop, o.limits, () -> inside = new int[] { made[0].rooms(), made[0].players() });
    loop.soon(() -> { try { new Door(); } catch (IOException e) { e.printStackTrace(); } sweep(); });
  }

  int port() { return door.socket().getLocalPort(); }
  /** How many rooms and riders there are, for other threads: always both of the same moment. */
  int[] stats() { return inside; }
  int players() { return inside[1]; }
  /** ms since somebody else than this phone itself has asked for anything. */
  double quiet() { return Loop.now() - guestAt; }

  /** Tells everyone, lets running downloads finish for a moment, then ends and calls `then`. From any thread. */
  void close(Runnable then) {
    loop.soon(() -> {
      if (closing) return; closing = true;
      try { door.close(); } catch (IOException e) { /* closed is closed */ }
      double late = Loop.now() + LAST; Runnable[] again = {null};
      again[0] = () -> {
        for (Visit v : new ArrayList<>(visits)) if (!v.busy || Loop.now() > late) v.wire.destroy();
        if (!visits.isEmpty()) { loop.after(20, again[0]); return; }
        worker.shutdown(); loop.stop(); if (then != null) then.run();
      };
      rooms.close(again[0]);
    });
  }

  /* ---------- connections ---------- */

  private final class Door implements Loop.Ear {
    private final SelectionKey key; Door() throws IOException { key = loop.listen(door, SelectionKey.OP_ACCEPT, this); }
    @Override public void ready(SelectionKey k) throws IOException { for (SocketChannel c; !closing && (c = door.accept()) != null; ) try { take(c); } catch (IOException e) { c.close(); } }
    /** No handles left, or the like: waits a moment instead of asking again and again. */
    @Override public void failed(Throwable e) { if (!key.isValid()) return; key.interestOps(0); loop.after(500, () -> { if (key.isValid()) key.interestOps(SelectionKey.OP_ACCEPT); }); }
  }
  private void take(SocketChannel c) throws IOException {
    // A phone may also have an address on the mobile network. From there nobody gets in: this is for the same Wi-Fi. Some carriers give their customers addresses that look like those of a Wi-Fi, so
    // it counts by which address of the phone somebody comes as well.
    InetSocketAddress who = (InetSocketAddress) c.getRemoteAddress(), by = (InetSocketAddress) c.getLocalAddress();
    if (who == null || by == null || !(who.getAddress().isLoopbackAddress() || (Wire.near(who.getAddress()) && o.home.test(by.getAddress())))) { c.close(); return; }
    String name = Rooms.network(who.getAddress().getHostAddress()); Integer has = from.get(name);
    if (open >= CONNECTIONS || (has != null && has > 2 * o.limits.perAddress + 40 && o.trustProxy == 0)) { c.close(); return; }       // the browser of a friend needs six
    boolean guest = !who.getAddress().isLoopbackAddress(); if (guest) guestAt = Loop.now();
    Visit v = new Visit(name, guest); v.wire = Wire.accepted(loop, c, v); visits.add(v); open++; from.put(name, has == null ? 1 : has + 1);
  }
  private void gone(String name) { open--; Integer has = from.get(name); if (has == null || has <= 1) from.remove(name); else from.put(name, has - 1); }
  /** Lets go of those who take their time on purpose. */
  private void sweep() {
    if (closing) return; double now = Loop.now(); loop.after(1000, this::sweep);
    for (Visit v : visits) if (v.busy && v.guest) guestAt = now;
    for (Visit v : new ArrayList<>(visits)) if (v.tired(now)) v.wire.destroy();
  }

  private static final class Request {
    String method = "GET", target, path; boolean old, last, brings; final HashMap<String, String> heads = new HashMap<>();      // last: the connection ends after it; brings: there is more than these lines
    String head(String name) { String v = heads.get(name); return v == null ? "" : v; }
    /** One value of what stands behind the question mark, or "". */
    String query(String name) {
      int q = target.indexOf('?'); if (q < 0) return "";
      for (String part : target.substring(q + 1).split("&")) if (part.startsWith(name + "=")) { String v = decode(part.substring(name.length() + 1).replace('+', ' ')); return v == null ? "" : v; }
      return "";
    }
  }
  private static final Pattern FIRST_LINE = Pattern.compile("([!#$%&'*+.^_`|~0-9A-Za-z-]+) (\\S+) HTTP/1\\.([01])"), NAME = Pattern.compile("[!#$%&'*+.^_`|~0-9A-Za-z-]+"), PLAIN_HTTP = Pattern.compile("\"scheme\":\\s*\"http\"");

  /** The request in these lines, or null when it is none. */
  private static Request parse(String text) {
    String[] lines = text.split("\r\n"); Matcher f = FIRST_LINE.matcher(lines[0]); if (!f.matches()) return null;
    Request r = new Request(); r.method = f.group(1); r.target = f.group(2); r.old = f.group(3).equals("0");
    for (int i = 1; i < lines.length; i++) {
      int colon = lines[i].indexOf(':'); if (colon < 0 || !NAME.matcher(lines[i].substring(0, colon)).matches()) return null;
      String name = lines[i].substring(0, colon).toLowerCase(Locale.ROOT), value = lines[i].substring(colon + 1).trim(), was = r.heads.get(name);
      for (int k = 0; k < value.length(); k++) if (value.charAt(k) < ' ' && value.charAt(k) != '\t' || value.charAt(k) == 127) return null;
      if (was != null && (name.equals("content-length") || name.equals("host") || name.equals("transfer-encoding"))) return null;             // two of these are a trick
      r.heads.put(name, was == null ? value : was + ", " + value);
    }
    if (!r.old && !r.heads.containsKey("host")) return null;
    if (r.heads.containsKey("transfer-encoding") && !r.head("transfer-encoding").equalsIgnoreCase("chunked")) return null;
    if (r.heads.containsKey("content-length") && (r.heads.containsKey("transfer-encoding") || !r.head("content-length").matches("\\d{1,18}"))) return null;
    r.brings = r.heads.containsKey("transfer-encoding") || (r.heads.containsKey("content-length") && Long.parseLong(r.head("content-length")) > 0);
    if (r.target.regionMatches(true, 0, "http://", 0, 7)) { int at = r.target.indexOf('/', 7); r.target = at < 0 ? "/" : r.target.substring(at); }
    int cut = r.target.indexOf('#'); if (cut >= 0) r.target = r.target.substring(0, cut); cut = r.target.indexOf('?'); r.path = cut < 0 ? r.target : r.target.substring(0, cut);
    String c = r.head("connection").toLowerCase(Locale.ROOT); r.last = r.old ? !c.contains("keep-alive") : c.contains("close");
    return r;
  }
  /** Percent signs taken out, or null when that gives no proper text. */
  static String decode(String s) {
    if (s.indexOf('%') < 0) return s;
    ByteArrayOutputStream b = new ByteArrayOutputStream();
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i); if (c != '%') { if (c > 126) return null; b.write(c); continue; }
      int hi = i + 2 < s.length() ? Json.hex(s.charAt(i + 1)) : -1, lo = i + 2 < s.length() ? Json.hex(s.charAt(i + 2)) : -1; if (hi < 0 || lo < 0) return null;
      b.write(hi << 4 | lo); i += 2;
    }
    try { return StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(b.toByteArray())).toString(); } catch (CharacterCodingException e) { return null; }
  }

  /** The nearest proxy appends the address it sees at the end of the list, everything before that anyone can invent. */
  private String addressOf(Request r, String peer) {
    ArrayList<String> hops = new ArrayList<>(); if (o.trustProxy > 0) for (String s : r.head("x-forwarded-for").split(",")) if (!s.trim().isEmpty()) hops.add(s.trim());
    return Rooms.network(hops.size() >= o.trustProxy && o.trustProxy > 0 ? hops.get(hops.size() - o.trustProxy) : peer);
  }

  /** A browser on the line: one request after the other, until one of them becomes a WebSocket. */
  private final class Visit implements Wire.User {
    final String peer; final boolean guest; Wire wire; double since = Loop.now(); boolean busy, served, started, ending;         // since: this request began, or the last one was answered
    private Request asked; private InputStream file; private long left; private boolean reading;
    ByteArrayOutputStream body; private long more; private boolean chunks;                                                // of a request that brings something along; more: bytes still to come, or -1 before the size of the next chunk
    Visit(String peer, boolean guest) { this.peer = peer; this.guest = guest; }

    @Override public void data(ByteBuffer in) {
      while (!busy && !ending && in.hasRemaining() && !full()) {
        if (!started) { started = true; since = Loop.now(); }
        if (body != null) { if (!collect(in)) break; continue; }
        while (in.hasRemaining() && (in.get(in.position()) == '\r' || in.get(in.position()) == '\n')) in.get();         // some send an empty line too many
        int end = line(in, "\r\n\r\n");
        if (end < 0) { if (in.remaining() > HEAD) { asked = null; refuse(431, "Too much to read.\n"); } break; }
        if (end > HEAD) { asked = null; refuse(431, "Too much to read.\n"); break; }
        asked = parse(take(in, end)); take(in, 4); if (asked == null) refuse(400, "Bad request.\n"); else try { answer(); } catch (RuntimeException e) { e.printStackTrace(); refuse(500, "Something went wrong.\n"); }
        if (wire.user != this) return;
      }
      if (ending) in.position(in.limit()); else if (busy || full()) wire.pause();
    }
    /** Whoever asks and asks without fetching the answers is not listened to any further, they would fill the memory. */
    private boolean full() { return wire.waiting() > CHUNK; }
    /** Whether this has taken too long. As long as something is on its way to him, only standing still counts: a weak Wi-Fi is no offence. */
    boolean tired(double now) { double moved = Math.max(wire.movedAt, since); return busy || wire.waiting() > 0 ? now - moved > STUCK : ending ? now - moved > LAST : now - since > FIRST || (served && !started && now - moved > IDLE + 1000); }
    @Override public void drained() { pump(); if (!busy) wire.resume(); }
    @Override public void ended() { if (!busy) wire.end(); else ending = asked.last = true; }
    @Override public void closed() { visits.remove(this); shut(); gone(peer); }
    private void shut() { InputStream f = file; file = null; if (f != null) worker.execute(() -> { synchronized (f) { try { f.close(); } catch (IOException e) { /* only read */ } } }); }

    /** How far away `mark` is, or -1. */
    private int line(ByteBuffer in, String mark) {
      for (int i = in.position(), to = in.limit() - mark.length(), k; i <= to; i++) { for (k = 0; k < mark.length() && in.get(i + k) == mark.charAt(k); ) k++; if (k == mark.length()) return i - in.position(); }
      return -1;
    }
    private String take(ByteBuffer in, int n) { byte[] b = new byte[n]; in.get(b); return new String(b, StandardCharsets.ISO_8859_1); }

    private void answer() {
      String host = asked.head("host");
      if (asked.head("upgrade").equalsIgnoreCase("websocket") && asked.head("connection").toLowerCase(Locale.ROOT).contains("upgrade")) { upgrade(); return; }
      // Browsers give the graphics card to https pages only. Cloudflare tells how a visitor came; whoever came without https is sent there.
      if (o.trustProxy > 0 && !host.isEmpty() && PLAIN_HTTP.matcher(asked.head("cf-visitor")).find()) { reply(308, "This game needs https.\n", TEXT, "Location: https://" + host.replaceFirst(":\\d+$", "") + asked.target + "\r\n"); return; }
      boolean get = asked.method.equals("GET") || asked.method.equals("HEAD");
      if (asked.path.equals("/health")) { reply(200, "{\"ok\":true,\"seconds\":" + Math.round((Loop.now() - begun) / 1000) + ",\"rooms\":" + rooms.rooms() + ",\"players\":" + rooms.players() + "}", JSON, ""); return; }
      if (asked.path.equals("/times")) {
        if (get) { reply(200, times.list(asked.query("me")), JSON, ANYWHERE); return; }
        if (!asked.method.equals("POST")) { reply(405, "{\"error\":\"GET or POST\"}", JSON, ANYWHERE); return; }
        if (!times.allowed(addressOf(asked, peer))) { reply(429, "{\"error\":\"Too many times at once\"}", JSON, ANYWHERE); return; }
        chunks = asked.heads.containsKey("transfer-encoding"); more = chunks ? -1 : asked.heads.containsKey("content-length") ? Long.parseLong(asked.head("content-length")) : 0; body = new ByteArrayOutputStream();
        if (asked.head("expect").equalsIgnoreCase("100-continue")) wire.send(ByteBuffer.wrap("HTTP/1.1 100 Continue\r\n\r\n".getBytes(StandardCharsets.US_ASCII)));
        if (more == 0 && !chunks) time();
        return;
      }
      if (!get) { reply(405, "Only GET here.\n", TEXT, "Allow: GET, HEAD\r\n"); return; }
      // A game served from somewhere else may use the rooms here, so it may read the list as well.
      if (asked.path.equals("/rooms")) { reply(200, rooms.list(), JSON, ANYWHERE); return; }
      serve();
    }

    /** Takes in what a request brings along. False when more has to come first. */
    private boolean collect(ByteBuffer in) {
      if (more < 0) {
        int end = line(in, "\r\n"); if (end < 0) { if (in.remaining() > 100) refuse(400, "Bad request.\n"); return false; }
        String size = take(in, end); take(in, 2); if (size.isEmpty()) return true;                                          // the end of the chunk before
        int cut = size.indexOf(';'); try { more = Long.parseLong((cut < 0 ? size : size.substring(0, cut)).trim(), 16); } catch (NumberFormatException e) { more = -1; }
        if (more < 0) { refuse(400, "Bad request.\n"); return false; }
        if (more == 0) { asked.last = true; time(); }                                                                       // what may follow the last chunk is not waited for
        return true;
      }
      int n = (int) Math.min(more, in.remaining()); byte[] b = new byte[n]; in.get(b); body.write(b, 0, n); more -= n;
      if (body.size() + more > 4 * Times.BODY) { refuse(400, "{\"error\":\"Not a time\"}"); return false; }
      if (more == 0) { if (chunks) more = -1; else time(); }
      return true;
    }
    private void time() { asked.brings = false; String text = new String(body.toByteArray(), StandardCharsets.UTF_8); body = null; times.put(text, addressOf(asked, peer), (status, json) -> reply(status, json, JSON, ANYWHERE)); }

    private void upgrade() {
      String key = asked.head("sec-websocket-key"), version = asked.head("sec-websocket-version");
      if (!asked.path.equals("/ws")) { raw("HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n"); return; }
      Line.Ear rider = rooms.admit(addressOf(asked, peer)); if (rider == null) { raw("HTTP/1.1 429 Too Many Requests\r\nConnection: close\r\n\r\n"); return; }
      if (!asked.method.equals("GET")) { refuse(405, "Invalid HTTP method"); return; }
      if (!key.matches("[+/0-9A-Za-z]{22}==")) { refuse(400, "Missing or invalid Sec-WebSocket-Key header"); return; }
      if (!version.equals("13") && !version.equals("8")) { asked.last = true; reply(400, "Missing or invalid Sec-WebSocket-Version header", TEXT, "Sec-WebSocket-Version: 13, 8\r\n"); return; }
      visits.remove(this); Line line = new Line(wire, false, o.limits.message, new Line.Ear() {
        @Override public void heard(String text) { rider.heard(text); }
        @Override public void beat() { rider.beat(); }
        @Override public void closed(int code, String why) { gone(peer); rider.closed(code, why); }
      });
      wire.user = line; wire.send(ByteBuffer.wrap(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + Line.accept(key) + "\r\n\r\n").getBytes(StandardCharsets.US_ASCII)));
      rooms.connected(rider, line);
    }

    /* ---------- answering ---------- */

    private void raw(String text) { ending = true; since = Loop.now(); wire.send(ByteBuffer.wrap(text.getBytes(StandardCharsets.US_ASCII))); wire.end(); }
    /** Says why and hears no more. */
    private void refuse(int status, String text) { if (asked == null) asked = new Request(); asked.last = true; body = null; reply(status, text, TEXT, ""); }
    private void reply(int status, String text, String type, String more) {
      byte[] b = text.getBytes(StandardCharsets.UTF_8); busy = true;
      head(status, "Content-Type: " + type + "\r\nContent-Length: " + b.length + "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n" + more);
      if (!asked.method.equals("HEAD")) wire.send(ByteBuffer.wrap(b));
      done();
    }
    private void head(int status, String lines) {
      if (asked.brings) asked.last = true;                                                    // what it brings along was not read, so nobody knows where the next request begins
      String end = asked.last ? "Connection: close\r\n\r\n" : "Connection: keep-alive\r\nKeep-Alive: timeout=" + IDLE / 1000 + "\r\n\r\n";
      wire.send(ByteBuffer.wrap(("HTTP/1.1 " + status + " " + WORDS.get(status) + "\r\n" + lines + end).getBytes(StandardCharsets.ISO_8859_1)));
    }
    private void done() {
      busy = started = false; served = true; since = Loop.now(); shut();
      if (asked.last) { ending = true; wire.end(); }
      wire.resume();                                                                          // the next request, or the other end hanging up
    }

    /* ---------- the game ---------- */

    private void serve() {
      Request r = asked; String path = decode(r.path); busy = true;
      if (path == null || !path.startsWith("/")) { reply(400, "Bad address.\n", TEXT, ""); return; }
      String name = path.equals("/") ? "index.html" : path.substring(1), kind = name.substring(name.lastIndexOf('.') + 1).toLowerCase(Locale.ROOT); boolean shrinks = SHRINKS.contains(kind), small = shrinks && accepts(r.head("accept-encoding"));
      worker.execute(() -> {
        Entry e = null; byte[] data = null; InputStream in = null;
        try {
          e = proper(name) ? o.files.find(name) : null;
          if (e != null) { learn(e, small); data = small ? e.small : null; if (!known(r, e) && data == null && !r.method.equals("HEAD")) in = e.open(); }
        } catch (IOException | RuntimeException x) { x.printStackTrace(); e = null; }
        Entry found = e; byte[] ready = data; InputStream stream = in;
        loop.soon(() -> {
          if (wire.over()) { if (stream != null) { file = stream; shut(); } return; }
          if (found == null) { if (path.equals("/")) reply(503, "The game is not built yet. Run \"npm run build\", then reload.\n", TEXT, ""); else reply(404, "Not found.\n", TEXT, ""); return; }
          boolean fixed = FIXED.matcher(path).matches() || r.query("v").equals(found.tag.substring(3, 13));
          String keep = "Cache-Control: " + (fixed ? "public, max-age=31536000, immutable" : "no-cache") + "\r\n" + (shrinks ? "Vary: Accept-Encoding\r\n" : "");
          String lines = "Content-Type: " + typeOf(name) + "\r\nETag: " + found.tag + "\r\nX-Content-Type-Options: nosniff\r\n" + keep;
          if (known(r, found)) { head(304, lines); done(); return; }
          head(200, lines + "Content-Length: " + (ready != null ? ready.length : found.size) + "\r\n" + (ready != null ? "Content-Encoding: gzip\r\n" : ""));
          if (r.method.equals("HEAD")) done(); else if (ready != null) { wire.send(ByteBuffer.wrap(ready)); done(); } else { file = stream; left = found.size; pump(); }
        });
      });
    }
    /** Brings the next piece of a file, as soon as the one before is on its way. Whoever reads holds on to the file, and `shut` waits for that: Android gives the memory of a file out of the app
     *  back in the very moment it is closed, and if somebody on the other thread is still reading there, the whole app is gone. */
    private void pump() {
      if (file == null || reading || wire.waiting() > CHUNK || wire.over()) return;
      if (left == 0) { done(); return; }
      InputStream f = file; byte[] b = new byte[(int) Math.min(CHUNK, left)]; reading = true;
      worker.execute(() -> {
        int n = 0; synchronized (f) { try { for (int k; n < b.length && (k = f.read(b, n, b.length - n)) > 0; ) n += k; } catch (IOException | RuntimeException e) { n = -1; } }
        int got = n; loop.soon(() -> { reading = false; if (got < b.length) { wire.destroy(); return; } left -= got; wire.send(ByteBuffer.wrap(b)); pump(); });
      });
    }
  }

  /* ---------- files, the same rules as in server/static.mjs ---------- */

  private static final String TEXT = "text/plain; charset=utf-8", JSON = "application/json", ANYWHERE = "Access-Control-Allow-Origin: *\r\n";
  private static final Map<String, String> TYPES = new HashMap<>(); private static final Map<Integer, String> WORDS = new HashMap<>(); private static final HashSet<String> SHRINKS = new HashSet<>();
  static {
    String all = "html text/html; charset=utf-8|js text/javascript; charset=utf-8|mjs text/javascript; charset=utf-8|css text/css; charset=utf-8|txt text/plain; charset=utf-8|wgsl text/wgsl; charset=utf-8|json application/json|map application/json"
      + "|webmanifest application/manifest+json|xml application/xml|svg image/svg+xml|png image/png|jpg image/jpeg|jpeg image/jpeg|webp image/webp|avif image/avif|gif image/gif|ico image/x-icon|glb model/gltf-binary|gltf model/gltf+json"
      + "|bin application/octet-stream|wasm application/wasm|ktx2 image/ktx2|hdr image/vnd.radiance|woff2 font/woff2|woff font/woff|ttf font/ttf|mp3 audio/mpeg|ogg audio/ogg|opus audio/ogg|m4a audio/mp4|wav audio/wav|webm video/webm|mp4 video/mp4";
    for (String t : all.split("\\|")) TYPES.put(t.substring(0, t.indexOf(' ')), t.substring(t.indexOf(' ') + 1));
    for (String t : "html js mjs css txt wgsl json map webmanifest xml svg ico glb gltf bin wasm hdr ttf wav".split(" ")) SHRINKS.add(t);
    String words = "200 OK|304 Not Modified|308 Permanent Redirect|400 Bad Request|404 Not Found|405 Method Not Allowed|429 Too Many Requests|431 Request Header Fields Too Large|500 Internal Server Error|503 Service Unavailable";
    for (String t : words.split("\\|")) WORDS.put(Integer.parseInt(t.substring(0, 3)), t.substring(4));
  }
  /** What a browser is told a file is. */
  static String typeOf(String name) { String t = TYPES.get(name.substring(name.lastIndexOf('.') + 1).toLowerCase(Locale.ROOT)); return t == null ? "application/octet-stream" : t; }
  /** The build writes its scripts and styles as app/name-<8 characters of hash>.ext, so these may be kept for good. */
  private static final Pattern FIXED = Pattern.compile("/app/[^/]+-[\\w-]{8}\\.\\w+");
  /** A plain name inside the folder of the game: nothing hidden, no way up, no odd signs. */
  static boolean proper(String name) {
    for (String part : name.split("/", -1)) if (part.isEmpty() || part.charAt(0) == '.') return false;
    for (int i = 0; i < name.length(); i++) if (name.charAt(i) < ' ' || name.charAt(i) == '\\') return false;
    return true;
  }
  private static boolean accepts(String header) {
    for (String part : header.toLowerCase(Locale.ROOT).split(",")) { String[] p = part.split(";"); if (p.length > 0 && p[0].trim().equals("gzip")) return p.length < 2 || !p[1].trim().matches("q=0(\\.0*)?"); }
    return false;
  }
  private static boolean known(Request r, Entry e) { for (String t : r.head("if-none-match").split(",")) { t = t.trim(); if (t.equals("*") || (!t.isEmpty() && t.replaceFirst("^W/", "").equals(e.tag.substring(2)))) return true; } return false; }

  private static final long MEMORY = 24 << 20; private long used;                         // bytes of compressed copies that are kept
  /** Finds out once what a file contains, and how small it gets. */
  private void learn(Entry e, boolean shrink) throws IOException {
    synchronized (e) {
      boolean pack = shrink && !e.tried && e.size >= 512; if (e.tag != null && !pack) return;
      MessageDigest hash; try { hash = MessageDigest.getInstance("SHA-256"); } catch (java.security.NoSuchAlgorithmException x) { throw new IOException(x); }
      ByteArrayOutputStream small = new ByteArrayOutputStream(); OutputStream nowhere = new OutputStream() { @Override public void write(int b) { } @Override public void write(byte[] b, int at, int n) { } };
      OutputStream to = pack ? new GZIPOutputStream(small, 8192) : nowhere;
      try (InputStream in = e.open(); DigestOutputStream out = new DigestOutputStream(to, hash)) { byte[] b = new byte[CHUNK]; for (int n; (n = in.read(b)) > 0; ) out.write(b, 0, n); }
      e.tag = "W/\"" + Base64.getUrlEncoder().withoutPadding().encodeToString(hash.digest()).substring(0, 22) + "\"";
      if (!pack) return;
      e.tried = true; synchronized (this) { if (small.size() <= e.size * 0.92 && used + small.size() <= MEMORY) { used += small.size(); e.small = small.toByteArray(); } }
    }
  }
}
