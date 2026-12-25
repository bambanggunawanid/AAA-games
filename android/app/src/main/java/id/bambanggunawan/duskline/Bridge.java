package id.bambanggunawan.duskline;

import java.io.File;
import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** What the page may ask of the phone, and what it is told. The page came over https, and from there no browser lets it open the plain address of another phone. So the phone opens these lines, and
 *  passes on what is said, in order and both ways. It also runs the server on this phone. Nothing in here knows Android: that is Nearby, and in the tests Desk.
 *  Everything travels as small JSON lists, src/net/native-socket.ts is the other end. From the page, one at a time:
 *    ["open", id, url]  ["send", id, text]  ["close", id, code]       a WebSocket line to a server in the same network
 *    ["ask", id, method, url, body]                                   one short question to such a server
 *    ["host", name]  ["leave"]                                        a server on this phone; after "leave" it ends once nobody is in it any more, and nobody loads the game from it
 *    ["look", on]  ["state"]                                          look for other phones; tell how things are
 *    ["seen", n]                                                      everything up to mark n has been read
 *  To the page, as many at once as there are:
 *    ["open", id]  ["text", id, text]  ["slow", id, bytes]  ["close", id, code, why]       slow: so much still waits to leave
 *    ["said", id, status, body]  ["mark", n]  ["state", {port, addresses, found: [{name, at}], problem}]                                                                   */
class Bridge {
  /** What only Android can do. Called on the bridge's own thread. */
  interface Phone {
    /** Under which addresses others on the same Wi-Fi or hotspot reach this phone, the best first. */
    List<String> addresses();
    /** Lets the others hear this name, for the server on this port and in place of the name before. Port 0: there is none any more. */
    void announce(String name, int port);
    /** Listens for such names of others until told otherwise. They go to `found`. */
    void look(boolean on);
    /** Sends a connection over the network in which this address lies. That need not be the one Android prefers: a hotspot without internet is not. */
    void route(SocketChannel c, InetAddress to) throws IOException;
    /** Somebody rides over the Wi-Fi right now, so it should be quick. */
    void busy(boolean on);
    /** One sentence for the player about what stands in the way of all this, or "". */
    default String obstacle() { return ""; }
  }
  /** Takes what the page is to hear. Called on the bridge's own thread. */
  interface Page { void hear(String events); }

  static final int PORT = 8787;
  private static final int LINES = 8, QUESTIONS = 16, LONGEST = 1 << 20, ANSWER = 1 << 18, PATIENCE = 4000;      // at once; bytes of one message and of one answer; ms for an answer or a goodbye
  private static final int LINGER = 120_000;                                                                    // ms the server here outlives its last rider while somebody still loads the game from it
  private static final int MARK = 1 << 18, UNREAD = 8;                                                          // letters between two marks, and marks the page may be behind before nobody listens any more
  private static final int LOOK = 3;                                                                            // s between two looks at the own addresses while there is a server here
  private static final String NUMBER = "\\d{1,3}(?:\\.\\d{1,3}){3}";
  private static final Pattern URL = Pattern.compile("(ws|http)://(" + NUMBER + "|\\[[0-9A-Fa-f:.]{2,45}(?:%[\\w.-]{1,20})?\\])(?::(\\d{1,5}))?(/[\\w./?=&%+~-]{0,300})?");
  private static final Pattern SIGN = Pattern.compile("(" + NUMBER + "(?:," + NUMBER + ")*):(\\d{1,5})(?: (.*))?", Pattern.DOTALL);

  private final Phone phone; private final RoomServer.Files files; private final File data; private final Loop loop;
  private Page page = events -> { }; private final HashMap<Integer, Talk> talks = new HashMap<>(); private final HashMap<Integer, Question> questions = new HashMap<>();
  private RoomServer server; private boolean leaving, busy, watching, over; private int seconds; private String problem = "";
  private volatile List<String> here = Collections.emptyList(); private String name = "", said = "", gateway = ""; private Collection<String> names = Collections.emptyList();      // here: the own addresses
  private final StringBuilder batch = new StringBuilder(); private long since; private int marks, seen; private boolean held;

  Bridge(Phone phone, RoomServer.Files files, File data) throws IOException { this.phone = phone; this.files = files; this.data = data; loop = new Loop("duskline-page"); }

  /* ---------- from any thread ---------- */

  /** A page has begun. Whatever an earlier one had open ends now, as if its window had been closed. */
  void begin(Page p) {
    loop.soon(() -> {
      forget(); questions.clear();
      page = p; batch.setLength(0); since = marks = seen = 0; held = false; leaving = true; phone.look(false); tellState();
    });
  }
  void hear(String text) { loop.soon(() -> { if (!over) try { obey(Json.list(Json.parse(text))); } catch (Json.Bad | RuntimeException e) { System.err.println("Not understood: " + (text.length() > 100 ? text.substring(0, 100) : text)); } }); }
  /** All the names that other phones give themselves at the moment, and the address of the phone whose hotspot this one is on, or "". */
  void found(Collection<String> all, String hotspot) { loop.soon(() -> { names = all; gateway = hotspot; tellState(); }); }
  /** Something about the network has changed. */
  void changed() { loop.soon(this::tellState); }
  /** Says goodbye to everybody. `then` runs when that is done. */
  void stop(Runnable then) {
    loop.soon(() -> {
      if (over) return; over = true; page = events -> { }; forget();
      Runnable end = () -> loop.after(200, () -> { loop.stop(); if (then != null) then.run(); });
      phone.look(false); phone.busy(false); if (server == null) end.run(); else { RoomServer s = server; server = null; announce(); s.close(() -> loop.soon(end)); }
    });
  }

  /** The page is gone: that is what a browser tells the other end when a window is closed. */
  private void forget() { for (Talk t : talks.values()) { t.gone = true; t.leave(1001); } talks.clear(); }

  /* ---------- what the page wants ---------- */

  private void obey(List<Object> m) {
    if (m == null || m.isEmpty()) return;
    String what = Json.string(m.get(0)), text = m.size() > 2 ? Json.string(m.get(2)) : null; Object first = m.size() > 1 ? m.get(1) : null; int id = Json.whole(first) && Json.num(first) > 0 && Json.num(first) < 1e9 ? (int) Json.num(first) : 0;
    Talk talk = talks.get(id);
    switch (what == null ? "" : what) {
      case "open": if (id > 0 && talk == null) { Target to = target("ws", text); if (to == null || talks.size() >= LINES) say("[\"close\"," + id + ",1006,\"\"]"); else new Talk(id, to); } break;
      case "send": if (talk != null && text != null) talk.send(text); break;
      case "close": if (talk != null) { double code = m.size() > 2 ? Json.num(m.get(2)) : 1005; talk.leave(code == 1000 || (code >= 3000 && code <= 4999) ? (int) code : 1005); } break;
      case "ask": if (id > 0 && !questions.containsKey(id)) ask(id, text, m.size() > 3 ? Json.string(m.get(3)) : null, m.size() > 4 ? Json.string(m.get(4)) : null); break;
      case "host": host(Json.string(first)); break;
      case "leave": leaving = true; break;
      case "look": phone.look(Boolean.TRUE.equals(first)); break;
      case "state": tellState(); break;
      case "seen": seen = Math.max(seen, Math.min(id, marks)); if (held && marks - seen < UNREAD) { held = false; for (Talk t : talks.values()) if (t.wire != null) t.wire.resume(); } break;
      default: System.err.println("Unknown wish: " + what);
    }
  }

  private void ask(int id, String method, String url, String body) {
    Target to = target("http", url); boolean known = "GET".equals(method) || "POST".equals(method);
    if (to == null || !known || questions.size() >= QUESTIONS) said(id, 0, ""); else new Question(id, to, method, body == null ? "" : body);
  }
  private void said(int id, int status, String body) { say("[\"said\"," + id + "," + status + "," + Json.text(body) + "]"); }

  /** Opens the server on this phone if there is none yet: on the usual port, or on one after it. */
  private void host(String name) {
    leaving = false; problem = ""; this.name = name == null || name.trim().isEmpty() ? "Duskline" : name.trim();
    if (server == null) {
      RoomServer.Options o = new RoomServer.Options(); o.files = files; o.data = data; o.home = a -> here.contains(a.getHostAddress()); IOException why = null;
      for (int i = 0; i <= 10 && server == null; i++) { o.port = i < 10 ? PORT + i : 0; try { server = new RoomServer(o); } catch (IOException e) { why = e; } }
      if (server == null) problem = "This phone could not open a room: " + (why == null ? "" : why.getMessage());
    }
    watch(); tellState();
  }
  /** Once a second for as long as there is anything: is anybody still in the rooms here, and has the Wi-Fi work to do? */
  private void watch() { if (!watching) { watching = true; loop.after(1000, this::pulse); } }
  private void pulse() {
    watching = false; if (over) return;
    int riders = server == null ? 0 : server.players(); boolean now = riders > 0 || !talks.isEmpty();
    if (now != busy) { busy = now; phone.busy(now); }
    if (server != null && leaving && riders == 0 && server.quiet() > LINGER) { RoomServer s = server; server = null; s.close(null); tellState(); }
    if (server != null && ++seconds % LOOK == 0) announce();
    if (server != null || now) watch();
  }

  /* ---------- names on the network ---------- */

  /** Tells the others where the server here is, and tells them again when that changes: somebody walks into another Wi-Fi, or switches on the hotspot, of which Android says nothing. */
  private void announce() {
    here = phone.addresses(); String now = server == null || here.isEmpty() ? "" : sign(here, server.port(), name);
    if (!now.equals(said)) { said = now; phone.announce(now, now.isEmpty() ? 0 : server.port()); }
  }
  /** "192.168.1.23:8787 Mira". A name is the one thing that Android passes on without being asked. For the address behind it one has to ask, and there it is easy to get stuck: when a phone has gone
   *  without a word nobody answers, up to Android 13 no other question is taken for as long as the app lives, later ones allow ten open ones, and old ones know only one address, perhaps a useless one.
   *  So the address stands in the name, and nothing has to be asked. */
  static String sign(List<String> at, int port, String name) {
    String s = String.join(",", at.subList(0, Math.min(3, at.size()))) + ":" + port + " " + name.replaceAll("[\\x00-\\x1f\\x7f]", " ");
    while (s.getBytes(StandardCharsets.UTF_8).length > 60) s = s.substring(0, s.offsetByCodePoints(s.length(), -1));                        // such names have 63 bytes at most, and may get a number behind them
    return s;
  }
  /** What another phone says of itself, as address and name. A phone with a hotspot on a Wi-Fi has two addresses: the one that looks most like an own one lies in the same network. */
  private void read(String sign, Map<String, String> into) {
    Matcher m = SIGN.matcher(sign); if (!m.matches()) return; int port = Integer.parseInt(m.group(2)), most = -1; String best = null; if (port < 1 || port > 65535) return;
    for (String at : m.group(1).split(",")) try {
      InetAddress a = address(at); if (here.contains(at) || !near(a)) continue;                                 // it is this phone itself, or nothing for us
      int like = 0; for (String own : here) like = Math.max(like, alike(a, address(own))); if (like > most) { most = like; best = at; }
    } catch (IOException e) { /* no address */ }
    if (best != null) into.putIfAbsent(best + ":" + port, m.group(3) == null ? "" : m.group(3));
  }
  /** With how many equal bits two addresses begin. */
  static int alike(InetAddress x, InetAddress y) {
    byte[] a = x.getAddress(), b = y.getAddress(); int n = 0; if (a.length != b.length) return 0;
    while (n < 8 * a.length && ((a[n >> 3] ^ b[n >> 3]) >> (7 - (n & 7)) & 1) == 0) n++; return n;
  }

  /* ---------- telling it ---------- */

  private void say(String event) {
    if (batch.length() == 0) loop.soon(() -> { if (batch.length() == 0) return; String all = batch.append(']').toString(); batch.setLength(0); page.hear(all); });
    batch.append(batch.length() == 0 ? "[" : ",").append(event); since += event.length();
    if (since > MARK) { since = 0; batch.append(",[\"mark\",").append(++marks).append(']'); if (marks - seen >= UNREAD && !held) { held = true; for (Talk t : talks.values()) if (t.wire != null) t.wire.pause(); } }
  }
  private void tellState() {
    announce(); LinkedHashMap<String, Object> s = new LinkedHashMap<>(); LinkedHashMap<String, String> all = new LinkedHashMap<>(); ArrayList<Object> others = new ArrayList<>();
    for (String n : names) read(n, all); if (!gateway.isEmpty()) all.putIfAbsent(gateway + ":" + PORT, "");
    for (Map.Entry<String, String> e : all.entrySet()) { LinkedHashMap<String, Object> o = new LinkedHashMap<>(); o.put("name", e.getValue()); o.put("at", e.getKey()); others.add(o); }
    s.put("port", server == null ? 0 : server.port()); s.put("addresses", new ArrayList<Object>(here)); s.put("found", others); s.put("problem", problem.isEmpty() ? phone.obstacle() : problem); say("[\"state\"," + Json.text(s) + "]");
  }

  /* ---------- lines to others ---------- */

  static final class Target { final InetAddress address; final int port; final String host, path; Target(InetAddress address, int port, String host, String path) { this.address = address; this.port = port; this.host = host; this.path = path; } }
  /** Where this leads, or null for everything but a number that belongs to the same network, or to the server on this phone. Nothing is looked up, so no name can lead elsewhere. */
  private Target target(String kind, String url) {
    Matcher u = url == null ? null : URL.matcher(url); if (u == null || !u.matches() || !u.group(1).equals(kind)) return null;
    String host = u.group(2); int port = u.group(3) == null ? 80 : Integer.parseInt(u.group(3)); if (port < 1 || port > 65535) return null;
    InetAddress a; try { a = address(host); } catch (IOException e) { return null; }
    boolean own = a.isLoopbackAddress() && server != null && port == server.port();
    return own || near(a) ? new Target(a, port, host + ":" + port, u.group(4) == null ? "/" : u.group(4)) : null;
  }
  private static InetAddress address(String host) throws IOException {
    if (host.charAt(0) == '[') return InetAddress.getByName(host.substring(1, host.length() - 1));       // has a colon in it, so it is a number and nobody is asked
    String[] parts = host.split("\\."); byte[] b = new byte[4]; for (int i = 0; i < 4; i++) { int n = Integer.parseInt(parts[i]); if (n > 255) throw new IOException("no address"); b[i] = (byte) n; }
    return InetAddress.getByAddress(b);
  }
  /** Whether a line may lead there. */
  boolean near(InetAddress a) { return Wire.near(a); }

  private Wire connect(Target to, Wire.User user) {
    SocketChannel c = null;
    try { c = SocketChannel.open(); if (!to.address.isLoopbackAddress()) phone.route(c, to.address); return Wire.open(loop, c, new InetSocketAddress(to.address, to.port), user); }
    catch (IOException | RuntimeException e) { if (c != null) try { c.close(); } catch (IOException x) { /* never open */ } loop.soon(user::closed); return null; }
  }
  /** The first lines of an answer once they are all there: the status in front, then each header with its name in small letters. null: not yet, or never, then the wire is gone. */
  private static String[] answer(ByteBuffer in, Wire wire) {
    for (int i = in.position(); i + 3 < in.limit(); i++) if (in.get(i) == '\r' && in.get(i + 1) == '\n' && in.get(i + 2) == '\r' && in.get(i + 3) == '\n') {
      byte[] b = new byte[i - in.position()]; in.get(b); in.position(i + 4); String[] lines = new String(b, StandardCharsets.ISO_8859_1).split("\r\n");
      if (!lines[0].matches("HTTP/1\\.[01] \\d{3}.*")) { wire.destroy(); return null; }
      lines[0] = lines[0].substring(9, 12); for (int k = 1, c; k < lines.length; k++) if ((c = lines[k].indexOf(':')) > 0) lines[k] = lines[k].substring(0, c).toLowerCase(Locale.ROOT) + lines[k].substring(c); return lines;
    }
    if (in.remaining() > 16384) wire.destroy(); return null;
  }

  /** One WebSocket of the page. */
  private final class Talk implements Wire.User, Line.Ear {
    final int id; final String key = Line.key(); Wire wire; private Line line; private long told; private boolean left, gone;      // left: the page has said goodbye; gone: it does not want to hear that it is over either
    Talk(int id, Target to) {
      this.id = id; talks.put(id, this); watch(); wire = connect(to, this); if (wire == null) return; if (held) wire.pause();
      wire.send(ByteBuffer.wrap(("GET " + to.path + " HTTP/1.1\r\nHost: " + to.host + "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: " + key + "\r\nSec-WebSocket-Version: 13\r\n\r\n").getBytes(StandardCharsets.US_ASCII)));
    }
    void send(String text) { if (line == null || left || text.length() > LONGEST) return; line.send(text); drained(); }
    /** Goodbye. On a dead network an answer to that can take minutes, so nobody waits long for one. */
    void leave(int code) { left = true; if (wire == null) return; if (line == null) { wire.destroy(); return; } line.close(code, ""); wire.resume(); loop.after(PATIENCE, line::terminate); }

    @Override public void data(ByteBuffer in) {
      String[] head = answer(in, wire); if (head == null) return; boolean right = head[0].equals("101");
      boolean agreed = false; for (String h : head) agreed |= h.startsWith("sec-websocket-accept:") && h.substring(21).trim().equals(Line.accept(key));
      if (!right || !agreed) { wire.destroy(); return; }
      wire.user = line = new Line(wire, true, LONGEST, this); say("[\"open\"," + id + "]");
    }
    @Override public void drained() { long now = line == null ? 0 : line.waiting(); if (now != told && !left) { told = now; say("[\"slow\"," + id + "," + now + "]"); } }
    @Override public void ended() { wire.end(); }
    /** Before there was a line at all: nobody there, or somebody else. */
    @Override public void closed() { closed(1006, ""); }
    @Override public void heard(String text) { if (left) return; if (text == null) line.close(1003, ""); else say("[\"text\"," + id + "," + Json.text(text) + "]"); }
    @Override public void beat() { /* the page has ways of its own to notice a dead line */ }
    @Override public void closed(int code, String why) { if (gone) return; talks.remove(id); say("[\"close\"," + id + "," + code + "," + Json.text(why) + "]"); }
  }

  /** One short question to a server, and its answer. Status 0: there was none. */
  private final class Question implements Wire.User {
    private final int id; private final Wire wire; private int status, length = -1; private byte[] body;
    Question(int id, Target to, String method, String say) {
      this.id = id; questions.put(id, this); byte[] b = say.getBytes(StandardCharsets.UTF_8); wire = connect(to, this); if (wire == null) return;
      boolean post = method.equals("POST"); String brings = post ? "Content-Type: application/json\r\nContent-Length: " + b.length + "\r\n" : "";
      wire.send(ByteBuffer.wrap((method + " " + to.path + " HTTP/1.1\r\nHost: " + to.host + "\r\nConnection: close\r\n" + brings + "\r\n").getBytes(StandardCharsets.US_ASCII)));
      if (post) wire.send(ByteBuffer.wrap(b)); loop.after(PATIENCE, wire::destroy);
    }
    @Override public void data(ByteBuffer in) {
      if (status == 0) {
        String[] head = answer(in, wire); if (head == null) return;
        for (String h : head) if (h.matches("content-length: *\\d{1,7}")) length = Integer.parseInt(h.substring(15).trim());
        if (length < 0 || length > ANSWER) { wire.destroy(); return; } status = Integer.parseInt(head[0]);
      }
      if (in.remaining() < length) return;
      body = new byte[length]; in.get(body); in.position(in.limit()); wire.destroy();
    }
    @Override public void drained() { }
    @Override public void ended() { wire.end(); }
    @Override public void closed() {
      if (questions.get(id) != this) return;                                                         // of a page that is no more
      questions.remove(id); if (body == null) said(id, 0, ""); else said(id, status, new String(body, StandardCharsets.UTF_8));
    }
  }
}
