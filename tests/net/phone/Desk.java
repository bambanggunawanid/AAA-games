package id.bambanggunawan.duskline;

import java.io.BufferedReader;
import java.io.File;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.lang.reflect.Field;
import java.net.BindException;
import java.net.InetAddress;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** The parts of the app that know nothing of Android, on a computer and for the tests. Every line that comes in is one JSON object with `do` and `id`, and so is every line that goes out; serve.ts is the other end. */
public final class Desk {
  private static PrintStream out;
  static synchronized void say(String line) { out.println(line); out.flush(); }

  /** A file as Android hands it out of the app: closed is closed, also under the hands of somebody who is still reading. Its memory is gone then, and on a phone the whole app with it; here it is this program. */
  private static final class Glass extends FilterInputStream {
    private final int slow; private volatile boolean busy; Glass(InputStream in, int slow) { super(in); this.slow = slow; }
    @Override public int read(byte[] b, int at, int n) throws IOException { busy = true; try { if (slow > 0) Thread.sleep(slow); return in.read(b, at, n); } catch (InterruptedException e) { return -1; } finally { busy = false; } }
    @Override public void close() throws IOException { if (busy) { new IllegalStateException("A file was closed while somebody read it. On a phone that is the end of the app.").printStackTrace(); Runtime.getRuntime().halt(139); } in.close(); }
  }
  /** A folder in place of the files in the app. Links are not followed, they could lead outside. `slow`: ms for each piece of a file, after the first look at it. */
  static final class Folder implements RoomServer.Files {
    private final class Known extends RoomServer.Entry {
      final Path path; final Object stamp; private volatile boolean seen; Known(Path path, BasicFileAttributes a) { super(a.size()); this.path = path; stamp = a.lastModifiedTime(); }
      @Override protected InputStream open() throws IOException { Glass g = new Glass(Files.newInputStream(path), seen ? slow : 0); seen = true; return g; }
    }
    private final Path root; private final int slow; private final ConcurrentHashMap<String, Known> known = new ConcurrentHashMap<>();
    Folder(String root, int slow) { this.root = Paths.get(root); this.slow = slow; }
    @Override public RoomServer.Entry find(String name) throws IOException {
      Path p = root; for (String part : name.split("/")) { p = p.resolve(part); if (Files.isSymbolicLink(p)) return null; }
      if (!Files.isRegularFile(p, LinkOption.NOFOLLOW_LINKS)) return null;
      BasicFileAttributes a = Files.readAttributes(p, BasicFileAttributes.class); Known k = known.get(name);
      if (k == null || k.size != a.size() || !k.stamp.equals(a.lastModifiedTime())) known.put(name, k = new Known(p, a));
      return k;
    }
  }

  /** A phone that has the addresses it is told to have. What it is asked to do goes out as `wish`. */
  static final class Dummy implements Bridge.Phone {
    final int id; volatile List<String> addresses = new ArrayList<>(); Dummy(int id) { this.id = id; }
    private void wish(Object... what) { say("{\"id\":" + id + ",\"wish\":" + Json.text(new ArrayList<>(Arrays.asList(what))) + "}"); }
    @Override public List<String> addresses() { return addresses; }
    @Override public void announce(String name, int port) { wish("announce", name, port); }
    @Override public void look(boolean on) { wish("look", on); }
    @Override public void route(SocketChannel c, InetAddress to) { wish("route", to.getHostAddress()); }
    @Override public void busy(boolean on) { wish("busy", on); }
  }
  /** Reads the two numbers of a server for so many ms without a pause. Rooms without riders and riders without a room are the halves of different moments. */
  private static void pairs(int id, RoomServer s, double ms) {
    new Thread(() -> {
      int changes = 0, torn = 0; int[] was = {0, 0}; for (double end = Loop.now() + ms; Loop.now() < end; ) { int[] n = s.stats(); if (n[0] == was[0] && n[1] == was[1]) continue; was = n; changes++; if ((n[0] == 0) != (n[1] == 0)) torn++; }
      say("{\"id\":" + id + ",\"changes\":" + changes + ",\"torn\":" + torn + "}");
    }).start();
  }
  private static List<String> strings(Object o) { ArrayList<String> out = new ArrayList<>(); if (o instanceof List) for (Object x : Json.list(o)) out.add(Json.string(x)); return out; }

  private static RoomServer.Options options(Map<String, Object> m) throws ReflectiveOperationException {
    RoomServer.Options o = new RoomServer.Options(); String host = Json.string(m.get("host")), dist = Json.string(m.get("dist")), data = Json.string(m.get("data"));
    o.port = (int) Json.num(m.get("port")); o.host = host; if (m.get("trustProxy") != null) o.trustProxy = (int) Json.num(m.get("trustProxy"));
    if (dist != null) o.files = new Folder(dist, (int) Json.num(m.get("slow"))); if (data != null && !data.isEmpty()) o.data = new File(data);
    if (m.get("limits") != null) for (Map.Entry<String, Object> e : Json.map(m.get("limits")).entrySet()) {
      Field f = Rooms.Limits.class.getDeclaredField(e.getKey()); double v = Json.num(e.getValue());
      if (f.getType() == int.class) f.setInt(o.limits, (int) v); else if (f.getType() == long.class) f.setLong(o.limits, (long) v); else f.setDouble(o.limits, v);
    }
    return o;
  }

  public static void main(String[] args) throws Exception {
    out = new PrintStream(System.out, false, "UTF-8"); System.setOut(System.err);
    HashMap<Integer, RoomServer> servers = new HashMap<>(); HashMap<Integer, Bridge> bridges = new HashMap<>(); HashMap<Integer, Dummy> dummies = new HashMap<>(); BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
    Thread watch = new Thread(() -> {
      HashMap<Integer, String> told = new HashMap<>();
      for (;;) {
        synchronized (servers) { for (Map.Entry<Integer, RoomServer> e : servers.entrySet()) { int[] n = e.getValue().stats(); String now = n[0] + ",\"players\":" + n[1];
          if (!now.equals(told.put(e.getKey(), now))) say("{\"id\":" + e.getKey() + ",\"rooms\":" + now + "}"); } }
        try { Thread.sleep(2); } catch (InterruptedException e) { return; }
      }
    }); watch.setDaemon(true); watch.start();
    for (String line; (line = in.readLine()) != null; ) {
      Map<String, Object> m = Json.object(line); if (m == null) { say("{\"id\":0,\"error\":\"not understood\"}"); continue; }
      int id = (int) Json.num(m.get("id")); Bridge bridge = bridges.get(id);              // gone once it was stopped, and a page may still have been talking to it
      switch (String.valueOf(m.get("do"))) {
        case "start": try { RoomServer s = new RoomServer(options(m));
          synchronized (servers) { servers.put(id, s); } say("{\"id\":" + id + ",\"port\":" + s.port() + "}"); } catch (BindException e) { say("{\"id\":" + id + ",\"error\":\"EADDRINUSE\"}"); } break;
        case "pairs": { RoomServer s = null; for (RoomServer x : servers.values()) if (x.port() == (int) Json.num(m.get("port"))) s = x; pairs(id, s, Json.num(m.get("ms"))); break; }
        case "close": { RoomServer s; synchronized (servers) { s = servers.remove(id); } if (s == null) say("{\"id\":" + id + ",\"closed\":true}"); else s.close(() -> say("{\"id\":" + id + ",\"closed\":true}")); break; }
        case "bridge": { Dummy d = new Dummy(id); d.addresses = strings(m.get("addresses")); dummies.put(id, d); String dist = Json.string(m.get("dist")), data = Json.string(m.get("data"));
          RoomServer.Files files = dist == null ? name -> null : new Folder(dist, 0); File kept = data == null ? null : new File(data);
          // The other phones of the tests are other ports of this computer. An app never connects to those, unless it is asked to be strict here too.
          boolean strict = Boolean.TRUE.equals(m.get("strict")); bridges.put(id, new Bridge(d, files, kept) { @Override boolean near(InetAddress a) { return (!strict && a.isLoopbackAddress()) || super.near(a); } }); break;
        }
        case "begin": if (bridge != null) bridge.begin(events -> say("{\"id\":" + id + ",\"events\":" + events + "}")); break;
        case "hear": if (bridge != null) bridge.hear(Json.string(m.get("text"))); break;
        case "addresses": dummies.get(id).addresses = strings(m.get("addresses")); if (bridge != null) bridge.changed(); break;
        case "found": { ArrayList<Bridge.Found> all = new ArrayList<>(); for (Object o : Json.list(m.get("found"))) all.add(new Bridge.Found(Json.string(Json.map(o).get("name")), Json.string(Json.map(o).get("at"))));
          if (bridge != null) bridge.found(all); break; }
        case "stop": if (bridges.remove(id) != null) bridge.stop(() -> say("{\"id\":" + id + ",\"stopped\":true}")); break;
        case "json": { String text; try { text = Json.text(Json.parse(Json.string(m.get("text")))); } catch (Json.Bad e) { text = null; } say("{\"id\":" + id + ",\"text\":" + Json.text(text) + "}"); break; }
        default: say("{\"id\":" + id + ",\"error\":\"unknown\"}");
      }
    }
    System.exit(0);
  }
}
