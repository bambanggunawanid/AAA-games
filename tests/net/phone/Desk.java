package id.bambanggunawan.duskline;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.lang.reflect.Field;
import java.net.BindException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** The parts of the app that know nothing of Android, on a computer and for the tests. Every line that comes in is one JSON object with `do` and `id`, and so is every line that goes out; serve.ts is the other end. */
public final class Desk {
  private static PrintStream out;
  static synchronized void say(String line) { out.println(line); out.flush(); }

  /** A folder in place of the files in the app. Links are not followed, they could lead outside. */
  static final class Folder implements RoomServer.Files {
    private static final class Known extends RoomServer.Entry {
      final Path path; final Object stamp; Known(Path path, BasicFileAttributes a) { super(a.size()); this.path = path; stamp = a.lastModifiedTime(); }
      @Override protected InputStream open() throws IOException { return Files.newInputStream(path); }
    }
    private final Path root; private final ConcurrentHashMap<String, Known> known = new ConcurrentHashMap<>();
    Folder(String root) { this.root = Paths.get(root); }
    @Override public RoomServer.Entry find(String name) throws IOException {
      Path p = root; for (String part : name.split("/")) { p = p.resolve(part); if (Files.isSymbolicLink(p)) return null; }
      if (!Files.isRegularFile(p, LinkOption.NOFOLLOW_LINKS)) return null;
      BasicFileAttributes a = Files.readAttributes(p, BasicFileAttributes.class); Known k = known.get(name);
      if (k == null || k.size != a.size() || !k.stamp.equals(a.lastModifiedTime())) known.put(name, k = new Known(p, a));
      return k;
    }
  }

  private static RoomServer.Options options(Map<String, Object> m) throws ReflectiveOperationException {
    RoomServer.Options o = new RoomServer.Options(); String host = Json.string(m.get("host")), dist = Json.string(m.get("dist")), data = Json.string(m.get("data"));
    o.port = (int) Json.num(m.get("port")); o.host = host; if (m.get("trustProxy") != null) o.trustProxy = (int) Json.num(m.get("trustProxy"));
    if (dist != null) o.files = new Folder(dist); if (data != null && !data.isEmpty()) o.data = new File(data);
    if (m.get("limits") != null) for (Map.Entry<String, Object> e : Json.map(m.get("limits")).entrySet()) {
      Field f = Rooms.Limits.class.getDeclaredField(e.getKey()); double v = Json.num(e.getValue());
      if (f.getType() == int.class) f.setInt(o.limits, (int) v); else if (f.getType() == long.class) f.setLong(o.limits, (long) v); else f.setDouble(o.limits, v);
    }
    return o;
  }

  public static void main(String[] args) throws Exception {
    out = new PrintStream(System.out, false, "UTF-8"); System.setOut(System.err);
    HashMap<Integer, RoomServer> servers = new HashMap<>(); BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
    Thread watch = new Thread(() -> {
      HashMap<Integer, String> told = new HashMap<>();
      for (;;) {
        synchronized (servers) { for (Map.Entry<Integer, RoomServer> e : servers.entrySet()) { String now = e.getValue().rooms() + ",\"players\":" + e.getValue().players(); if (!now.equals(told.put(e.getKey(), now))) say("{\"id\":" + e.getKey() + ",\"rooms\":" + now + "}"); } }
        try { Thread.sleep(2); } catch (InterruptedException e) { return; }
      }
    }); watch.setDaemon(true); watch.start();
    for (String line; (line = in.readLine()) != null; ) {
      Map<String, Object> m = Json.object(line); if (m == null) { say("{\"id\":0,\"error\":\"not understood\"}"); continue; }
      int id = (int) Json.num(m.get("id"));
      switch (String.valueOf(m.get("do"))) {
        case "start": try { RoomServer s = new RoomServer(options(m)); synchronized (servers) { servers.put(id, s); } say("{\"id\":" + id + ",\"port\":" + s.port() + "}"); } catch (BindException e) { say("{\"id\":" + id + ",\"error\":\"EADDRINUSE\"}"); } break;
        case "close": { RoomServer s; synchronized (servers) { s = servers.remove(id); } if (s == null) say("{\"id\":" + id + ",\"closed\":true}"); else s.close(() -> say("{\"id\":" + id + ",\"closed\":true}")); break; }
        case "json": { String text; try { text = Json.text(Json.parse(Json.string(m.get("text")))); } catch (Json.Bad e) { text = null; } say("{\"id\":" + id + ",\"text\":" + Json.text(text) + "}"); break; }
        default: say("{\"id\":" + id + ",\"error\":\"unknown\"}");
      }
    }
    System.exit(0);
  }
}
