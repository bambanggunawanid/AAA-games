package id.bambanggunawan.duskline;

import android.app.Activity;
import android.net.ConnectivityManager;
import android.net.LinkAddress;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.net.RouteInfo;
import android.net.nsd.NsdManager;
import android.net.wifi.WifiManager;
import android.os.Handler;
import android.webkit.JavascriptInterface;
import android.webkit.WebMessagePort;
import android.webkit.WebView;
import java.io.BufferedReader;
import java.io.File;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.net.BindException;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;

/** The app's rooms on a computer, for the tests: the parts that know nothing of Android, and Nearby.java in an Android made of cardboard, see android.txt. Every line that comes in is one JSON object with `do` and
 *  `id`, and so is every line that goes out; serve.ts is the other end. */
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
  /** A whole phone: Nearby.java as it is, in the Android made of cardboard. It has the addresses it is told, or those of this computer. */
  static final class Home {
    final int id; volatile List<String> told; Activity activity; Nearby nearby; WebView web; volatile WebMessagePort page;
    Home(int id, List<String> told) {
      this.id = id; this.told = told;
      onMain(() -> { activity = new Activity(); nearby = new Nearby(activity) { @Override public List<String> addresses() { List<String> t = Home.this.told; return t == null ? super.addresses() : t; } }; load(); });
    }
    /** A page in a new web view, which asks for the way out as src/net/native-socket.ts does. */
    void load() { web = new WebView(); web.page = m -> { page = m.getPorts()[0]; page.page = t -> say("{\"id\":" + id + ",\"events\":" + t + "}"); say("{\"id\":" + id + ",\"hello\":" + Json.text(m.getData()) + "}"); }; nearby.attach(web); }
    void open() throws ReflectiveOperationException {
      Object door = web.doors.get("DusklineNearby"); Method m = door.getClass().getMethod("open"); m.setAccessible(true); if (m.getAnnotation(JavascriptInterface.class) == null) throw new IllegalStateException("not for pages"); m.invoke(door);
    }
    /** The network it is in now: of which kind, over which of its interfaces, at which address, behind whom. */
    void in(Map<String, Object> m) throws IOException {
      ConnectivityManager net = activity.getSystemService(ConnectivityManager.class); if (m == null) { net.set(); return; }
      Network n = new Network(Boolean.TRUE.equals(m.get("mobile")) ? NetworkCapabilities.TRANSPORT_CELLULAR : NetworkCapabilities.TRANSPORT_WIFI); n.properties.name = Json.string(m.get("name"));
      String at = Json.string(m.get("at")), behind = Json.string(m.get("behind")); if (at != null) n.properties.addresses.add(new LinkAddress(InetAddress.getByName(at), 24));
      if (behind != null) n.properties.routes.add(new RouteInfo(InetAddress.getByName(behind))); net.set(n);
    }
    String how() {
      int threads = 0; for (Thread t : Thread.getAllStackTraces().keySet()) if (t.getName().startsWith("duskline")) threads++; WifiManager w = activity.getSystemService(WifiManager.class);
      LinkedHashMap<String, Object> o = new LinkedHashMap<>(); o.put("open", activity.getSystemService(NsdManager.class).open()); o.put("ears", w.ears.isHeld()); o.put("pace", w.pace.isHeld()); o.put("awake", web.awake);
      o.put("watching", activity.getSystemService(ConnectivityManager.class).watching()); o.put("threads", threads); return Json.text(o);
    }
  }
  private static void onMain(Runnable r) { CountDownLatch done = new CountDownLatch(1); new Handler(null).post(() -> { r.run(); done.countDown(); }); try { done.await(); } catch (InterruptedException e) { throw new IllegalStateException(e); } }
  /** Reads the two numbers of a server for so many ms without a pause. Rooms without riders and riders without a room are the halves of different moments. */
  private static void pairs(int id, RoomServer s, double ms) {
    new Thread(() -> {
      int changes = 0, torn = 0; int[] was = {0, 0}; for (double end = Loop.now() + ms; Loop.now() < end; ) { int[] n = s.stats(); if (n[0] == was[0] && n[1] == was[1]) continue; was = n; changes++; if ((n[0] == 0) != (n[1] == 0)) torn++; }
      say("{\"id\":" + id + ",\"changes\":" + changes + ",\"torn\":" + torn + "}");
    }).start();
  }
  /** The addresses of this computer that only mean something in its own network. It answers under them itself, also while the interface they belong to is down. */
  private static List<Object> places() throws IOException {
    ArrayList<Object> all = new ArrayList<>();
    for (NetworkInterface i : Collections.list(NetworkInterface.getNetworkInterfaces())) for (InetAddress a : Collections.list(i.getInetAddresses())) if (a instanceof Inet4Address && a.isSiteLocalAddress()) all.add(a.getHostAddress());
    return all;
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
    HashMap<Integer, RoomServer> servers = new HashMap<>(); HashMap<Integer, Bridge> bridges = new HashMap<>(); HashMap<Integer, Dummy> dummies = new HashMap<>(); HashMap<Integer, Home> homes = new HashMap<>();
    BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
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
      int id = (int) Json.num(m.get("id")); Bridge bridge = bridges.get(id); Home home = homes.get(id);             // gone once it was stopped, and a page may still have been talking to it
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
        case "found": if (bridge != null) bridge.found(strings(m.get("names")), m.get("gateway") == null ? "" : Json.string(m.get("gateway"))); break;
        case "stop": if (bridges.remove(id) != null) bridge.stop(() -> say("{\"id\":" + id + ",\"stopped\":true}")); break;
        case "json": { String text; try { text = Json.text(Json.parse(Json.string(m.get("text")))); } catch (Json.Bad e) { text = null; } say("{\"id\":" + id + ",\"text\":" + Json.text(text) + "}"); break; }
        case "places": say("{\"id\":" + id + ",\"places\":" + Json.text(places()) + "}"); break;
        case "home": homes.put(id, new Home(id, m.get("addresses") == null ? null : strings(m.get("addresses")))); homes.get(id).open(); break;
        case "home hears": home.page.say(Json.string(m.get("text"))); break;
        case "home loads": onMain(home::load); home.open(); break;
        case "home has": home.told = strings(m.get("addresses")); break;
        case "home in": home.in(Json.map(m.get("net"))); break;
        case "home pauses": onMain(home.nearby::onPause); break;
        case "home resumes": onMain(home.nearby::onResume); break;
        case "home ends": onMain(home.nearby::onDestroy); break;
        case "how": onMain(() -> { }); say("{\"id\":" + id + ",\"how\":" + home.how() + "}"); break;
        case "air": for (String n : strings(m.get("come"))) NsdManager.come(n); for (String n : strings(m.get("go"))) NsdManager.go(n); if (m.get("busy") != null) NsdManager.busy = (int) Json.num(m.get("busy"));
          say("{\"id\":" + id + ",\"air\":" + Json.text(NsdManager.air()) + "}"); break;
        default: say("{\"id\":" + id + ",\"error\":\"unknown\"}");
      }
    }
    System.exit(0);
  }
}
