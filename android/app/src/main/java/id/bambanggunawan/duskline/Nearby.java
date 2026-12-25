package id.bambanggunawan.duskline;

import android.app.Activity;
import android.content.Context;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.net.ConnectivityManager;
import android.net.LinkAddress;
import android.net.LinkProperties;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.net.NetworkRequest;
import android.net.RouteInfo;
import android.net.Uri;
import android.net.nsd.NsdManager;
import android.net.nsd.NsdServiceInfo;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.webkit.JavascriptInterface;
import android.webkit.WebMessage;
import android.webkit.WebMessagePort;
import android.webkit.WebView;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.net.SocketException;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;

/** Riding together on the same Wi-Fi or on a phone's hotspot, without any server: one phone opens a room, the others find it. This is the part that knows Android; what is said on the lines is
 *  the business of Bridge, and the rooms that of RoomServer.
 *
 *  Plugging it in: `new Nearby(activity)`, then `attach(web)` before the game is loaded, again for every new web view, and `pause`, `resume` and `stop` with the activity.
 *  In the manifest: INTERNET, ACCESS_NETWORK_STATE, ACCESS_WIFI_STATE, CHANGE_WIFI_MULTICAST_STATE, and WAKE_LOCK, without which the Wi-Fi naps between two messages. No clear text traffic has to
 *  be allowed for this: these lines are plain sockets, the web view itself never opens an address without https.
 *  All state in here belongs to the main thread, except for what Bridge asks on its own (addresses, route). */
final class Nearby implements Bridge.Phone {
  private static final String PAGE = "https://appassets.androidplatform.net", TYPE = "_duskline._tcp", HELLO = "duskline-nearby";
  /** From target SDK 37 on Android asks the player before an app may talk to others on the Wi-Fi. */
  private static final String LOCAL = "android.permission.ACCESS_LOCAL_NETWORK";
  private static final int ASKED = 87;                     // the number of that question, any that nobody else in the app uses

  private final Activity activity; private final Handler main = new Handler(Looper.getMainLooper());
  private final ConnectivityManager net; private NsdManager nsd; private final WifiManager.MulticastLock ears; private final WifiManager.WifiLock pace;
  private Bridge bridge; private WebView web; private WebMessagePort port;
  /** wanted: the page is looking for others. waiting: for the player's answer. open: port of the server on this phone. */
  private boolean away, over, wanted; private volatile boolean waiting; private volatile int open; private String name = "";
  private Announcement announcement; private Search search;

  Nearby(Activity activity) {
    this.activity = activity; Context app = activity.getApplicationContext();
    net = app.getSystemService(ConnectivityManager.class); WifiManager wifi = app.getSystemService(WifiManager.class);
    ears = wifi == null ? null : wifi.createMulticastLock("duskline"); if (ears != null) ears.setReferenceCounted(false);
    pace = wifi == null ? null : wifi.createWifiLock(quick(), "duskline"); if (pace != null) pace.setReferenceCounted(false);
    try { bridge = new Bridge(this, new Game(activity.getAssets()), activity.getFilesDir()); } catch (IOException e) { e.printStackTrace(); }        // then the page finds no way in, and everything else works
    NetworkRequest cable = new NetworkRequest.Builder().addTransportType(NetworkCapabilities.TRANSPORT_WIFI).addTransportType(NetworkCapabilities.TRANSPORT_ETHERNET).build();
    try { if (net != null) net.registerNetworkCallback(cable, watch); } catch (RuntimeException e) { /* the page asks every now and then as well */ }
  }
  Nearby(Activity activity, WebView web) { this(activity); attach(web); }
  /** Not before somebody wants to ride with friends: old Androids take a moment for it. */
  private NsdManager nsd() { return nsd != null ? nsd : (nsd = activity.getApplicationContext().getSystemService(NsdManager.class)); }
  @SuppressWarnings("deprecation") private static int quick() { return Build.VERSION.SDK_INT >= 29 ? WifiManager.WIFI_MODE_FULL_LOW_LATENCY : WifiManager.WIFI_MODE_FULL_HIGH_PERF; }

  /* ---------- the life of the app ---------- */

  /** Shows the page in this web view the way in. Before the page is loaded. */
  public void attach(WebView web) { this.web = web; if (bridge != null) web.addJavascriptInterface(new Door(), "DusklineNearby"); }
  /** Nobody looks any more. A room on this phone goes on for as long as Android lets the app live, and whoever was cut off comes back by himself. */
  public void pause() { away = true; look(); ears(); }
  public void resume() { away = false; if (waiting) { waiting = false; if (allowed()) announce(); } look(); ears(); if (bridge != null) bridge.changed(); }
  public void stop() {
    if (over) return; over = true; wanted = false; look(); open = 0; announce(); ears(); if (pace != null && pace.isHeld()) pace.release();
    try { if (net != null) net.unregisterNetworkCallback(watch); } catch (RuntimeException e) { /* it was never registered */ }
    if (port != null) port.close(); port = null; web = null; if (bridge != null) bridge.stop(null);
  }
  /* The same under the names that MainActivity calls: with them this class is an Extra. */
  public void onPause() { pause(); }
  public void onResume() { resume(); }
  public void onDestroy() { stop(); }

  private final ConnectivityManager.NetworkCallback watch = new ConnectivityManager.NetworkCallback() {
    @Override public void onLinkPropertiesChanged(Network n, LinkProperties p) { changed(); }
    @Override public void onLost(Network n) { changed(); }
    private void changed() { main.post(() -> { if (over) return; if (search != null) search.guess(); if (bridge != null) bridge.changed(); }); }
  };

  /* ---------- the way between page and phone ---------- */

  /** `DusklineNearby` in JavaScript. Its only call asks for a channel, everything else goes over that: a channel keeps the order and holds up neither side. */
  private final class Door { @JavascriptInterface public void open() { main.post(() -> { try { greet(); } catch (RuntimeException e) { e.printStackTrace(); } }); } }        // riding alone goes on without friends

  private void greet() {
    WebView w = web; String at = w == null ? null : w.getUrl(); if (over || at == null || !at.startsWith(PAGE + "/")) return;                 // no other page ever loads in the app, and none would get in
    if (port != null) port.close();
    WebMessagePort[] ends = w.createWebMessageChannel(); WebMessagePort mine = port = ends[0];
    mine.setWebMessageCallback(new WebMessagePort.WebMessageCallback() { @Override public void onMessage(WebMessagePort p, WebMessage m) { if (mine == port && m.getData() != null) bridge.hear(m.getData()); } }, main);
    bridge.begin(events -> main.post(() -> { if (mine == port) try { mine.postMessage(new WebMessage(events)); } catch (IllegalStateException e) { /* the page has gone in this very moment */ } }));
    w.postWebMessage(new WebMessage(HELLO, new WebMessagePort[] { ends[1] }), Uri.parse(PAGE));
  }

  /** The game in the APK, for friends who have only a browser. */
  private static final class Game implements RoomServer.Files {
    private static final String ROOT = "www/";
    private final AssetManager all; private final ConcurrentHashMap<String, RoomServer.Entry> known = new ConcurrentHashMap<>();
    Game(AssetManager all) { this.all = all; }
    @Override public RoomServer.Entry find(String name) throws IOException {
      RoomServer.Entry e = known.get(name); if (e != null) return e; long size;
      try (InputStream in = open(name)) { size = in.available(); } catch (FileNotFoundException x) { return null; }                      // an asset knows its whole length
      e = new RoomServer.Entry(size) { @Override protected InputStream open() throws IOException { return Game.this.open(name); } };
      RoomServer.Entry was = known.putIfAbsent(name, e); return was == null ? e : was;
    }
    private InputStream open(String name) throws IOException { return all.open(ROOT + name, AssetManager.ACCESS_STREAMING); }
  }

  /* ---------- what the bridge asks for, on its own thread ---------- */

  @Override public void announce(String name, int port) {
    main.post(() -> {
      if (announcement != null && port == open && name.equals(this.name)) return;                                        // said already
      this.name = name; open = over ? 0 : port; if (open > 0 && !allowed()) ask(); announce(); ears();
    });
  }
  /** Asked for again it begins anew: a search that began before the Wi-Fi was there may have missed something. */
  @Override public void look(boolean on) { main.post(() -> { wanted = on && !over; if (wanted && !allowed()) ask(); if (search != null) { search.end(); search = null; } look(); ears(); }); }
  @Override public void busy(boolean on) { main.post(() -> hurry(on && !over)); }
  private void hurry(boolean on) { if (pace == null) return; try { if (on) pace.acquire(); else if (pace.isHeld()) pace.release(); } catch (SecurityException e) { /* no WAKE_LOCK in the manifest: slower, but it works */ } }

  /** Others reach this phone under the address it has in its Wi-Fi, or under the one it gives itself as a hotspot. Android names no network for the latter, so all interfaces are
   *  looked at, without those that lead to a mobile network or through a tunnel. If there is a hotspot it comes first: somebody has switched it on for his friends. */
  @Override public List<String> addresses() {
    Set<String> stations = new HashSet<>(), outside = new HashSet<>(); TreeMap<Integer, String> found = new TreeMap<>(); int count = 0;
    try {
      for (Network n : networks()) { LinkProperties p = net.getLinkProperties(n); String at = p == null ? null : p.getInterfaceName(); if (at != null) (local(n) ? stations : outside).add(at); }
      Enumeration<NetworkInterface> all = NetworkInterface.getNetworkInterfaces(); if (all == null) return new ArrayList<>();
      for (NetworkInterface i : Collections.list(all)) {
        String at = i.getName(); if (!i.isUp() || i.isLoopback() || i.isPointToPoint() || outside.contains(at) || at.matches("(?:v4-|clat|tun|ppp|ipsec|dummy|p2p|rmnet|r_rmnet|rev_rmnet|ccmni|ccemni|pdp|seth|wwan).*")) continue;
        int rank = stations.contains(at) ? 100 : at.matches("(?:ap|swlan|softap|wlan|wifi).*") ? 0 : 200;
        for (InetAddress a : Collections.list(i.getInetAddresses())) if (a instanceof Inet4Address && a.isSiteLocalAddress()) found.put(rank + count++, a.getHostAddress());
      }
    } catch (SocketException | RuntimeException e) { /* then there are none */ }
    return new ArrayList<>(found.values());
  }
  /** A Wi-Fi without internet, a friend's hotspot for example, is not what Android sends connections over by itself. So the line is tied to the network in which the address lies. */
  @Override public void route(SocketChannel c, InetAddress to) {
    if (!(to instanceof Inet4Address)) return;
    for (Network n : networks()) {
      LinkProperties p = local(n) ? net.getLinkProperties(n) : null; if (p == null) continue;
      for (LinkAddress a : p.getLinkAddresses()) {
        if (!(a.getAddress() instanceof Inet4Address) || !same(a.getAddress().getAddress(), to.getAddress(), a.getPrefixLength())) continue;
        try { n.bindSocket(c.socket()); } catch (IOException | RuntimeException e) { /* it may work without */ } return;
      }
    }
  }
  private static boolean same(byte[] a, byte[] b, int bits) { for (int i = 0; i < bits; i++) if (((a[i >> 3] ^ b[i >> 3]) >> (7 - (i & 7)) & 1) != 0) return false; return true; }
  @SuppressWarnings("deprecation")                       // the newer way tells of changes, but not of what is there now
  private Network[] networks() { try { return net == null ? new Network[0] : net.getAllNetworks(); } catch (RuntimeException e) { return new Network[0]; } }
  /** A Wi-Fi, or the cable of a tablet. */
  private boolean local(Network n) {
    NetworkCapabilities c = net.getNetworkCapabilities(n); if (c == null || c.hasTransport(NetworkCapabilities.TRANSPORT_VPN)) return false;
    return c.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) || c.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET);
  }

  /* ---------- being allowed to ---------- */

  private boolean allowed() { return Build.VERSION.SDK_INT < 37 || activity.getApplicationInfo().targetSdkVersion < 37 || activity.checkSelfPermission(LOCAL) == PackageManager.PERMISSION_GRANTED; }
  @Override public String obstacle() { return waiting || allowed() ? "" : "Android does not let Duskline talk to phones nearby. In the settings of the app, allow \"Nearby devices\"."; }
  /** The answer needs no way back into the activity: while Android asks, the app is paused, and `resume` looks again. */
  private void ask() { if (waiting || away) return; waiting = true; activity.requestPermissions(new String[] { LOCAL }, ASKED); }

  /** Up to Android 12 a phone hears nothing that is said to everybody unless somebody holds this lock. It costs battery, so only while looking for others or while others may look for this one. */
  private void ears() { if (ears == null) return; try { if (!over && !away && (search != null || announcement != null)) ears.acquire(); else if (ears.isHeld()) ears.release(); } catch (RuntimeException e) { /* not allowed, or too many of them */ } }

  /* ---------- being found ---------- */

  private void announce() {
    if (announcement != null) { try { nsd().unregisterService(announcement); } catch (RuntimeException e) { /* it had failed already */ } announcement = null; }
    if (open == 0 || !allowed()) return;
    String n = name; while (n.getBytes(StandardCharsets.UTF_8).length > 60) n = n.substring(0, n.offsetByCodePoints(n.length(), -1));               // such names have 63 bytes at most
    NsdServiceInfo i = new NsdServiceInfo(); i.setServiceName(n); i.setServiceType(TYPE); i.setPort(open);
    announcement = new Announcement(); try { nsd().registerService(i, NsdManager.PROTOCOL_DNS_SD, announcement); } catch (RuntimeException e) { announcement = null; }
  }
  /** Where announcing fails friends still get in with the address that the lobby shows. */
  private final class Announcement implements NsdManager.RegistrationListener {
    @Override public void onServiceRegistered(NsdServiceInfo i) { }
    @Override public void onRegistrationFailed(NsdServiceInfo i, int code) { main.post(() -> { if (announcement == this) { announcement = null; ears(); } }); }
    @Override public void onServiceUnregistered(NsdServiceInfo i) { }
    @Override public void onUnregistrationFailed(NsdServiceInfo i, int code) { }
  }

  /* ---------- finding ---------- */

  private void look() {
    boolean now = wanted && !away && allowed(); if (now == (search != null)) return;
    if (now) (search = new Search()).start(); else { search.end(); search = null; }
  }

  /** One round of looking. Android tells names first, and an address only when asked for one name after the other. */
  private final class Search implements NsdManager.DiscoveryListener {
    private final LinkedHashMap<String, String> found = new LinkedHashMap<>(); private final ArrayDeque<NsdServiceInfo> names = new ArrayDeque<>(); private NsdServiceInfo asking; private int turn; private String gateway = "";
    private void start() { guess(); try { nsd().discoverServices(TYPE, NsdManager.PROTOCOL_DNS_SD, this); } catch (RuntimeException e) { e.printStackTrace(); } }
    private void end() { try { nsd().stopServiceDiscovery(this); } catch (RuntimeException e) { /* it had not begun */ } if (bridge != null) bridge.found(Collections.emptyList()); }
    private boolean on() { return search == this; }

    /** On a friend's hotspot that friend is the gateway, and worth a try even where nothing is announced. Everywhere else nobody answers there. */
    private void guess() {
      gateway = "";
      for (Network n : networks()) {
        LinkProperties p = local(n) ? net.getLinkProperties(n) : null; if (p == null) continue;
        for (RouteInfo r : p.getRoutes()) { InetAddress a = r.isDefaultRoute() ? r.getGateway() : null; if (a instanceof Inet4Address && a.isSiteLocalAddress()) gateway = a.getHostAddress() + ":" + Bridge.PORT; }
      }
      tell();
    }
    private void tell() {
      if (bridge == null) return; ArrayList<Bridge.Found> all = new ArrayList<>(); for (String n : found.keySet()) all.add(new Bridge.Found(n, found.get(n)));
      if (!gateway.isEmpty() && !found.containsValue(gateway)) all.add(new Bridge.Found("", gateway)); bridge.found(all);
    }
    /** Asks for the next address. Some Androids forget to answer, and none answers two questions at once. */
    @SuppressWarnings("deprecation")                     // the newer way is there from Android 14 on, this one everywhere
    private void next() {
      if (!on() || asking != null || (asking = names.poll()) == null) return; int mine = ++turn; NsdServiceInfo about = asking;
      try {
        nsd().resolveService(about, new NsdManager.ResolveListener() {
          @Override public void onServiceResolved(NsdServiceInfo i) { InetAddress a = address(i); int p = i.getPort(); main.post(() -> { if (a != null && p > 0 && on() && !own(a, p)) add(about.getServiceName(), a, p); done(mine); }); }
          @Override public void onResolveFailed(NsdServiceInfo i, int code) { main.post(() -> { if (on() && code == NsdManager.FAILURE_ALREADY_ACTIVE) main.postDelayed(() -> { names.add(about); done(mine); }, 700); else done(mine); }); }
        });
      } catch (RuntimeException e) { main.post(() -> done(mine)); }
      main.postDelayed(() -> done(mine), 6000);
    }
    private void done(int which) { if (which != turn || asking == null) return; asking = null; next(); }
    private void add(String name, InetAddress a, int p) { if (found.size() >= 40 && !found.containsKey(name)) return; String host = a.getHostAddress(); found.put(name, (a instanceof Inet4Address ? host : "[" + host + "]") + ":" + p); tell(); }
    private boolean own(InetAddress a, int p) { return p == open && addresses().contains(a.getHostAddress()); }

    @Override public void onServiceFound(NsdServiceInfo i) { main.post(() -> { if (!on() || names.size() > 30) return; names.removeIf(o -> o.getServiceName().equals(i.getServiceName())); names.add(i); next(); }); }
    @Override public void onServiceLost(NsdServiceInfo i) { main.post(() -> { if (found.remove(i.getServiceName()) != null && on()) tell(); }); }
    @Override public void onStartDiscoveryFailed(String type, int code) { main.postDelayed(() -> { if (on()) { search = null; look(); } }, 3000); }
    @Override public void onDiscoveryStarted(String type) { }
    @Override public void onDiscoveryStopped(String type) { }
    @Override public void onStopDiscoveryFailed(String type, int code) { }
  }
  /** Where a phone answers: the plain kind of address if it has one, otherwise one that is good for this network. */
  @SuppressWarnings("deprecation")
  private static InetAddress address(NsdServiceInfo i) {
    List<InetAddress> all = Build.VERSION.SDK_INT >= 34 ? i.getHostAddresses() : i.getHost() == null ? Collections.emptyList() : Collections.singletonList(i.getHost());
    InetAddress best = null; for (InetAddress a : all) if (a instanceof Inet4Address) { if (!(best instanceof Inet4Address)) best = a; } else if (best == null && Wire.near(a)) best = a;
    return best;
  }
}
