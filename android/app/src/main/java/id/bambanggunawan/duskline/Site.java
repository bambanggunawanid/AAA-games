package id.bambanggunawan.duskline;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/** The address of the game inside the app: which file a request means and what kind of file it is, and two small sums around it.
 *  No Android in here, so that a plain JVM can test it (tests/android). */
final class Site {
  /** Reserved for pages inside apps: nobody on the internet answers there, and the page counts as a secure one. It must never change, because what a
   *  player has saved (name, best time, riders won) belongs to this address. */
  static final String HOME = "https://appassets.androidplatform.net/";
  /** The game's folder in the assets of the APK. */
  static final String ROOT = "www/";

  private static final Map<String, String> TYPES = new HashMap<>();
  static {
    // the same as in server/static.mjs
    String[] list = {
      "html text/html", "js text/javascript", "mjs text/javascript", "css text/css", "txt text/plain", "wgsl text/wgsl", "json application/json", "map application/json", "webmanifest application/manifest+json", "xml application/xml",
      "svg image/svg+xml", "png image/png", "jpg image/jpeg", "jpeg image/jpeg", "webp image/webp", "avif image/avif", "gif image/gif", "ico image/x-icon",
      "glb model/gltf-binary", "gltf model/gltf+json", "bin application/octet-stream", "wasm application/wasm", "ktx2 image/ktx2", "hdr image/vnd.radiance", "woff2 font/woff2", "woff font/woff", "ttf font/ttf",
      "mp3 audio/mpeg", "ogg audio/ogg", "opus audio/ogg", "m4a audio/mp4", "wav audio/wav", "webm video/webm", "mp4 video/mp4",
    };
    for (String s : list) TYPES.put(s.substring(0, s.indexOf(' ')), s.substring(s.indexOf(' ') + 1));
  }

  private Site() {}

  /** Everything else belongs into the browser. */
  static boolean ours(String url) { return url != null && url.startsWith(HOME); }

  /** The file for an address, or null where there can be none: nothing outside of the game's folder has an address. What follows a question mark only
   *  tells old copies from new ones on the web, here it means nothing. */
  static String file(String url) {
    if (!ours(url)) return null;
    int end = HOME.length();
    while (end < url.length() && url.charAt(end) != '?' && url.charAt(end) != '#') end++;
    String path = plain(url.substring(HOME.length(), end));
    if (path == null) return null;
    if (path.isEmpty()) path = "index.html";
    for (int i = 0; i < path.length(); i++) if (path.charAt(i) < ' ' || path.charAt(i) == '\\') return null;
    for (String part : path.split("/", -1)) if (part.isEmpty() || part.startsWith(".")) return null;
    return ROOT + path;
  }

  /** Takes the %20 out of an address, null when they make no sense. */
  private static String plain(String s) {
    if (s.indexOf('%') < 0) return s;
    byte[] in = s.getBytes(StandardCharsets.UTF_8);
    ByteArrayOutputStream out = new ByteArrayOutputStream(in.length);
    for (int i = 0; i < in.length; i++) {
      if (in[i] != '%') { out.write(in[i]); continue; }
      int hi = i + 2 < in.length ? Character.digit(in[i + 1], 16) : -1, lo = hi < 0 ? -1 : Character.digit(in[i + 2], 16);
      if (lo < 0) return null;
      out.write(hi << 4 | lo); i += 2;
    }
    return new String(out.toByteArray(), StandardCharsets.UTF_8);
  }

  static String type(String file) {
    String type = TYPES.get(file.substring(file.lastIndexOf('.') + 1).toLowerCase(Locale.ROOT));
    return type != null ? type : "application/octet-stream";
  }

  /** Text also says how its letters are written. */
  static String letters(String type) { return type.startsWith("text/") ? "utf-8" : null; }

  /** The version of the web view out of what it calls itself, "… Chrome/143.0.0.0 Mobile Safari/537.36" gives 143. 0 when it does not say. */
  static int engine(String agent) {
    int at = agent == null ? -1 : agent.indexOf("Chrome/"), n = 0;
    if (at >= 0) for (int i = at + 7; i < agent.length() && Character.isDigit(agent.charAt(i)) && n < 100000; i++) n = n * 10 + agent.charAt(i) - '0';
    return n;
  }

  /** What the page is asked for at the start. `falls`: how often the whole app has ended while somebody was looking at it. Then it draws with WebGL, which graphics drivers have known for
   *  ten years longer than WebGPU. `light`: with the lightest picture, because the phone ran out of memory. */
  static String ask(int falls, boolean light) { return light && falls > 0 ? "?light&gl" : light ? "?light" : falls > 0 ? "?gl" : ""; }

  /** Which of these refresh rates suits a player who aims for `aim` frames a second: the slowest that is fast enough, and if none is, the fastest.
   *  A faster one would show some frames longer than others and empty the battery. -1 for an empty list. */
  static int rate(float[] rates, int aim) {
    int best = -1;
    for (int i = 0; i < rates.length; i++) {
      if (best < 0) { best = i; continue; }
      boolean enough = rates[i] > aim - 1.5f, had = rates[best] > aim - 1.5f;          // 59.94 is as good as 60
      if (enough != had ? enough : enough ? rates[i] < rates[best] : rates[i] > rates[best]) best = i;
    }
    return best;
  }
}
