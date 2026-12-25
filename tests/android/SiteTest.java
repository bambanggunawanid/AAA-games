package id.bambanggunawan.duskline;

/** Runs on a plain JVM, started by java.test.ts: what Site.java says about addresses, types, starts, web views and refresh rates.
 *  With words behind it, it only answers: `types glb wasm …` prints one content type a line, `files <address> …` one file a line, and `answer` does so for every address
 *  that comes in, with type and letters, for tools/app.mjs. */
final class SiteTest {
  private static int bad = 0;
  private static void same(Object got, Object want, String what) { if (got == null ? want != null : !got.equals(want)) { bad++; System.out.println("WRONG " + what + ": " + got + " instead of " + want); } }

  public static void main(String[] a) {
    if (a.length > 0 && a[0].equals("answer")) { try (java.util.Scanner in = new java.util.Scanner(System.in, "UTF-8")) { while (in.hasNextLine()) { String f = Site.file(in.nextLine()), t = f == null ? null : Site.type(f); System.out.println(f + "\t" + t + "\t" + (t == null ? null : Site.letters(t))); System.out.flush(); } } return; }
    if (a.length > 0) { for (int i = 1; i < a.length; i++) System.out.println(a[0].equals("types") ? Site.type("www/x." + a[i]) : String.valueOf(Site.file(a[i]))); return; }
    String home = Site.HOME;
    same(home, "https://appassets.androidplatform.net/", "the address never changes: everything saved belongs to it");
    same(Site.file(home), "www/index.html", "start page"); same(Site.file(home + "?light"), "www/index.html", "start page with a question"); same(Site.file(home + "#abc"), "www/index.html", "start page with a mark");
    same(Site.file(home + "assets/models/oak_a.glb?v=1a2b3c"), "www/assets/models/oak_a.glb", "a version"); same(Site.file(home + "app/index-CbZMAJb7.js"), "www/app/index-CbZMAJb7.js", "the program");
    same(Site.file(home + "assets/a%20b/%C3%B8.json"), "www/assets/a b/\u00f8.json", "signs in an address");
    String[] never = { "..", "../secret", "assets/../../x", "assets/%2e%2e/%2E%2e/x", "%2e%2e%2fx", "assets//x", "/etc/passwd", "assets/", ".git/config", "assets/.hidden", "a%", "a%2", "a%zz", "a%00b", "a%0ab", "a\\b", "a%5cb", "assets/./x" };
    for (String s : never) same(Site.file(home + s), null, s);
    String[] others = { null, "", "http://appassets.androidplatform.net/", "https://appassets.androidplatform.net.example.com/", "https://appassets.androidplatform.net@example.com/", "https://example.com/?https://appassets.androidplatform.net/", "file:///android_asset/www/index.html", "https://appassets.androidplatform.net:8443/", "data:text/html,x" };
    for (String s : others) { same(Site.ours(s), false, "not ours: " + s); same(Site.file(s), null, "no file for " + s); }
    same(Site.type("www/assets/MODEL.GLB"), "model/gltf-binary", "capitals"); same(Site.type("www/README"), "application/octet-stream", "no ending"); same(Site.type("www/a.b/c"), "application/octet-stream", "a dot in a folder");
    same(Site.letters("text/javascript"), "utf-8", "letters of a program"); same(Site.letters("application/wasm"), null, "wasm must come without them"); same(Site.letters("model/gltf-binary"), null, "models have none");
    same(Site.engine("Mozilla/5.0 (Linux; Android 14; Pixel 8 Build/UD1A; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/143.0.7499.34 Mobile Safari/537.36"), 143, "web view");
    same(Site.engine("Mozilla/5.0 (Linux; Android 8.0.0; wv) Version/4.0 Chrome/58.0.3029.125 Mobile Safari/537.36"), 58, "an old one"); same(Site.engine("something else"), 0, "no version"); same(Site.engine(null), 0, "nothing"); same(Site.engine("Chrome/"), 0, "cut off");
    same(Site.ask(0, false), "", "a normal start"); same(Site.ask(0, true), "?light", "after a lack of memory"); same(Site.ask(1, false), "?gl", "after a fall"); same(Site.ask(2, true), "?light&gl", "after both"); same(Site.file(home + Site.ask(2, true)), "www/index.html", "always the same page");
    float[] phone = { 120, 60, 90, 24, 48 }; same(Site.rate(phone, 60), 1, "60 of many"); same(Site.rate(phone, 120), 0, "120 of many"); same(Site.rate(phone, 90), 2, "90 of many"); same(Site.rate(phone, 240), 0, "more than there is");
    same(Site.rate(new float[] { 59.94f }, 60), 0, "nearly 60"); same(Site.rate(new float[] { 144, 60.000004f }, 120), 0, "144 for 120"); same(Site.rate(new float[] { 50, 59.94f, 120 }, 60), 1, "a hair below 60"); same(Site.rate(new float[0], 60), -1, "nothing to choose from");
    if (bad > 0) System.exit(1); System.out.println("all right");
  }
}
