package id.bambanggunawan.duskline;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** JSON as a browser reads and writes it: objects are LinkedHashMap, arrays ArrayList, numbers Num, null is null.
 *  What comes in was written by strangers. It may be nested as deep as it likes, so reading uses no recursion; writing does, and only gets what `depth` has let through. */
final class Json {
  static final class Bad extends Exception { Bad() { super("not JSON", null, false, false); } }

  /** A number and the way JSON.stringify writes it, so that the same number is always the same text. */
  static final class Num {
    final double v; final String text;
    Num(double v) { this.v = v; text = print(v); }
    private Num(String said) { v = Double.parseDouble(said); text = plain(said) ? said : print(v); }
    boolean whole() { return v == Math.rint(v) && !Double.isInfinite(v); }
  }

  /* ---------- reading ---------- */

  private final String s; private int at;
  private Json(String s) { this.s = s; }

  static Object parse(String text) throws Bad { return new Json(text).read(); }
  /** The object in this text, or null when it is something else or nothing at all. */
  static Map<String, Object> object(String text) { try { return map(parse(text)); } catch (Bad e) { return null; } }

  private Object read() throws Bad {
    ArrayList<Object> open = new ArrayList<>(); ArrayList<String> names = new ArrayList<>();      // what lies around the present place, and the name the next value gets there
    for (;;) {
      Object v; char c = next();
      if (c == '{') { Map<String, Object> m = new LinkedHashMap<>(); if (peek() == '}') { at++; v = m; } else { open.add(m); names.add(name()); continue; } }
      else if (c == '[') { List<Object> l = new ArrayList<>(); if (peek() == ']') { at++; v = l; } else { open.add(l); names.add(null); continue; } }
      else if (c == '"') v = string();
      else if (c == '-' || (c >= '0' && c <= '9')) v = number();
      else if (c == 't') { word("true"); v = true; } else if (c == 'f') { word("false"); v = false; } else if (c == 'n') { word("null"); v = null; }
      else throw new Bad();
      for (;;) {
        int last = open.size() - 1;
        if (last < 0) { if (peek() != 0 || at < s.length()) throw new Bad(); return v; }
        Object box = open.get(last); boolean named = box instanceof Map;
        if (named) map(box).put(names.get(last), v); else list(box).add(v);
        c = next();
        if (c == ',') { if (named) names.set(last, name()); break; }
        if (c != (named ? '}' : ']')) throw new Bad();
        open.remove(last); names.remove(last); v = box;
      }
    }
  }
  private void skip() { for (; at < s.length(); at++) { char c = s.charAt(at); if (c != ' ' && c != '\n' && c != '\t' && c != '\r') return; } }
  /** The next sign after any space, 0 at the end. */
  private char peek() { skip(); return at < s.length() ? s.charAt(at) : 0; }
  private char next() { char c = peek(); at++; return c; }
  private void word(String w) throws Bad { if (!s.startsWith(w, at - 1)) throw new Bad(); at += w.length() - 1; }
  private String name() throws Bad { if (next() != '"') throw new Bad(); String n = string(); if (next() != ':') throw new Bad(); return n; }

  private String string() throws Bad {
    int from = at; StringBuilder b = null;
    for (;;) {
      if (at >= s.length()) throw new Bad();
      char c = s.charAt(at++);
      if (c == '"') { if (b == null) return s.substring(from, at - 1); return b.append(s, from, at - 1).toString(); }
      if (c < ' ') throw new Bad();
      if (c != '\\') continue;
      if (b == null) b = new StringBuilder();
      b.append(s, from, at - 1);
      if (at >= s.length()) throw new Bad();
      c = s.charAt(at++);
      switch (c) {
        case '"': case '\\': case '/': b.append(c); break;
        case 'b': b.append('\b'); break; case 'f': b.append('\f'); break; case 'n': b.append('\n'); break; case 'r': b.append('\r'); break; case 't': b.append('\t'); break;
        case 'u': { int v = 0; for (int i = 0; i < 4; i++) { int d = at < s.length() ? hex(s.charAt(at++)) : -1; if (d < 0) throw new Bad(); v = v << 4 | d; } b.append((char) v); break; }
        default: throw new Bad();
      }
      from = at;
    }
  }
  static int hex(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }

  private Num number() throws Bad {
    int from = at - 1;
    if (s.charAt(from) == '-') at++;
    if (at > s.length() || !digit(at - 1)) throw new Bad();
    if (s.charAt(at - 1) != '0') while (digit(at)) at++;
    if (at < s.length() && s.charAt(at) == '.') { at++; if (!digit(at)) throw new Bad(); while (digit(at)) at++; }
    if (at < s.length() && (s.charAt(at) == 'e' || s.charAt(at) == 'E')) { at++; if (at < s.length() && (s.charAt(at) == '+' || s.charAt(at) == '-')) at++; if (!digit(at)) throw new Bad(); while (digit(at)) at++; }
    return new Num(s.substring(from, at));
  }
  private boolean digit(int i) { return i < s.length() && s.charAt(i) >= '0' && s.charAt(i) <= '9'; }

  /* ---------- numbers ---------- */

  /** True for what JavaScript would print the very same way: at most 15 digits that count, none of them for nothing, nothing smaller than a millionth. */
  private static boolean plain(String t) {
    int i = t.charAt(0) == '-' ? 1 : 0, n = t.length(), point = t.indexOf('.'), first = -1, digits = 0;
    for (int k = i; k < n; k++) { char c = t.charAt(k); if (c == 'e' || c == 'E') return false; if (c == '.') continue; if (first < 0 && c != '0') first = k; if (first >= 0) digits++; }
    if (first < 0) return t.equals("0");
    return digits <= 15 && (point < 0 || t.charAt(n - 1) != '0' && (first < point || first - point <= 6));
  }
  static String print(double v) {
    if (Double.isNaN(v) || Double.isInfinite(v)) return "null";
    if (v == Math.rint(v) && Math.abs(v) < 1e15) return Long.toString((long) v);
    String t = Double.toString(Math.abs(v)); int e = t.indexOf('E'), power = e < 0 ? 0 : Integer.parseInt(t.substring(e + 1)), point = t.indexOf('.');      // 1.25E-9
    if (e >= 0) t = t.substring(0, e);
    String d = t.substring(0, point) + t.substring(point + 1); int n = point + power, from = 0, to = d.length();                                              // 0.d * 10^n
    while (from < to - 1 && d.charAt(from) == '0') { from++; n--; } while (to > from + 1 && d.charAt(to - 1) == '0') to--;
    d = d.substring(from, to); int k = d.length(); StringBuilder b = new StringBuilder(v < 0 ? "-" : "");
    if (k <= n && n <= 21) { b.append(d); for (int i = k; i < n; i++) b.append('0'); }
    else if (n > 0 && n <= 21) b.append(d, 0, n).append('.').append(d, n, k);
    else if (n > -6 && n <= 0) { b.append("0."); for (int i = n; i < 0; i++) b.append('0'); b.append(d); }
    else { b.append(d.charAt(0)); if (k > 1) b.append('.').append(d, 1, k); b.append('e').append(n > 0 ? "+" : "-").append(Math.abs(n - 1)); }
    return b.toString();
  }

  /* ---------- writing ---------- */

  static String text(Object v) { StringBuilder b = new StringBuilder(); write(b, v); return b.toString(); }
  static void write(StringBuilder out, Object v) {
    if (v == null) out.append("null");
    else if (v instanceof String) quote(out, (String) v);
    else if (v instanceof Num) out.append(((Num) v).text);
    else if (v instanceof Double) out.append(print((Double) v));
    else if (v instanceof Map) { char gap = '{'; for (Map.Entry<String, Object> e : map(v).entrySet()) { out.append(gap); gap = ','; quote(out, e.getKey()); out.append(':'); write(out, e.getValue()); } out.append(gap == '{' ? "{}" : "}"); }
    else if (v instanceof List) { char gap = '['; for (Object o : list(v)) { out.append(gap); gap = ','; write(out, o); } out.append(gap == '[' ? "[]" : "]"); }
    else out.append(v);                                                     // whole numbers and booleans of our own
  }
  static void quote(StringBuilder out, String t) {
    out.append('"');
    for (int i = 0, n = t.length(); i < n; i++) {
      char c = t.charAt(i);
      if (c == '"' || c == '\\') out.append('\\').append(c);
      else if (c >= ' ' && (c < 0xd800 || c > 0xdfff)) out.append(c);
      else if (c == '\n') out.append("\\n"); else if (c == '\r') out.append("\\r"); else if (c == '\t') out.append("\\t"); else if (c == '\b') out.append("\\b"); else if (c == '\f') out.append("\\f");
      else if (Character.isHighSurrogate(c) && i + 1 < n && Character.isLowSurrogate(t.charAt(i + 1))) out.append(c).append(t.charAt(++i));
      else { out.append("\\u"); for (int k = 12; k >= 0; k -= 4) out.append("0123456789abcdef".charAt(c >> k & 15)); }                                       // also half a letter, which UTF-8 cannot carry
    }
    out.append('"');
  }

  /* ---------- looking at it ---------- */

  @SuppressWarnings("unchecked") static Map<String, Object> map(Object v) { return v instanceof Map ? (Map<String, Object>) v : null; }
  @SuppressWarnings("unchecked") static List<Object> list(Object v) { return v instanceof List ? (List<Object>) v : null; }
  static String string(Object v) { return v instanceof String ? (String) v : null; }
  /** The number, or NaN for everything else. */
  static double num(Object v) { return v instanceof Num ? ((Num) v).v : Double.NaN; }
  static boolean whole(Object v) { return v instanceof Num && ((Num) v).whole(); }
  static boolean depth(Object v, int most) {
    if (v instanceof Map) { if (most <= 0) return false; for (Object o : map(v).values()) if (!depth(o, most - 1)) return false; }
    else if (v instanceof List) { if (most <= 0) return false; for (Object o : list(v)) if (!depth(o, most - 1)) return false; }
    return true;
  }
  /** Bytes of this text in UTF-8. */
  static int bytes(String t) { int n = 0; for (int i = 0; i < t.length(); i++) { char c = t.charAt(i); n += c < 0x80 ? 1 : c < 0x800 ? 2 : Character.isSurrogate(c) ? 2 : 3; } return n; }
}
