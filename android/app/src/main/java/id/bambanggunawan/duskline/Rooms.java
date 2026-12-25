package id.bambanggunawan.duskline;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

/** Rooms over WebSocket: server/rooms.mjs in Java, part by part, so that whoever changes one of them finds the same place in the other. What is said there about messages and rules holds here.
 *  tests/net/server.test.ts runs against both. Everything happens on the loop. */
final class Rooms {
  static final class Limits {
    int message = 4096, presence = 3500, fields = 32, depth = 6;      // bytes, bytes, count, nesting
    int perRoom = 16, rooms = 500, perAddress = 48;
    double rate = 45, burst = 300;                                    // messages a second, and at once after the network held them back
    double joinRate = 0.5, joinBurst = 40;                            // new connections a second per address, and at once
    double flush = 33, hold = 20000, joinWait = 8000, beat = 5000;    // ms
    double lag = 2500, stuck = 25000; long buffer = 262144;           // ms behind, ms until dropped, bytes
    int listed = 50; double listFor = 1000, silent = 5000;            // open rooms shown, ms the list is kept, ms without a word until a host does not count
  }

  private static final Pattern ROOM = Pattern.compile("[a-z0-9](?:[a-z0-9-]{0,14}[a-z0-9])?"), /* rivals are called bot0, bot1 ... */ ID = Pattern.compile("(?!bot)[a-z0-9]{8}"), KEY = Pattern.compile("[a-z0-9]{24}"), FIELD = Pattern.compile("[A-Za-z][A-Za-z0-9_]{0,15}");
  private static boolean fits(Object v, Pattern shape) { return v instanceof String && shape.matcher((String) v).matches(); }
  private static final String LETTERS = "abcdefghijkmnpqrstuvwxyz23456789"; private static final SecureRandom RANDOM = new SecureRandom();
  private static String random(int length) { byte[] b = new byte[length]; RANDOM.nextBytes(b); StringBuilder s = new StringBuilder(); for (byte x : b) s.append(LETTERS.charAt(x & 31)); return s.toString(); }
  private static final int REPLACED = 4001, REFUSED = 4003, BAD = 4004, TOO_FAST = 4008, RESTART = 1012;

  /** One network address and what it may still do. */
  private static final class Address { int open; double tokens, at; Address(double tokens, double at) { this.tokens = tokens; this.at = at; } }
  private static final class Room {
    final String name; final LinkedHashMap<String, Client> clients = new LinkedHashMap<>(); final ArrayList<String> gone = new ArrayList<>(); Loop.Timer timer; double flushed = Double.NEGATIVE_INFINITY;
    Room(String name) { this.name = name; }
  }

  private final Loop loop; private final Limits limits; private final Runnable news;
  private final LinkedHashMap<String, Room> rooms = new LinkedHashMap<>(); private final HashMap<String, Address> addresses = new HashMap<>(); private final HashSet<Client> sockets = new HashSet<>();
  private int players; private boolean closing; private long beats; private Loop.Timer pulse; private Runnable closed;

  /** `news` is told whenever the number of rooms or players may have changed. */
  Rooms(Loop loop, Limits limits, Runnable news) { this.loop = loop; this.limits = limits; this.news = news; loop.soon(() -> pulse = loop.after(1000, this::pulse)); }

  int rooms() { return rooms.size(); }
  int players() { return players; }

  /** One connection, and the rider it stands for once it has joined. */
  private final class Client implements Line.Ear {
    final Address address; Line line, ws;                                              // the same, but `ws` is given up as soon as another connection takes over or this one is gone
    Room room; String id = "", key = ""; boolean fresh; double heldUntil;
    LinkedHashMap<String, String> fields = new LinkedHashMap<>(); LinkedHashSet<String> dirty = new LinkedHashSet<>();      // name -> JSON
    long seq, acked, mark; double markAt = Loop.now(), behind, tokens = limits.burst, tokensAt = markAt, saidAt = markAt; int alive = 2; Loop.Timer waiting;
    Client(Address address) { this.address = address; }

    /** Takes one from what this connection may say. False when it has said too much, and then it is over. */
    private boolean spend(double t) { tokens = Math.min(limits.burst, tokens + (t - tokensAt) * limits.rate / 1000) - 1; tokensAt = t; if (tokens < 0) line.close(TOO_FAST, "too many messages"); return tokens >= 0; }
    @Override public void beat() { alive = 2; if (line.state() == Line.OPEN) spend(Loop.now()); }        // knocking without end is no way around the limit
    @Override public void heard(String text) {
      if (line.state() != Line.OPEN) return;
      // What goes wrong with one message costs its sender the connection, and never the program.
      try { hear(text); } catch (RuntimeException | StackOverflowError e) { e.printStackTrace(); line.close(BAD, "not understood"); }
    }
    private void hear(String text) {
      double t = saidAt = Loop.now(); alive = 2; if (!spend(t)) return;
      Object said; try { said = text == null ? null : Json.parse(text); } catch (Json.Bad e) { said = null; }
      if (!(said instanceof Map) && !(said instanceof List)) { line.close(BAD, "not JSON"); return; }
      Map<String, Object> m = said instanceof Map ? Json.map(said) : new HashMap<>(); Object q = m.get("q"), what = m.get("t");
      if (Json.whole(q) && Json.num(q) <= seq) acked = Math.max(acked, (long) Json.num(q));
      if ("ping".equals(what)) line.send("{\"t\":\"pong\",\"c\":" + (m.get("c") instanceof Json.Num ? number(Json.num(m.get("c"))) : "0") + "}");
      else if ("join".equals(what)) { if (room != null) line.close(BAD, "joined already"); else join(this, m); }
      else if ("set".equals(what) && room != null && !update(this, m.get("p") == null ? new LinkedHashMap<String, Object>() : m.get("p"), Json.list(m.get("x")))) line.close(BAD, "bad presence");
      if (behind != 0 && room != null) deliver(this, t, "");
    }
    @Override public void closed(int code, String why) {
      address.open--; sockets.remove(this); if (waiting != null) waiting.cancel();
      if (ws != null) {
        ws = null;
        // Left on purpose, or the page was closed: gone. Anything else may be back in a moment.
        if (code == 1000 || code == 1001 || closing) remove(this); else heldUntil = Loop.now() + limits.hold;
      }
      if (closing && sockets.isEmpty() && closed != null) finish();
    }
  }
  private static String number(double v) { return Double.isInfinite(v) ? "0" : Json.print(v); }

  /* ---------- sending ---------- */

  /** Never queues old news for a slow client.  The operating system hides seconds of unsent data, so what counts is
   *  how long ago the client confirmed.  A client that is behind gets nothing, and the whole room once it caught up. */
  private void deliver(Client c, double now, String body) {
    if (c.ws == null || (body.isEmpty() && c.behind == 0)) return;
    if (c.acked >= c.mark) { c.mark = c.seq + 1; c.markAt = now; }
    if (now - c.markAt > limits.lag || c.ws.waiting() > limits.buffer) {
      if (c.behind == 0) { c.behind = now; c.ws.send("{\"t\":\"ask\",\"q\":" + c.seq + "}"); }     // perhaps it only had no reason to confirm yet
      return;
    }
    if (c.behind != 0) { c.behind = 0; welcome(c); return; }
    c.ws.send("{\"t\":\"peers\",\"q\":" + ++c.seq + "," + body + "}");
  }

  private void welcome(Client c) {
    StringBuilder b = new StringBuilder("{\"t\":\"room\",\"q\":").append(++c.seq).append(",\"id\":\"").append(c.id).append("\",\"key\":\"").append(c.key).append("\",\"p\":{"); String gap = "";
    for (Client o : c.room.clients.values()) {
      if (o == c) continue;
      b.append(gap).append('"').append(o.id).append("\":{"); gap = ","; String inner = "";
      for (Map.Entry<String, String> f : o.fields.entrySet()) { b.append(inner).append('"').append(f.getKey()).append("\":").append(f.getValue()); inner = ","; }
      b.append('}');
    }
    if (c.ws != null) c.ws.send(b.append("}}").toString());
  }

  private void flush(Room room) {
    room.timer = null; room.flushed = Loop.now();
    ArrayList<String> who = new ArrayList<>(), set = new ArrayList<>(), cut = new ArrayList<>();
    for (Client c : room.clients.values()) {
      if (c.dirty.isEmpty() && !c.fresh) continue;
      StringBuilder on = new StringBuilder("\"").append(c.id).append("\":{"), off = new StringBuilder(); String gap = "";
      for (String k : c.dirty) if (c.fields.containsKey(k)) { on.append(gap).append('"').append(k).append("\":").append(c.fields.get(k)); gap = ","; } else { off.append(off.length() == 0 ? "[" : ",").append('"').append(k).append('"'); }
      who.add(c.id); set.add(on.append('}').toString()); cut.add(off.length() == 0 ? "" : "\"" + c.id + "\":" + off + "]");
      c.dirty.clear(); c.fresh = false;
    }
    StringBuilder g = new StringBuilder(); for (String id : room.gone) if (!room.clients.containsKey(id)) g.append(g.length() == 0 ? ",\"g\":[\"" : ",\"").append(id).append('"');
    if (g.length() > 0) g.append(']'); room.gone.clear();
    for (Client to : room.clients.values()) {
      StringBuilder p = new StringBuilder(), x = new StringBuilder(); boolean any = false;
      for (int i = 0; i < who.size(); i++) {
        if (who.get(i).equals(to.id)) continue;
        p.append(any ? "," : "").append(set.get(i)); any = true;
        if (!cut.get(i).isEmpty()) x.append(x.length() == 0 ? "" : ",").append(cut.get(i));
      }
      deliver(to, room.flushed, any || g.length() > 0 ? "\"p\":{" + p + "}" + (x.length() > 0 ? ",\"x\":{" + x + "}" : "") + g : "");
    }
  }
  private void changed(Room room) { if (!closing && room.timer == null) room.timer = loop.after(Math.max(0, room.flushed + limits.flush - Loop.now()), () -> flush(room)); }

  /* ---------- presence ---------- */

  private boolean update(Client c, Object said, List<?> x) {
    Map<String, Object> p = Json.map(said); if (p == null || !Json.depth(p, limits.depth)) return false;
    LinkedHashMap<String, String> next = new LinkedHashMap<>(c.fields);
    if (x != null) for (Object k : x) if (k instanceof String) next.remove(k);
    for (Map.Entry<String, Object> e : p.entrySet()) { if (!fits(e.getKey(), FIELD)) return false; next.put(e.getKey(), Json.text(e.getValue())); }
    int bytes = 2;
    for (Map.Entry<String, String> e : next.entrySet()) bytes += e.getKey().length() + 4 + Json.bytes(e.getValue());
    if (bytes > limits.presence || next.size() > limits.fields) return false;
    for (Map.Entry<String, String> e : c.fields.entrySet()) if (!e.getValue().equals(next.get(e.getKey()))) c.dirty.add(e.getKey());
    for (String k : next.keySet()) if (!c.fields.containsKey(k)) c.dirty.add(k);
    c.fields = next;
    if (!c.dirty.isEmpty()) changed(c.room);
    return true;
  }

  /* ---------- coming and going ---------- */

  private void refuse(Client c, String text, boolean again) { c.line.send("{\"t\":\"no\",\"text\":" + Json.text(text) + (again ? ",\"again\":true}" : "}")); c.line.close(REFUSED, "refused"); }

  private void join(Client c, Map<String, Object> m) {
    if (!fits(m.get("room"), ROOM)) { refuse(c, "That does not look like a room code.", false); return; }
    String name = (String) m.get("room"); Room room = rooms.get(name);
    if (room == null && rooms.size() >= limits.rooms) { refuse(c, "The server is full right now. Try again later.", false); return; }
    boolean known = fits(m.get("id"), ID) && fits(m.get("key"), KEY); Client old = known && room != null ? room.clients.get(m.get("id")) : null;
    boolean back = old != null && MessageDigest.isEqual(old.key.getBytes(StandardCharsets.US_ASCII), ((String) m.get("key")).getBytes(StandardCharsets.US_ASCII));
    if (room != null && !back && room.clients.size() >= limits.perRoom) {
      Client ghost = null; for (Client o : room.clients.values()) if (o.ws == null) { ghost = o; break; }         // someone who lost the connection gives way
      if (ghost == null) { refuse(c, "This room is full.", false); return; }
      remove(ghost);
    }
    // After a restart of the server, or a long absence, a client gets the id it had if nobody else has it.
    if (known && (back || old == null)) { c.id = (String) m.get("id"); c.key = (String) m.get("key"); } else { c.id = random(8); c.key = random(24); }
    if (room == null) room = new Room(name);
    rooms.put(name, room);
    c.room = room; c.fresh = true;
    if (back) {
      c.fields = old.fields; c.dirty = old.dirty; c.fresh = old.fresh;
      Line ws = old.ws; old.ws = null; old.room = null;
      if (ws != null) { ws.close(REPLACED, "came back on another connection"); loop.after(1000, ws::terminate); }        // a dead line must not count against the address for long
    } else players++;
    room.clients.remove(c.id); room.clients.put(c.id, c);
    if (c.waiting != null) c.waiting.cancel();
    if (m.containsKey("p")) {
      List<Object> lost = null; if (back) { lost = new ArrayList<>(); for (String k : c.fields.keySet()) if (!(m.get("p") instanceof Map) || !Json.map(m.get("p")).containsKey(k)) lost.add(k); }
      if (!update(c, m.get("p"), lost)) c.line.close(BAD, "bad presence");
    }
    welcome(c); changed(room); news.run();
  }

  private void remove(Client c) {
    Room room = c.room; if (room == null) return;
    c.room = null; players--;
    room.clients.remove(c.id); room.gone.add(c.id);
    if (!room.clients.isEmpty()) changed(room); else { if (room.timer != null) room.timer.cancel(); rooms.remove(room.name); }
    news.run();
  }

  /** Takes in a connection from this address if it is not one too many: null, and the caller says 429. The line starts with `ear`, then comes `connected`. */
  Line.Ear admit(String from) {
    double now = Loop.now(); Address a = addresses.get(from);
    if (a == null) addresses.put(from, a = new Address(limits.joinBurst, now));
    a.tokens = Math.min(limits.joinBurst, a.tokens + (now - a.at) * limits.joinRate / 1000); a.at = now;
    if (closing || a.tokens < 1 || a.open > 2 * limits.perAddress) return null;
    a.tokens--; return new Client(a);
  }
  void connected(Line.Ear ear, Line line) {
    Client c = (Client) ear; c.ws = c.line = line; c.address.open++; sockets.add(c);
    line.send("{\"t\":\"hello\",\"v\":1}");
    if (c.address.open > limits.perAddress) { refuse(c, "Too many connections from your network.", true); return; }
    c.waiting = loop.after(limits.joinWait, () -> line.close(BAD, "join first"));
  }

  /* ---------- open rooms ---------- */

  private static final List<String> PHASES = Arrays.asList("lobby", "countdown", "racing", "results");
  private static Object read(Client c, String field) { String t = c.fields.get(field); try { return t == null ? null : Json.parse(t); } catch (Json.Bad e) { return null; } }
  /** What the host of this room says about it, or null when it is not open or nobody hosts it any more. */
  private Map<String, Object> describe(Room room, double now) {
    Client host = null; double term = 0; int riders = 0;
    for (Client c : room.clients.values()) {
      if (c.ws == null) continue;
      riders++;
      double h = now - c.saidAt < limits.silent ? Json.num(read(c, "h")) : 0;      // a host says something every second
      if (h > term) { term = h; host = c; }                                          // anybody can say anything about himself
    }
    Map<String, Object> race = host == null ? null : Json.map(read(host, "r"));
    if (race == null || !Boolean.TRUE.equals(race.get("o"))) return null;
    Object v = read(host, "v"), name = read(host, "n"); LinkedHashMap<String, Object> out = new LinkedHashMap<>();
    out.put("v", Json.whole(v) ? v : (Object) 0); out.put("code", room.name); out.put("host", name instanceof String ? ((String) name).substring(0, Math.min(64, ((String) name).length())) : ""); out.put("riders", riders);
    out.put("mode", Json.num(race.get("m")) == 1 ? 1 : 0); out.put("time", Json.num(race.get("n")) == 1 ? 1 : 0); out.put("phase", PHASES.contains(race.get("p")) ? race.get("p") : "lobby");
    return out;
  }
  private String listed = ""; private double listedAt = Double.NEGATIVE_INFINITY;
  /** The open rooms as JSON, fullest first. Made at most once a second, however many ask. */
  String list() {
    double now = Loop.now();
    if (now - listedAt >= limits.listFor) {
      listedAt = now; ArrayList<Map<String, Object>> all = new ArrayList<>();
      for (Room r : rooms.values()) { Map<String, Object> d = describe(r, now); if (d != null) all.add(d); }
      all.sort((a, b) -> (Integer) b.get("riders") - (Integer) a.get("riders"));
      LinkedHashMap<String, Object> out = new LinkedHashMap<>(); out.put("rooms", all.size() > limits.listed ? all.subList(0, limits.listed) : all); listed = Json.text(out);
    }
    return listed;
  }

  private void pulse() {
    pulse = loop.after(1000, this::pulse); double now = Loop.now(); boolean ping = ++beats % Math.max(1, Math.round(limits.beat / 1000)) == 0;
    for (Room room : new ArrayList<>(rooms.values())) for (Client c : new ArrayList<>(room.clients.values())) {
      if (c.ws == null) { if (now > c.heldUntil) remove(c); continue; }
      if (c.behind != 0) deliver(c, now, "");
      if (c.behind != 0 && now - c.behind > limits.stuck) { c.ws.terminate(); continue; }
      if (ping) { if (c.alive-- <= 0) c.ws.terminate(); else c.ws.ping(); }
    }
    for (Iterator<Address> it = addresses.values().iterator(); it.hasNext(); ) { Address a = it.next(); if (a.open == 0 && now - a.at > limits.joinBurst / limits.joinRate * 1000) it.remove(); }
  }

  /** Tells everybody goodbye and runs `then` when all have gone, at the latest after a second. */
  void close(Runnable then) {
    closing = true; closed = then; pulse.cancel();
    for (Room room : rooms.values()) if (room.timer != null) room.timer.cancel();
    for (Client c : sockets) c.line.close(RESTART, "the server restarts");
    if (sockets.isEmpty()) finish(); else loop.after(1000, () -> { for (Client c : new ArrayList<>(sockets)) c.line.terminate(); finish(); });
  }
  private void finish() { Runnable r = closed; closed = null; if (r != null) loop.soon(r); }

  /** With IPv6 a home line has many thousand addresses, so everything under one /48 counts as one. */
  static String network(String address) {
    String a = address.replaceFirst("(?i)^::ffff:(?=\\d+\\.)", ""); if (a.indexOf(':') < 0) return a;
    int scope = a.indexOf('%'); if (scope >= 0) a = a.substring(0, scope); a = a.toLowerCase(java.util.Locale.ROOT);
    int two = a.indexOf("::"); ArrayList<String> all = new ArrayList<>(), tail = new ArrayList<>();
    for (String s : (two < 0 ? a : a.substring(0, two)).split(":")) if (!s.isEmpty()) all.add(s);
    if (two >= 0) { for (String s : a.substring(two + 2).split(":")) if (!s.isEmpty()) tail.add(s); while (all.size() + tail.size() < 8) all.add("0"); all.addAll(tail); }
    StringBuilder b = new StringBuilder(); for (int i = 0; i < Math.min(3, all.size()); i++) b.append(i > 0 ? ":" : "").append(all.get(i)); return b.toString();
  }
}
