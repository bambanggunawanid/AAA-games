package id.bambanggunawan.duskline;

import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.StandardSocketOptions;
import java.nio.ByteBuffer;
import java.nio.channels.SelectionKey;
import java.nio.channels.SocketChannel;
import java.util.ArrayDeque;

/** One TCP connection on the loop. Nothing here waits: what cannot leave yet lies in a queue, and `waiting` tells how much that is. */
final class Wire implements Loop.Ear {
  interface User {
    /** What has come in. It takes what it can use, the rest is shown again together with what follows. */
    void data(ByteBuffer in);
    /** Everything in the queue has left. */
    void drained();
    /** The other end says nothing more. */
    void ended();
    /** It is over, in whatever way. Told once, never in the middle of a call to this wire. */
    void closed();
  }
  private static final int MOST = 4 << 20;                 // bytes of one thing that has not fully arrived; the users stop far earlier

  final Loop loop; User user; double movedAt = Loop.now();
  private final SocketChannel channel; private SelectionKey key;
  private ByteBuffer in = ByteBuffer.allocate(2048); private final ArrayDeque<ByteBuffer> out = new ArrayDeque<>(); private long waiting;
  private boolean connecting, paused, ending, sentAll, heardAll, over;

  private Wire(Loop loop, SocketChannel channel, User user) { this.loop = loop; this.channel = channel; this.user = user; }

  /** A connection that somebody else has opened. */
  static Wire accepted(Loop loop, SocketChannel channel, User user) throws IOException {
    Wire w = new Wire(loop, channel, user); channel.setOption(StandardSocketOptions.TCP_NODELAY, true); w.key = loop.listen(channel, SelectionKey.OP_READ, w); return w;
  }
  /** Opens a connection. What is sent meanwhile waits; when nobody answers it is closed like any other. */
  static Wire open(Loop loop, SocketChannel channel, InetSocketAddress to, User user) {
    Wire w = new Wire(loop, channel, user);
    try { w.key = loop.listen(channel, SelectionKey.OP_CONNECT, w); channel.setOption(StandardSocketOptions.TCP_NODELAY, true); w.connecting = !channel.connect(to); w.interest(); } catch (IOException | RuntimeException e) { w.destroy(); }
    return w;
  }

  /** Addresses that only mean something inside one's own network. */
  static boolean near(InetAddress a) { return a.isSiteLocalAddress() || a.isLinkLocalAddress() || (a.getAddress().length == 16 && (a.getAddress()[0] & 0xfe) == 0xfc); }

  long waiting() { return waiting; }
  boolean over() { return over; }

  void send(ByteBuffer b) { if (over || ending) return; waiting += b.remaining(); out.add(b); if (!connecting && out.size() == 1) push(); }
  /** Says nothing more once everything has left. The other end may still finish its sentence. */
  void end() { if (over || ending) return; ending = true; if (!connecting && out.isEmpty()) finish(); }
  void destroy() { if (over) return; over = true; try { channel.close(); } catch (IOException e) { /* gone already */ } loop.soon(() -> user.closed()); }

  /** Leaves what arrives with the other end for a while. */
  void pause() { if (!paused) { paused = true; interest(); } }
  void resume() { if (paused && !over) { paused = false; interest(); if (in.position() > 0) loop.soon(this::give); } }

  @Override public void failed(Throwable e) { if (!(e instanceof IOException)) e.printStackTrace(); destroy(); }
  @Override public void ready(SelectionKey k) throws IOException {
    if (connecting) { if (!channel.finishConnect()) return; connecting = false; push(); return; }
    if (k.isWritable()) { push(); if (!over && out.isEmpty()) user.drained(); }
    if (over || !k.isValid() || !k.isReadable()) return;
    int n = channel.read(in); movedAt = Loop.now();
    if (n > 0) { give(); return; }
    if (n == 0) return;
    heardAll = true; interest(); user.ended(); if (sentAll) destroy();
  }

  private void give() {
    if (over || paused) return;
    in.flip();
    for (User u = null; u != user && in.hasRemaining() && !over; ) { u = user; u.data(in); }                      // a request may turn into a line on the way
    in.compact();
    if (in.hasRemaining() || over || paused) return;
    if (in.capacity() >= MOST) { destroy(); return; }
    ByteBuffer more = ByteBuffer.allocate(in.capacity() * 2); in.flip(); more.put(in); in = more;
  }
  private void push() {
    try { for (ByteBuffer b; (b = out.peek()) != null; out.poll()) { int n = channel.write(b); waiting -= n; if (n > 0) movedAt = Loop.now(); if (b.hasRemaining()) break; } } catch (IOException e) { destroy(); return; }
    if (out.isEmpty() && ending) finish(); else interest();
  }
  private void finish() {
    if (sentAll) return; sentAll = true;
    try { channel.shutdownOutput(); } catch (IOException e) { destroy(); return; }
    if (heardAll) destroy(); else interest();
  }
  private void interest() {
    if (over || key == null || !key.isValid()) return;
    key.interestOps(connecting ? SelectionKey.OP_CONNECT : (paused || heardAll ? 0 : SelectionKey.OP_READ) | (out.isEmpty() ? 0 : SelectionKey.OP_WRITE));
  }
}
