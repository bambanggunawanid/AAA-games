package id.bambanggunawan.duskline;

import java.io.IOException;
import java.nio.channels.ClosedSelectorException;
import java.nio.channels.SelectableChannel;
import java.nio.channels.SelectionKey;
import java.nio.channels.Selector;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.PriorityQueue;
import java.util.concurrent.ConcurrentLinkedQueue;

/** One thread that waits for the network and the clock, and does everything else in between, one thing after the other, as Node does.
 *  What runs on it needs no locks and must never wait for anything itself. */
final class Loop {
  /** Whoever waits for a channel. */
  interface Ear { void ready(SelectionKey key) throws IOException; void failed(Throwable e); }

  static final class Timer implements Comparable<Timer> {
    private final double at; private final long n; private Runnable what;
    private Timer(double at, long n, Runnable what) { this.at = at; this.n = n; this.what = what; }
    void cancel() { what = null; }
    @Override public int compareTo(Timer o) { int c = Double.compare(at, o.at); return c != 0 ? c : Long.compare(n, o.n); }
  }

  private static final long ZERO = System.nanoTime();
  private final Selector selector; private final Thread thread; private volatile boolean over;
  private final ConcurrentLinkedQueue<Runnable> asked = new ConcurrentLinkedQueue<>(); private final PriorityQueue<Timer> timers = new PriorityQueue<>(); private long count;

  Loop(String name) throws IOException { selector = Selector.open(); thread = new Thread(null, this::run, name, 512 * 1024); thread.setDaemon(true); thread.setPriority(Thread.NORM_PRIORITY + 2); thread.start(); }

  /** ms since the program began, never 0 and never set back. */
  static double now() { return (System.nanoTime() - ZERO) / 1e6 + 1; }

  /** Runs this on the loop, soon: from any thread, and from the loop itself once the present work is done. */
  void soon(Runnable r) { asked.add(r); if (Thread.currentThread() != thread) selector.wakeup(); }
  /** Only on the loop. */
  Timer after(double ms, Runnable r) { Timer t = new Timer(now() + ms, count++, r); timers.add(t); return t; }
  SelectionKey listen(SelectableChannel c, int ops, Ear ear) throws IOException { c.configureBlocking(false); return c.register(selector, ops, ear); }
  /** Ends the thread and closes every channel that is still open. */
  void stop() { over = true; selector.wakeup(); }

  private void run() {
    int idle = 0;
    while (!over) {
      try {
        while (!timers.isEmpty() && timers.peek().what == null) timers.poll();
        double wait = timers.isEmpty() ? 60000 : timers.peek().at - now(); boolean work = wait <= 0 || !asked.isEmpty();
        int ready = work ? selector.selectNow() : selector.select((long) Math.ceil(wait));
        // Some systems wake up again and again for nothing: then the loop must not eat a whole processor core.
        if (ready > 0 || work || !asked.isEmpty() || (!timers.isEmpty() && timers.peek().at <= now())) idle = 0; else if (++idle > 1000) Thread.sleep(5);
        for (Timer t; (t = timers.peek()) != null && (t.what == null || t.at <= now()); ) { timers.poll(); Runnable r = t.what; t.what = null; if (r != null) safely(r); }
        for (int i = asked.size(); i > 0; i--) { Runnable r = asked.poll(); if (r != null) safely(r); }
        for (Iterator<SelectionKey> it = selector.selectedKeys().iterator(); it.hasNext(); ) {
          SelectionKey k = it.next(); it.remove(); Ear ear = (Ear) k.attachment();
          try { if (k.isValid()) ear.ready(k); } catch (Throwable e) { ear.failed(e); }                    // what goes wrong with one of them costs nobody else anything
        }
      } catch (ClosedSelectorException e) { break; } catch (Throwable e) { e.printStackTrace(); }
    }
    for (SelectionKey k : new ArrayList<>(selector.keys())) try { k.channel().close(); } catch (IOException e) { /* gone already */ }
    try { selector.close(); } catch (IOException e) { /* gone already */ }
  }
  private static void safely(Runnable r) { try { r.run(); } catch (Throwable e) { e.printStackTrace(); } }
}
