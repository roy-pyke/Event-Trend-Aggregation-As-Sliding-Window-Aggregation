/**
 * The per-window baseline as hand-written operator state, without Flink's WindowOperator: a faithful port of
 * src/abax/drivers.hpp PerWindowQuery (per-window counters, GRETA/COGRA-style).  One XF count vector per open window
 * in a ring of k = ceil(tau/slide) instances; every relevant event steps every open instance (boundary T_j = next +
 * j slide with T_j - tau < ts) with step_row; at each boundary the oldest instance is emitted and recycled as the
 * newest.  It runs in a KeyedProcessFunction with the same key selector, heap ValueState, boundary rule (emit T < ts
 * before adding ts) and end-of-input drain as RowStackWindow, so flink-perwindow-pf and flink-abax differ only in the
 * window algorithm, and flink-perwindow (Flink's SlidingEventTimeWindows) differs from flink-perwindow-pf only in
 * Flink's WindowOperator (per-window state entries, TimeWindow objects and timers).
 *
 * A Flink POJO (public fields, public no-argument constructor) for the heap state backend without the Kryo fallback.
 */
public class PerWindowRing {
  public long w, slide, next, lastTs;
  public int n, k, head;
  public double[] m, tm, s2m;  // m: k instances of n XF mantissas
  public long[] e, te, s2e;    // the exponents
  public long windows;

  public PerWindowRing() {}

  public static PerWindowRing create(AbaxAutomaton A, long w, long slide) {
    PerWindowRing s = new PerWindowRing();
    s.w = w; s.slide = slide; s.next = slide; s.lastTs = 0;
    s.n = A.n; s.k = (int) ((w + slide - 1) / slide); s.head = 0;
    s.m = new double[s.k * s.n]; s.e = new long[s.k * s.n];
    for (int i = 0; i < s.k; ++i) s.m[i * s.n + A.init] = 1.0;
    s.tm = new double[s.n]; s.te = new long[s.n];
    s.s2m = new double[2]; s.s2e = new long[2];
    return s;
  }

  /** PerWindowQuery::on_event: emits every boundary T < ts, then steps the instances that contain ts. */
  public final void onEvent(AbaxAutomaton A, long packed, RowStackWindow.Emit out) {
    final long ts = packed >>> 8;
    while (next < ts) {
      flush(A, out);
      next += slide;
    }
    final int sym = (int) (packed & 0xff);
    if (sym == 0xff) return;
    lastTs = ts;
    long T = next;
    int slot = head;
    for (int j = 0; j < k && T < ts + w; ++j, T += slide) {
      A.stepRow(sym, m, e, slot * n, tm, te);
      if (++slot == k) slot = 0;
    }
  }

  /** End of input (as RowStackWindow.drain): every window that still contains an event, then the first empty one. */
  public final void drain(AbaxAutomaton A, RowStackWindow.Emit out) {
    while (next < lastTs + w) {
      flush(A, out);
      next += slide;
    }
    flush(A, out);
    next += slide;
  }

  private void flush(AbaxAutomaton A, RowStackWindow.Emit out) {
    final int off = head * n;
    ++windows;
    out.emit(next, A.finalSumLog2(m, e, off, s2m, s2e));
    for (int j = 0; j < n; ++j) { m[off + j] = 0.0; e[off + j] = 0; }  // recycle as the newest instance
    m[off + A.init] = 1.0;
    if (++head == k) head = 0;
  }
}
