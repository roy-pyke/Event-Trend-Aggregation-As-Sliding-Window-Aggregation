/**
 * Abax's window operator state: the driver WindowQuery of src/abax/drivers.hpp (WITHIN w SLIDE slide: at every
 * boundary T = slide, 2 slide, ... report the matches contained in (T - w, T]) over the engine RowStack of
 * src/abax/engines.hpp (structure-aware two-stacks: back matrix updated by column operations, front stack of
 * initial-state rows of the chunk being evicted plus one suffix matrix per chunk of B events, flip when the front is
 * empty).  A faithful port: same data layout, same operation order, same chunk size rule, XF numbers (Xf.java).
 *
 * The class is a Flink POJO (public fields, public no-argument constructor) so that it can live in a ValueState of the
 * heap state backend without the Kryo fallback.
 */
public class RowStackWindow {
  // ---- WindowQuery
  public long w, slide, next;
  public long[] win = new long[16];  // ring of buffered relevant events, packed (ts << 8) | sym (drivers.hpp WinEntry)
  public long winHead, winTail;
  public long windows;
  // ---- RowStack
  public int n, nn, chunk, B;
  public byte[] syms = new byte[16];  // ring of symbols addressed by absolute sequence numbers (SymBuffer)
  public long symHead, symTail;
  public long flo;
  public int flen, fpos;
  public double[] backM, gM, matsM, rowsM, ansM, e0M, tmpM, s2M;
  public long[] backE, gE, matsE, rowsE, ansE, e0E, tmpE, s2E;
  public boolean topIsRows;  // top_ points into rows_ (at topOff) or to e0_
  public int topOff;

  public RowStackWindow() {}

  public static RowStackWindow create(AbaxAutomaton A, long w, long slide, int chunk) {
    RowStackWindow s = new RowStackWindow();
    s.w = w; s.slide = slide; s.next = slide;
    s.n = A.n; s.nn = A.n * A.n; s.chunk = chunk; s.B = Math.max(chunk, 1);
    s.backM = new double[s.nn]; s.backE = new long[s.nn];
    s.gM = new double[s.nn]; s.gE = new long[s.nn];
    s.matsM = new double[0]; s.matsE = new long[0];
    s.rowsM = new double[0]; s.rowsE = new long[0];
    s.ansM = new double[s.n]; s.ansE = new long[s.n];
    s.e0M = new double[s.n]; s.e0E = new long[s.n];
    s.tmpM = new double[s.nn]; s.tmpE = new long[s.nn];
    s.s2M = new double[2]; s.s2E = new long[2];
    A.setIdentity(s.backM, s.backE, 0);
    s.resetTop(A);
    System.arraycopy(s.e0M, 0, s.ansM, 0, s.n);
    System.arraycopy(s.e0E, 0, s.ansE, 0, s.n);
    return s;
  }

  public interface Emit { void emit(long T, double log2count); }

  // ------------------------------------------------------------------ WindowQuery (drivers.hpp)
  /** Emits every boundary T < ts, then adds the event (packed (ts << 8) | sym; sym 255 = irrelevant). */
  public final void onEvent(AbaxAutomaton A, long packed, Emit out) {
    final long ts = packed >>> 8;
    while (next < ts) {
      flush(A, next, out);
      next += slide;
    }
    final int sym = (int) (packed & 0xff);
    if (sym == 0xff) return;
    push(A, sym);
    if (winTail - winHead == win.length) win = growLong(win, winHead, winTail);
    win[(int) (winTail++ & (win.length - 1))] = packed;
  }

  /** WindowQuery::finish: every boundary T <= lastTs. */
  public final void finish(AbaxAutomaton A, long lastTs, Emit out) {
    while (next <= lastTs) {
      flush(A, next, out);
      next += slide;
    }
  }

  /** End of input without a known end of the stream: boundaries until the window is empty (the last non-empty one
   * and the first empty one), i.e. every window that still contains an event. */
  public final void drain(AbaxAutomaton A, Emit out) {
    while (winTail > winHead) {
      flush(A, next, out);
      next += slide;
    }
  }

  private void flush(AbaxAutomaton A, long T, Emit out) {
    while (winTail > winHead && (win[(int) (winHead & (win.length - 1))] >>> 8) + w <= T) {  // event outside (T - w, T]
      pop(A);
      ++winHead;
    }
    ++windows;
    out.emit(T, A.finalSumLog2(ansM, ansE, 0, s2M, s2E));
  }

  // ------------------------------------------------------------------ RowStack (engines.hpp)
  private void push(AbaxAutomaton A, int c) {
    if (symTail - symHead == syms.length) syms = growByte(syms, symHead, symTail);
    syms[(int) (symTail++ & (syms.length - 1))] = (byte) c;
    A.mulRight(c, backM, backE, 0, tmpM, tmpE);
    A.stepRow(c, ansM, ansE, 0, tmpM, tmpE);
  }

  private void pop(AbaxAutomaton A) {
    if (fpos == flen) flip(A);
    ++symHead;
    ++fpos;
    if (fpos == flen) {
      resetTop(A);
    } else {
      if (fpos % B == 0) loadChunk(A, fpos / B);
      topIsRows = true;
      topOff = (fpos % B) * n;
    }
    if (topIsRows) A.rowTimes(rowsM, rowsE, topOff, backM, backE, 0, ansM, ansE, 0);
    else A.rowTimes(e0M, e0E, 0, backM, backE, 0, ansM, ansE, 0);
  }

  private int sym(long seq) { return syms[(int) (seq & (syms.length - 1))]; }

  private void resetTop(AbaxAutomaton A) {
    for (int j = 0; j < n; ++j) { e0M[j] = 0.0; e0E[j] = 0; }
    e0M[A.init] = 1.0;
    topIsRows = false;
    topOff = 0;
  }

  static int chunkSize(int chunk, int n, long len) {
    if (chunk > 0) return chunk;
    final double target = Math.sqrt((double) n * (double) len);
    long b = (long) target;
    while (b * b < (long) n * len) ++b;
    return (int) Math.max(b, 64);  // kMinChunk
  }

  // the back part [head, tail) becomes the new front
  private void flip(AbaxAutomaton A) {
    flo = symHead;
    flen = (int) (symTail - symHead);
    fpos = 0;
    B = chunkSize(chunk, n, flen);
    final int nchunks = (flen + B - 1) / B;
    if (matsM.length < nchunks * nn) { matsM = java.util.Arrays.copyOf(matsM, nchunks * nn); matsE = java.util.Arrays.copyOf(matsE, nchunks * nn); }
    final int rowsNeed = Math.min(flen, B) * n;
    if (rowsM.length < rowsNeed) { rowsM = java.util.Arrays.copyOf(rowsM, rowsNeed); rowsE = java.util.Arrays.copyOf(rowsE, rowsNeed); }
    A.setIdentity(gM, gE, 0);
    final int r0 = A.init * n;
    for (int i = flen; i-- > 0;) {
      A.mulLeft(sym(flo + i), gM, gE, 0, tmpM, tmpE);
      if (i < B) {
        System.arraycopy(gM, r0, rowsM, i * n, n);
        System.arraycopy(gE, r0, rowsE, i * n, n);
      } else if (i % B == 0) {
        System.arraycopy(gM, 0, matsM, (i / B) * nn, nn);
        System.arraycopy(gE, 0, matsE, (i / B) * nn, nn);
      }
    }
    A.setIdentity(backM, backE, 0);
    topIsRows = true;
    topOff = 0;
  }

  // rows of chunk j (j >= 1) from the suffix matrix of chunk j+1
  private void loadChunk(AbaxAutomaton A, int j) {
    final int lo = j * B, hi = Math.min(flen, lo + B);
    if (hi == flen) A.setIdentity(gM, gE, 0);
    else { System.arraycopy(matsM, (j + 1) * nn, gM, 0, nn); System.arraycopy(matsE, (j + 1) * nn, gE, 0, nn); }
    final int r0 = A.init * n;
    for (int i = hi; i-- > lo;) {
      A.mulLeft(sym(flo + i), gM, gE, 0, tmpM, tmpE);
      System.arraycopy(gM, r0, rowsM, (i - lo) * n, n);
      System.arraycopy(gE, r0, rowsE, (i - lo) * n, n);
    }
  }

  // ------------------------------------------------------------------ rings (capacity a power of two)
  private static long[] growLong(long[] a, long head, long tail) {
    long[] b = new long[a.length * 2];
    for (long s = head; s < tail; ++s) b[(int) (s & (b.length - 1))] = a[(int) (s & (a.length - 1))];
    return b;
  }

  private static byte[] growByte(byte[] a, long head, long tail) {
    byte[] b = new byte[a.length * 2];
    for (long s = head; s < tail; ++s) b[(int) (s & (b.length - 1))] = a[(int) (s & (a.length - 1))];
    return b;
  }
}
