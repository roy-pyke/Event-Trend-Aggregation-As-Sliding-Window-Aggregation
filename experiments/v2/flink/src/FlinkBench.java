import java.io.BufferedOutputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryPoolMXBean;
import java.lang.management.MemoryType;
import java.lang.management.ThreadMXBean;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Collection;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

import org.apache.flink.api.common.eventtime.WatermarkStrategy;
import org.apache.flink.api.common.functions.AggregateFunction;
import org.apache.flink.api.common.state.ValueState;
import org.apache.flink.api.common.state.ValueStateDescriptor;
import org.apache.flink.api.common.typeinfo.TypeInformation;
import org.apache.flink.api.common.typeinfo.Types;
import org.apache.flink.api.java.functions.NullByteKeySelector;
import org.apache.flink.api.java.tuple.Tuple2;
import org.apache.flink.configuration.Configuration;
import org.apache.flink.runtime.state.hashmap.HashMapStateBackend;
import org.apache.flink.runtime.util.EnvironmentInformation;
import org.apache.flink.streaming.api.datastream.DataStream;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.streaming.api.functions.KeyedProcessFunction;
import org.apache.flink.streaming.api.functions.sink.RichSinkFunction;
import org.apache.flink.streaming.api.functions.source.RichSourceFunction;
import org.apache.flink.streaming.api.functions.windowing.AllWindowFunction;
import org.apache.flink.streaming.api.windowing.assigners.SlidingEventTimeWindows;
import org.apache.flink.streaming.api.windowing.assigners.WindowAssigner;
import org.apache.flink.streaming.api.windowing.time.Time;
import org.apache.flink.streaming.api.windowing.windows.TimeWindow;
import org.apache.flink.util.Collector;

/**
 * End-to-end comparison inside Apache Flink (local mode, parallelism 1) of one query WITHIN tau SLIDE slide over an
 * ABXS stream (bench/v2_common.hpp), with two implementations on the same pipeline
 *     source (in-memory, packed (ts << 8) | sym) -> timestamps/watermarks (forMonotonousTimestamps) -> filter
 *     (relevant event types) -> [one partition] -> window operator -> checksum sink
 *   engine=perwindow  Flink's own SlidingEventTimeWindows (windowAll): every event is added to the k = tau/slide
 *                     windows it belongs to; AggregateFunction with the per-window vector of automaton-state counts,
 *                     c <- c (I + T_c)  (per-window counters, GRETA/COGRA-style, in Flink's WindowOperator);
 *   engine=perwindow-pf  the same per-window algorithm (drivers.hpp PerWindowQuery, PerWindowRing.java) as a
 *                     KeyedProcessFunction on the operator footing of engine=abax (no WindowOperator overhead);
 *   engine=abax       Abax's algorithm as one KeyedProcessFunction on a constant key (NullByteKeySelector, the key
 *                     selector windowAll uses itself): WindowQuery + RowStack of src/abax (RowStackWindow.java);
 *   engine=java-rowstack  the same RowStackWindow in a plain loop without Flink (port check only).
 * Windows are (T - tau, T] at T = multiples of slide (drivers.hpp); in Flink this is SlidingEventTimeWindows with
 * offset (1 - tau) mod slide (= 1 when slide divides tau): [T - tau + 1, T + 1), maxTimestamp = T.  Counts are XF
 * numbers (Xf.java); results are log2 counts.
 * Timing follows bench_v2 Steady: the steady clock starts at the first check (every 4,096 source events) at which the
 * event timestamp is >= first_ts + tau + slide, after the operator has caught up with the source (the events queued
 * in the network buffers are processed untimed, so that the pipeline is empty when the clock starts, as in bench_v2);
 * the source stops after budget seconds of steady time (or fill_cap seconds without a full window: "unfilled"), and
 * the run ends when the sink has received every result (sink close): the final drain is timed and counted.
 * A warm-up job (same pipeline, warmup seconds) runs first in the same JVM so that the measured job runs JIT-compiled.
 * Output: one JSON line on stdout.  usage: FlinkBench key=value ...  (see main)
 */
public class FlinkBench {
  // ------------------------------------------------------------------ the stream (loaded once per JVM, not timed)
  static long[] PACKED;  // (ts << 8) | sym, sym 255 = irrelevant
  static int N, RELEVANT;
  static int[] RELAT;    // RELAT[j] = relevant events among the first 4096 j (the source's clock checks)

  static void loadStream(String path, long limit, AbaxAutomaton A) throws IOException {
    try (RandomAccessFile f = new RandomAccessFile(path, "r"); FileChannel ch = f.getChannel()) {
      MappedByteBuffer hb = ch.map(FileChannel.MapMode.READ_ONLY, 0, 24);
      hb.order(ByteOrder.LITTLE_ENDIAN);
      byte[] magic = new byte[4];
      hb.get(magic);
      if (!new String(magic, "US-ASCII").equals("ABXS") || hb.getInt() != 1) throw new IOException("bad stream file " + path);
      final long count = hb.getLong();
      final int n = (int) Math.min(count, limit);
      ByteBuffer tsb = ch.map(FileChannel.MapMode.READ_ONLY, 24, 8L * n).order(ByteOrder.LITTLE_ENDIAN);
      ByteBuffer tyb = ch.map(FileChannel.MapMode.READ_ONLY, 24 + 8L * count, n);
      PACKED = new long[n];
      N = n;
      RELEVANT = 0;
      RELAT = new int[(n >>> 12) + 1];
      long prev = Long.MIN_VALUE;
      for (int i = 0; i < n; ++i) {
        if ((i & 0xfff) == 0) RELAT[i >>> 12] = RELEVANT;
        final long ts = tsb.getLong();
        if (ts < prev) throw new IOException("stream not time-ordered at event " + i);
        if (ts >= (1L << 56)) throw new IOException("timestamp exceeds 56 bits");
        prev = ts;
        final int s = A.symOf[tyb.get() & 0xff];
        if (s >= 0) ++RELEVANT;
        PACKED[i] = (ts << 8) | (s < 0 ? 0xff : s);
      }
      if ((n & 0xfff) == 0) RELAT[n >>> 12] = RELEVANT;
    }
  }

  static final ThreadMXBean THREADS = ManagementFactory.getThreadMXBean();

  static final com.sun.management.OperatingSystemMXBean OS = (com.sun.management.OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();

  static long threadCpu() { return THREADS.isCurrentThreadCpuTimeSupported() ? THREADS.getCurrentThreadCpuTime() : -1; }

  // ------------------------------------------------------------------ measurement (local mode: one JVM)
  static final class Meter {
    static volatile long t0, tw, tEnd, lastTs;
    static volatile int iw, processed;
    static volatile boolean truncated, unfilled;
    static volatile long windows, checked, nonzero;
    static volatile double digest, maxLog2;
    /** Relevant events the window operator has taken in (single writer: the operator thread; lazySet per element). */
    static final AtomicLong OP_SEEN = new AtomicLong();
    static volatile long inflight;  // relevant events queued in front of the operator when the source reached iw
    // CPU times (ns) at the clock start tw and at the end: process, source task thread, operator task thread
    static volatile long opThread, cpuTw, srcCpuTw, opCpuTw, cpuEnd, srcCpuEnd, opCpuEnd;
    static volatile double startDrain;             // seconds the source waited at iw for the operator to catch up

    static void reset() {
      t0 = 0; tw = -1; tEnd = 0; lastTs = Long.MAX_VALUE; iw = 0; processed = 0; truncated = false; unfilled = false;
      windows = 0; checked = 0; nonzero = 0; digest = 0; maxLog2 = Double.NEGATIVE_INFINITY;
      OP_SEEN.set(0); inflight = -1; startDrain = 0;
      opThread = -1; cpuTw = -1; srcCpuTw = -1; opCpuTw = -1; cpuEnd = -1; srcCpuEnd = -1; opCpuEnd = -1;
    }
  }

  /** Emits the in-memory stream; implements the steady-state clock of bench_v2 (Steady::stop every 4,096 events). */
  public static class BenchSource extends RichSourceFunction<Long> {
    private final long warmTs;
    private final double budget, fillCap;
    private final boolean barrier;  // false for the warm-up job (no clean clock needed there)
    private volatile boolean running = true;

    BenchSource(long tau, long slide, double budget, double fillCap, boolean barrier) {
      this.barrier = barrier;
      this.warmTs = (N == 0 ? 0 : PACKED[0] >>> 8) + tau + slide;
      this.budget = budget;
      this.fillCap = fillCap;
    }

    @Override
    public void run(SourceContext<Long> ctx) {
      final Object lock = ctx.getCheckpointLock();
      final long[] ev = PACKED;
      final int n = N;
      final long t0 = System.nanoTime();
      Meter.t0 = t0;
      long tw = -1;
      int i = 0;
      while (i < n && running) {
        final int end = Math.min(n, (i | 0xfff) + 1);  // up to the next check, one lock acquisition per batch
        synchronized (lock) {
          for (; i < end; ++i) ctx.collect(ev[i]);
        }
        if ((end & 0xfff) == 0) {  // bench_v2: check after event end-1 with (end-1) & 0xfff == 0xfff
          final long now = System.nanoTime();
          if (tw < 0) {
            if ((ev[end - 1] >>> 8) >= warmTs) {
              // Start the clock with an empty pipeline, as bench_v2's synchronous loop does: up to a set of network
              // buffers of events is still queued in front of the operator; wait (untimed, outside the lock) until
              // the operator has taken in every relevant event emitted so far, so that each event processed in the
              // timed interval is also counted (steady_events = processed - iw).
              final long target = RELAT[end >>> 12];
              Meter.inflight = target - Meter.OP_SEEN.get();
              while (barrier && Meter.OP_SEEN.get() < target && running) Thread.onSpinWait();
              final long t1 = System.nanoTime();
              Meter.startDrain = (t1 - now) * 1e-9;
              tw = t1;
              Meter.cpuTw = OS.getProcessCpuTime();
              Meter.srcCpuTw = threadCpu();
              final long ot = Meter.opThread;
              Meter.opCpuTw = ot >= 0 ? THREADS.getThreadCpuTime(ot) : -1;
              Meter.tw = t1;
              Meter.iw = end;
            } else if ((now - t0) * 1e-9 > fillCap) {
              Meter.unfilled = true;
              Meter.truncated = true;
              break;
            }
          } else if ((now - tw) * 1e-9 > budget) {
            Meter.truncated = true;
            break;
          }
        }
      }
      Meter.processed = i;
      Meter.srcCpuEnd = threadCpu();
      Meter.lastTs = i == 0 ? 0 : ev[i - 1] >>> 8;
    }

    @Override
    public void cancel() { running = false; }
  }

  /** Window answers: checksum (bench_v2 account(): digest over the windows with a non-zero count) of the boundaries
   * bench_v2 mode=window reports: slide <= T <= last processed timestamp for a complete run (finish()), and
   * slide <= T < last processed timestamp for a truncated one (no finish()).  windows = results the operator emitted
   * (including the ones outside that range; flink-perwindow emits no empty windows), windows_checked = the boundaries
   * in that range, which is what bench_v2 reports as windows (bench_v2 also counts the empty ones).  Optional dump in
   * the format of bench_v2 dump= (u64 T, u32 key = 0, f64 log2 count). */
  public static class ResultSink extends RichSinkFunction<Tuple2<Long, Double>> {
    private final long slide;
    private final String dumpPath;
    private transient OutputStream dump;
    private transient ByteBuffer rec;
    private long windows, checked, nonzero;
    private double digest, maxLog2 = Double.NEGATIVE_INFINITY;

    ResultSink(long slide, String dumpPath) { this.slide = slide; this.dumpPath = dumpPath; }

    @Override
    public void open(Configuration parameters) throws IOException {
      Meter.opThread = Thread.currentThread().getId();  // the sink is chained to the window operator: its task thread
      if (dumpPath != null) {
        dump = new BufferedOutputStream(new FileOutputStream(dumpPath), 1 << 16);
        rec = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN);
      }
    }

    @Override
    public void invoke(Tuple2<Long, Double> r, Context ctx) throws IOException {
      ++windows;
      final long T = r.f0;
      final double l = r.f1;
      // T >= lastTs reaches the sink only after the source has finished (watermark Long.MAX_VALUE, end-of-input
      // timer), by which time lastTs and truncated are set (see STATUS.md)
      final long lt = Meter.lastTs;
      if (T < slide || T > lt || (T == lt && Meter.truncated)) return;
      ++checked;
      if (l != Double.NEGATIVE_INFINITY) {
        ++nonzero;
        digest += l < 40 ? Math.log(1.0 + Math.pow(2.0, l)) / Math.log(2.0) : l;
        if (l > maxLog2) maxLog2 = l;
      }
      if (dump != null) {
        rec.clear();
        rec.putLong(T).putInt(0).putDouble(l);
        dump.write(rec.array(), 0, 20);
      }
    }

    @Override
    public void close() throws IOException {
      Meter.tEnd = System.nanoTime();
      Meter.opCpuEnd = threadCpu();
      Meter.cpuEnd = OS.getProcessCpuTime();
      if (dump != null) dump.close();
      Meter.windows = windows; Meter.checked = checked; Meter.nonzero = nonzero; Meter.digest = digest; Meter.maxLog2 = maxLog2;
    }
  }

  // ------------------------------------------------------------------ (a) Flink sliding windows, per-window counters
  public static class CountVector {  // accumulator (Flink POJO): XF counts of the automaton states
    public double[] m;
    public long[] e;
    public CountVector() {}
  }

  public static class PerWindowAgg implements AggregateFunction<Long, CountVector, Double> {
    private final AbaxAutomaton A;
    private transient double[] tm, s2m;
    private transient long[] te, s2e;

    PerWindowAgg(AbaxAutomaton A) { this.A = A; }

    @Override
    public CountVector createAccumulator() {
      CountVector c = new CountVector();
      c.m = new double[A.n];
      c.e = new long[A.n];
      c.m[A.init] = 1.0;
      return c;
    }

    @Override
    public CountVector add(Long v, CountVector c) {
      if (tm == null) { tm = new double[A.n]; te = new long[A.n]; }
      A.stepRow((int) (v & 0xff), c.m, c.e, 0, tm, te);
      return c;
    }

    @Override
    public Double getResult(CountVector c) {
      if (s2m == null) { s2m = new double[2]; s2e = new long[2]; }
      return A.finalSumLog2(c.m, c.e, 0, s2m, s2e);
    }

    @Override
    public CountVector merge(CountVector a, CountVector b) {
      throw new UnsupportedOperationException("sliding windows never merge");
    }
  }

  /** SlidingEventTimeWindows that also publishes how many elements the WindowOperator has taken in (it calls
   * assignWindows once per element) for the source's clock-start barrier; window assignment is unchanged. */
  public static class CountingSlidingWindows extends SlidingEventTimeWindows {
    private static final long serialVersionUID = 1L;
    private transient long seen;

    CountingSlidingWindows(long size, long slide, long offset) { super(size, slide, offset); }

    @Override
    public Collection<TimeWindow> assignWindows(Object element, long ts, WindowAssigner.WindowAssignerContext ctx) {
      Meter.OP_SEEN.lazySet(++seen);
      return super.assignWindows(element, ts, ctx);
    }
  }

  public static class WindowEnd implements AllWindowFunction<Double, Tuple2<Long, Double>, TimeWindow> {
    private final Tuple2<Long, Double> out = new Tuple2<>();

    @Override
    public void apply(TimeWindow w, Iterable<Double> values, Collector<Tuple2<Long, Double>> c) {
      out.f0 = w.maxTimestamp();  // = T for windows [T - tau + 1, T + 1)
      out.f1 = values.iterator().next();
      c.collect(out);
    }
  }

  // ------------------------------------------------------------------ (b) Abax (WindowQuery + RowStack) as an operator
  public static class AbaxFunction extends KeyedProcessFunction<Byte, Long, Tuple2<Long, Double>> implements RowStackWindow.Emit {
    private final AbaxAutomaton A;
    private final long tau, slide;
    private final int chunk;
    private transient ValueState<RowStackWindow> state;
    private transient Collector<Tuple2<Long, Double>> out;
    private transient long seen;
    private final Tuple2<Long, Double> res = new Tuple2<>();

    AbaxFunction(AbaxAutomaton A, long tau, long slide, int chunk) { this.A = A; this.tau = tau; this.slide = slide; this.chunk = chunk; }

    @Override
    public void open(Configuration parameters) {
      state = getRuntimeContext().getState(new ValueStateDescriptor<>("abax", TypeInformation.of(RowStackWindow.class)));
    }

    @Override
    public void processElement(Long v, Context ctx, Collector<Tuple2<Long, Double>> o) throws IOException {
      Meter.OP_SEEN.lazySet(++seen);
      RowStackWindow st = state.value();  // heap state backend: the live object, updated in place
      if (st == null) {
        st = RowStackWindow.create(A, tau, slide, chunk);
        state.update(st);
        ctx.timerService().registerEventTimeTimer(Long.MAX_VALUE);  // end of input
      }
      out = o;
      st.onEvent(A, v, this);  // in-order input (forMonotonousTimestamps): boundaries T < ts are final
    }

    @Override
    public void onTimer(long ts, OnTimerContext ctx, Collector<Tuple2<Long, Double>> o) throws IOException {
      out = o;
      state.value().drain(A, this);
    }

    @Override
    public void emit(long T, double l) {
      res.f0 = T;
      res.f1 = l;
      out.collect(res);
    }
  }

  // ------------------------------------------------------------------ (a') per-window counters in a ProcessFunction
  /** The per-window algorithm (drivers.hpp PerWindowQuery, PerWindowRing.java) on exactly the operator footing of
   * AbaxFunction: same key selector, heap ValueState, boundary rule and end-of-input timer, no WindowOperator. */
  public static class PerWindowFunction extends KeyedProcessFunction<Byte, Long, Tuple2<Long, Double>> implements RowStackWindow.Emit {
    private final AbaxAutomaton A;
    private final long tau, slide;
    private transient ValueState<PerWindowRing> state;
    private transient Collector<Tuple2<Long, Double>> out;
    private transient long seen;
    private final Tuple2<Long, Double> res = new Tuple2<>();

    PerWindowFunction(AbaxAutomaton A, long tau, long slide) { this.A = A; this.tau = tau; this.slide = slide; }

    @Override
    public void open(Configuration parameters) {
      state = getRuntimeContext().getState(new ValueStateDescriptor<>("perwindow", TypeInformation.of(PerWindowRing.class)));
    }

    @Override
    public void processElement(Long v, Context ctx, Collector<Tuple2<Long, Double>> o) throws IOException {
      Meter.OP_SEEN.lazySet(++seen);
      PerWindowRing st = state.value();
      if (st == null) {
        st = PerWindowRing.create(A, tau, slide);
        state.update(st);
        ctx.timerService().registerEventTimeTimer(Long.MAX_VALUE);  // end of input
      }
      out = o;
      st.onEvent(A, v, this);
    }

    @Override
    public void onTimer(long ts, OnTimerContext ctx, Collector<Tuple2<Long, Double>> o) throws IOException {
      out = o;
      state.value().drain(A, this);
    }

    @Override
    public void emit(long T, double l) {
      res.f0 = T;
      res.f1 = l;
      out.collect(res);
    }
  }

  // ------------------------------------------------------------------ job
  static Configuration flinkConf() {
    Configuration conf = new Configuration();
    conf.setString("taskmanager.numberOfTaskSlots", "1");
    conf.setString("taskmanager.memory.managed.size", "64m");  // heap state backend: managed memory unused
    return conf;
  }

  static void runJob(String engine, AbaxAutomaton A, long tau, long slide, double budget, double fillCap, String dump, int chunk, boolean barrier) throws Exception {
    Meter.reset();
    StreamExecutionEnvironment env = StreamExecutionEnvironment.createLocalEnvironment(1, flinkConf());
    env.setParallelism(1);
    env.setMaxParallelism(1);
    env.getConfig().enableObjectReuse();
    env.getConfig().disableGenericTypes();  // any Kryo fallback is an error
    env.setStateBackend(new HashMapStateBackend());
    env.getConfig().setAutoWatermarkInterval(200);
    DataStream<Long> in = env.addSource(new BenchSource(tau, slide, budget, fillCap, barrier), "abxs", Types.LONG)
        .assignTimestampsAndWatermarks(WatermarkStrategy.<Long>forMonotonousTimestamps().withTimestampAssigner((v, prev) -> v >>> 8))
        .filter(v -> (v & 0xff) != 0xff);
    DataStream<Tuple2<Long, Double>> res;
    if (engine.equals("perwindow")) {
      // windows [start, start + tau) with start = offset (mod slide); maxTimestamp = start + tau - 1 must be a
      // multiple of slide (bench_v2 boundaries T): offset = 1 - tau (mod slide), = 1 when slide divides tau
      res = in.windowAll(new CountingSlidingWindows(tau, slide, Math.floorMod(1 - tau, slide)))
          .aggregate(new PerWindowAgg(A), new WindowEnd(), TypeInformation.of(CountVector.class), Types.TUPLE(Types.LONG, Types.DOUBLE));
    } else if (engine.equals("perwindow-pf")) {
      res = in.keyBy(new NullByteKeySelector<Long>(), Types.BYTE).process(new PerWindowFunction(A, tau, slide), Types.TUPLE(Types.LONG, Types.DOUBLE));
    } else if (engine.equals("abax")) {
      res = in.keyBy(new NullByteKeySelector<Long>(), Types.BYTE).process(new AbaxFunction(A, tau, slide, chunk), Types.TUPLE(Types.LONG, Types.DOUBLE));
    } else {
      throw new IllegalArgumentException("engine=perwindow|perwindow-pf|abax|java-rowstack");
    }
    res.addSink(new ResultSink(slide, dump)).name("checksum");
    env.execute("abax-" + engine);
  }

  /** The port without Flink: bench_v2 mode=window driver loop (finish at the last event when not truncated). */
  static void runPlain(AbaxAutomaton A, long tau, long slide, double budget, double fillCap, String dump, int chunk) throws Exception {
    Meter.reset();
    final ResultSink sink = new ResultSink(slide, dump);
    sink.open(null);
    final Tuple2<Long, Double> t = new Tuple2<>();
    final RowStackWindow st = RowStackWindow.create(A, tau, slide, chunk);
    final RowStackWindow.Emit em = (T, l) -> { t.f0 = T; t.f1 = l; try { sink.invoke(t, null); } catch (IOException ex) { throw new RuntimeException(ex); } };
    final long warmTs = (N == 0 ? 0 : PACKED[0] >>> 8) + tau + slide;
    final long t0 = System.nanoTime();
    Meter.t0 = t0;
    long tw = -1;
    int i = 0;
    for (; i < N; ++i) {
      st.onEvent(A, PACKED[i], em);
      if ((i & 0xfff) == 0xfff) {
        final long now = System.nanoTime();
        if (tw < 0) {
          if ((PACKED[i] >>> 8) >= warmTs) { tw = now; Meter.tw = now; Meter.iw = i + 1; }
          else if ((now - t0) * 1e-9 > fillCap) { Meter.unfilled = true; Meter.truncated = true; ++i; break; }
        } else if ((now - tw) * 1e-9 > budget) { Meter.truncated = true; ++i; break; }
      }
    }
    Meter.processed = i;
    Meter.lastTs = i == 0 ? 0 : PACKED[i - 1] >>> 8;
    if (!Meter.truncated) st.finish(A, N == 0 ? 0 : PACKED[N - 1] >>> 8, em);
    sink.close();
  }

  static String num(double v) {
    if (Double.isNaN(v) || Double.isInfinite(v)) return "-1";
    return String.format(Locale.ROOT, "%.9g", v);
  }

  static String num17(double v) {  // exact (bench_v2 prints %.9g)
    if (Double.isNaN(v) || Double.isInfinite(v)) return "-1";
    return String.format(Locale.ROOT, "%.17g", v);
  }

  static double cpuD(long a, long b) { return a < 0 || b < 0 ? -1 : (b - a) * 1e-9; }

  static String q(String s) { return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\""; }

  public static void main(String[] argv) throws Exception {
    Map<String, String> a = new HashMap<>();
    for (String s : argv) {
      int k = s.indexOf('=');
      if (k < 0) throw new IllegalArgumentException("argument " + s + ": expected key=value");
      a.put(s.substring(0, k), s.substring(k + 1));
    }
    final String engine = a.getOrDefault("engine", "abax");
    final AbaxAutomaton A = AbaxAutomaton.load(a.get("automaton"));
    final long tau = Long.parseLong(a.get("tau")), slide = Long.parseLong(a.getOrDefault("slide", "1"));
    final double budget = Double.parseDouble(a.getOrDefault("budget", "1e18"));
    final double fillCap = Double.parseDouble(a.getOrDefault("fill_cap", "30"));
    final double warmup = Double.parseDouble(a.getOrDefault("warmup", "5"));
    final int chunk = Integer.parseInt(a.getOrDefault("chunk", "0"));
    final String dump = a.get("dump");
    if (slide <= 0 || tau <= 0 || slide > tau) throw new IllegalArgumentException("need 0 < slide <= tau");
    final long l0 = System.nanoTime();
    loadStream(a.get("stream"), Long.parseLong(a.getOrDefault("limit", "" + Long.MAX_VALUE)), A);
    final double loadS = (System.nanoTime() - l0) * 1e-9;
    final boolean plain = engine.equals("java-rowstack");
    final long w0 = System.nanoTime();
    if (warmup > 0) {
      if (plain) runPlain(A, tau, slide, warmup, warmup, null, chunk);
      else runJob(engine, A, tau, slide, warmup, warmup, null, chunk, false);
    }
    final double warmS = (System.nanoTime() - w0) * 1e-9;
    System.gc();
    for (MemoryPoolMXBean p : ManagementFactory.getMemoryPoolMXBeans()) p.resetPeakUsage();
    long gc0 = 0;
    for (GarbageCollectorMXBean g : ManagementFactory.getGarbageCollectorMXBeans()) gc0 += Math.max(0, g.getCollectionTime());
    final long c0 = OS.getProcessCpuTime();
    final long j0 = System.nanoTime();
    if (plain) runPlain(A, tau, slide, budget, fillCap, dump, chunk);
    else runJob(engine, A, tau, slide, budget, fillCap, dump, chunk, true);
    final double jobS = (System.nanoTime() - j0) * 1e-9;
    final double cpuS = c0 < 0 ? -1 : (OS.getProcessCpuTime() - c0) * 1e-9;
    long gc1 = 0;
    for (GarbageCollectorMXBean g : ManagementFactory.getGarbageCollectorMXBeans()) gc1 += Math.max(0, g.getCollectionTime());
    long peak = 0;
    for (MemoryPoolMXBean p : ManagementFactory.getMemoryPoolMXBeans())
      if (p.getType() == MemoryType.HEAP) peak += p.getPeakUsage().getUsed();

    final double seconds = (Meter.tEnd - Meter.t0) * 1e-9;
    final int processed = Meter.processed;
    double steadyS = 0;
    long steadyEv = 0;
    if (Meter.tw >= 0 && processed > Meter.iw) { steadyS = (Meter.tEnd - Meter.tw) * 1e-9; steadyEv = processed - Meter.iw; }
    final double thrAll = processed / Math.max(1e-12, seconds);
    final double thr = steadyEv > 0 && steadyS > 0 ? steadyEv / steadyS : thrAll;
    final String fv = EnvironmentInformation.getVersion();
    StringBuilder sb = new StringBuilder();
    sb.append("{\"bench\":\"flink\",\"engine\":").append(q(engine)).append(",\"regex\":").append(q(A.regex))
        .append(",\"tau\":").append(tau).append(",\"slide\":").append(slide).append(",\"k\":").append((tau + slide - 1) / slide)
        .append(",\"states\":").append(A.n).append(",\"events\":").append(N).append(",\"relevant\":").append(RELEVANT)
        .append(",\"processed\":").append(processed).append(",\"truncated\":").append(Meter.truncated).append(",\"unfilled\":").append(Meter.unfilled)
        .append(",\"seconds\":").append(num(seconds)).append(",\"steady_seconds\":").append(num(steadyS)).append(",\"steady_events\":").append(steadyEv)
        .append(",\"throughput\":").append(num(thr)).append(",\"throughput_all\":").append(num(thrAll))
        .append(",\"windows\":").append(Meter.windows).append(",\"windows_checked\":").append(Meter.checked).append(",\"windows_nonzero\":").append(Meter.nonzero)
        .append(",\"digest\":").append(num17(Meter.digest)).append(",\"max_log2\":").append(num(Meter.maxLog2)).append(",\"last_ts\":").append(Meter.lastTs)
        .append(",\"budget\":").append(num(budget)).append(",\"fill_cap\":").append(num(fillCap)).append(",\"warmup\":").append(num(warmup))
        .append(",\"warmup_seconds\":").append(num(warmS)).append(",\"load_seconds\":").append(num(loadS)).append(",\"job_seconds\":").append(num(jobS))
        .append(",\"inflight_at_clock_start\":").append(Meter.inflight).append(",\"start_drain_seconds\":").append(num(Meter.startDrain))
        .append(",\"cpu_seconds\":").append(num(cpuS)).append(",\"cores_used\":").append(num(cpuS / Math.max(1e-12, jobS)))
        .append(",\"steady_cpu_seconds\":").append(num(cpuD(Meter.cpuTw, Meter.cpuEnd))).append(",\"steady_cores_used\":").append(num(cpuD(Meter.cpuTw, Meter.cpuEnd) / Math.max(1e-12, steadyS)))
        .append(",\"steady_source_thread_cpu_seconds\":").append(num(cpuD(Meter.srcCpuTw, Meter.srcCpuEnd))).append(",\"steady_operator_thread_cpu_seconds\":").append(num(cpuD(Meter.opCpuTw, Meter.opCpuEnd)))
        .append(",\"gc_ms\":").append(gc1 - gc0).append(",\"peak_heap\":").append(peak).append(",\"num\":\"xfloat\",\"parallelism\":1")
        .append(",\"flink_version\":").append(q(plain ? "none" : fv)).append(",\"jvm\":").append(q(System.getProperty("java.vm.name") + " " + System.getProperty("java.runtime.version")))
        .append(",\"jvm_args\":").append(q(String.join(" ", ManagementFactory.getRuntimeMXBean().getInputArguments())))
        .append(",\"max_heap\":").append(Runtime.getRuntime().maxMemory())
        .append(",\"config\":{\"mode\":\"local MiniCluster, 1 slot\",\"object_reuse\":true,\"generic_types\":\"disabled (no Kryo)\",\"state_backend\":\"hashmap (heap)\",")
        .append("\"checkpointing\":false,\"chaining\":true,\"auto_watermark_interval_ms\":200,\"buffer_timeout_ms\":100,\"element\":\"Long (ts<<8|sym), LongSerializer\",")
        .append("\"threads\":\"2 pipeline task threads: source+watermarks+filter | keyBy shuffle | operator+sink (plus JVM GC/JIT threads)\",")
        .append("\"pipeline\":").append(q(engine.equals("perwindow") ? "source>watermarks>filter>windowAll(SlidingEventTimeWindows offset " + Math.floorMod(1 - tau, slide) + ").aggregate>sink"
            : engine.equals("perwindow-pf") ? "source>watermarks>filter>keyBy(NullByteKeySelector)>KeyedProcessFunction(per-window ring)>sink"
            : engine.equals("abax") ? "source>watermarks>filter>keyBy(NullByteKeySelector)>KeyedProcessFunction(RowStack)>sink" : "plain loop"))
        .append(",\"chunk\":").append(chunk).append("}}");
    System.out.println(sb);
  }
}
