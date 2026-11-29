import java.io.IOException;
import java.io.RandomAccessFile;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryPoolMXBean;
import java.lang.management.MemoryType;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import org.apache.flink.api.common.JobExecutionResult;
import org.apache.flink.api.common.eventtime.WatermarkStrategy;
import org.apache.flink.api.common.functions.FilterFunction;
import org.apache.flink.api.common.typeinfo.TypeInformation;
import org.apache.flink.api.common.typeinfo.Types;
import org.apache.flink.cep.CEP;
import org.apache.flink.cep.functions.PatternProcessFunction;
import org.apache.flink.cep.pattern.Pattern;
import org.apache.flink.cep.pattern.conditions.SimpleCondition;
import org.apache.flink.configuration.Configuration;
import org.apache.flink.core.execution.JobClient;
import org.apache.flink.runtime.state.hashmap.HashMapStateBackend;
import org.apache.flink.runtime.util.EnvironmentInformation;
import org.apache.flink.streaming.api.datastream.DataStream;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.streaming.api.functions.sink.DiscardingSink;
import org.apache.flink.streaming.api.functions.source.SourceFunction;
import org.apache.flink.streaming.api.windowing.time.Time;
import org.apache.flink.util.Collector;

/**
 * FlinkCEP enumeration baseline: counts the skip-till-any-match matches of a sequence pattern by letting FlinkCEP
 * enumerate (materialise) every match and counting them in a PatternProcessFunction.
 *
 * Pattern spec (pattern=...): space-separated elements, each a set of event types with an optional modifier,
 * e.g. "E (HK)* E" (= E(H|K)*E) or "A B C D". The first element is begin(), every further element is
 * followedByAny() (skip-till-any-match); X* is oneOrMore().allowCombinations().optional(), X+ is
 * oneOrMore().allowCombinations(). AfterMatchSkipStrategy is the default NO_SKIP, so every match is reported.
 *
 * Span semantics (paper def:span, bench_v2 mode=span): a match counts when last.ts - first.ts <= tau. FlinkCEP's
 * within(W) prunes a partial match once (event ts) - (start ts) >= W (NFA.isStateTimedOut), i.e. it keeps spans < W;
 * with integer timestamps, within(tau + 1) keeps exactly the spans <= tau.
 *
 * Pipeline (local MiniCluster, parallelism 1, as in the SuSe package's FlinkCEP job: event time, CEP.pattern on the
 * non-keyed stream): in-memory source (stream preloaded before timing) -> forMonotonousTimestamps -> filter of the
 * types the pattern does not use (chained) -> CepOperator (Flink inserts a keyBy on a NullByteKeySelector) ->
 * counting PatternProcessFunction -> discarding sink. Object reuse on, Kryo disabled, heap (HashMap) state backend.
 *
 * Measurement: proc_s runs from the first event the source emits to the close() of the counting function, i.e. until
 * every match has been enumerated (MiniCluster start-up is excluded and reported as setup_s).
 *
 * Warm-up (JIT): a job with the same pattern structure on a fixed synthetic stream runs first in the same JVM and
 * always runs to completion: warmup_events events cycling through the pattern's types (timestamps 0, 1, 2, ...) with
 * within(WARM_TAU + 1), so every window holds WARM_TAU + 1 events and the number of partial matches stays tiny. It
 * does not depend on the measured setting (the old warm-up on a prefix of the measured stream was, on suse_seq, the
 * whole measured job). If it does not finish within WARM_CAP_S the JVM exits with an error instead of starting the
 * measured job next to it.
 *
 * Deadline: FlinkCEP cannot be cancelled in the middle of a watermark (CepOperator.onEventTime processes the whole
 * buffered stream in one call and never checks the cancel flag), so the job is NOT cancelled. timeout seconds after
 * the first event, the meters are read (processed events, matches so far, time), the JSON line is printed and the
 * JVM halts at once; the reported progress is the progress at the deadline. Every job has a generation number that
 * its source, conditions and counting function check before writing the meters, so no job can write the meters of
 * another one.
 *
 * Progress lines ("PROGRESS {...}") go to stderr every second so that a run killed from outside (e.g. out of memory)
 * still leaves its state. Output: one JSON line on stdout; the JVM then halts (exit 0; 1 on a failure, 2 when the
 * start-up or the warm-up exceeds its cap; 3 is -XX:+ExitOnOutOfMemoryError).
 *
 * usage: EnumCep stream=PATH.bin [limit=N] pattern="E (HK)* E" tau=T [timeout=300] [warmup_events=20000]
 *        [verify=0|1]
 */
public class EnumCep {
  // ------------------------------------------------------------------ event and stream (loaded once, not timed)
  /** Flink POJO: timestamp, position in the stream, type character. */
  public static class Ev {
    public long ts;
    public int id;
    public int sym;

    public Ev() {}

    public Ev(long ts, int id, int sym) {
      this.ts = ts;
      this.id = id;
      this.sym = sym;
    }
  }

  static long[] TS, WTS;  // measured stream; synthetic warm-up stream
  static byte[] TY, WTY;
  static int N;

  static void load(String path, long limit) throws IOException {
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
      TS = new long[n];
      TY = new byte[n];
      N = n;
      long prev = Long.MIN_VALUE;
      for (int i = 0; i < n; ++i) {
        TS[i] = tsb.getLong();
        if (TS[i] < prev) throw new IOException("stream not time-ordered at event " + i);
        prev = TS[i];
        TY[i] = tyb.get();
      }
    }
  }

  // ------------------------------------------------------------------ meters (local mode: one JVM)
  /** Meters of the current job (generation gen); operators of any other generation do not write them. */
  static final class M {
    static volatile int gen;
    static volatile long tFirst, tClose, tLastMatch, matches, distinct, maxSpan, emitted;
    static volatile int lastId;

    static void reset(int g) {
      tFirst = 0; tClose = 0; tLastMatch = 0; matches = 0; distinct = -1; maxSpan = -1; emitted = 0; lastId = -1;
      gen = g;
    }
  }

  public static class Src implements SourceFunction<Ev> {
    private final int n, gen;
    private final boolean warm;
    private volatile boolean running = true;

    Src(int n, boolean warm, int gen) {
      this.n = n;
      this.warm = warm;
      this.gen = gen;
    }

    @Override
    public void run(SourceContext<Ev> ctx) {
      final long[] ts = warm ? WTS : TS;
      final byte[] ty = warm ? WTY : TY;
      if (gen == M.gen) M.tFirst = System.nanoTime();
      for (int i = 0; i < n && running; ++i) {
        ctx.collect(new Ev(ts[i], i, ty[i] & 0xff));  // a new object per event: CEP buffers references
        if ((i & 0xfff) == 0xfff && gen == M.gen) M.emitted = i + 1;
      }
      if (gen == M.gen) M.emitted = n;
    }

    @Override
    public void cancel() {
      running = false;
    }
  }

  static int bit(int sym) {
    final int b = sym - 'A';
    return b >= 0 && b < 31 ? 1 << b : 0;
  }

  public static class Relevant implements FilterFunction<Ev> {
    private final int mask;

    Relevant(int mask) {
      this.mask = mask;
    }

    @Override
    public boolean filter(Ev e) {
      return (bit(e.sym) & mask) != 0;
    }
  }

  /** Type condition; the begin condition is evaluated once per event that reaches the NFA (progress meter). */
  public static class TypeIn extends SimpleCondition<Ev> {
    private final int mask, gen;
    private final boolean begin;

    TypeIn(int mask, boolean begin, int gen) {
      this.mask = mask;
      this.begin = begin;
      this.gen = gen;
    }

    @Override
    public boolean filter(Ev e) {
      if (begin && gen == M.gen) M.lastId = e.id;
      return (bit(e.sym) & mask) != 0;
    }
  }

  /** Counts the enumerated matches; verify=1 also checks for duplicates (as sets of positions) and the largest span. */
  public static class Count extends PatternProcessFunction<Ev, Long> {
    private final boolean verify;
    private final int gen;
    private transient HashSet<String> seen;
    private transient long n, maxSpan;

    Count(boolean verify, int gen) {
      this.verify = verify;
      this.gen = gen;
    }

    @Override
    public void open(Configuration parameters) {
      n = 0;
      maxSpan = -1;
      if (verify) seen = new HashSet<>();
    }

    @Override
    public void processMatch(Map<String, List<Ev>> match, Context ctx, Collector<Long> out) {
      ++n;
      if (gen != M.gen) return;
      M.matches = n;
      M.tLastMatch = System.nanoTime();
      if (verify) {
        int k = 0;
        for (List<Ev> l : match.values()) k += l.size();
        int[] ids = new int[k];
        long lo = Long.MAX_VALUE, hi = Long.MIN_VALUE;
        k = 0;
        for (List<Ev> l : match.values())
          for (Ev e : l) {
            ids[k++] = e.id;
            lo = Math.min(lo, e.ts);
            hi = Math.max(hi, e.ts);
          }
        Arrays.sort(ids);
        seen.add(Arrays.toString(ids));
        maxSpan = Math.max(maxSpan, hi - lo);
        M.distinct = seen.size();
        M.maxSpan = maxSpan;
      }
    }

    @Override
    public void close() {
      if (gen == M.gen) M.tClose = System.nanoTime();
    }
  }

  // ------------------------------------------------------------------ pattern
  static final class Elem {
    int mask;
    char mod;  // ' ', '*', '+'
    String text;
  }

  static List<Elem> parse(String spec) {
    List<Elem> out = new ArrayList<>();
    for (String tok : spec.trim().split("\\s+")) {
      Elem e = new Elem();
      e.text = tok;
      String t = tok;
      e.mod = ' ';
      if (t.endsWith("*") || t.endsWith("+")) {
        e.mod = t.charAt(t.length() - 1);
        t = t.substring(0, t.length() - 1);
      }
      if (t.startsWith("(") && t.endsWith(")")) t = t.substring(1, t.length() - 1);
      for (char c : t.toCharArray()) {
        if (bit(c) == 0) throw new IllegalArgumentException("bad type " + c + " in " + tok);
        e.mask |= bit(c);
      }
      if (e.mask == 0) throw new IllegalArgumentException("empty element " + tok);
      out.add(e);
    }
    if (out.size() < 1 || out.get(0).mod != ' ' || out.get(out.size() - 1).mod != ' ')
      throw new IllegalArgumentException("the first and the last element must be single events: " + spec);
    return out;
  }

  static Pattern<Ev, Ev> build(List<Elem> el, long tau, int gen) {
    Pattern<Ev, Ev> p = Pattern.<Ev>begin("e0").where(new TypeIn(el.get(0).mask, true, gen));
    for (int i = 1; i < el.size(); ++i) {
      Elem e = el.get(i);
      p = p.followedByAny("e" + i).where(new TypeIn(e.mask, false, gen));
      if (e.mod == '*') p = p.oneOrMore().allowCombinations().optional();
      else if (e.mod == '+') p = p.oneOrMore().allowCombinations();
    }
    return p.within(Time.milliseconds(tau + 1));  // keeps spans < tau + 1, i.e. <= tau (integer timestamps)
  }

  // ------------------------------------------------------------------ job
  static Configuration flinkConf() {
    Configuration conf = new Configuration();
    conf.setString("taskmanager.numberOfTaskSlots", "1");
    conf.setString("taskmanager.memory.managed.size", "64m");  // heap state backend: managed memory unused
    return conf;
  }

  static JobClient start(Pattern<Ev, Ev> p, int mask, int n, boolean warm, boolean verify, int gen) throws Exception {
    StreamExecutionEnvironment env = StreamExecutionEnvironment.createLocalEnvironment(1, flinkConf());
    env.setParallelism(1);
    env.getConfig().enableObjectReuse();
    env.getConfig().disableGenericTypes();  // any Kryo fallback is an error
    env.setStateBackend(new HashMapStateBackend());
    env.getConfig().setAutoWatermarkInterval(200);
    DataStream<Ev> in = env.addSource(new Src(n, warm, gen), "abxs", TypeInformation.of(Ev.class))
        .assignTimestampsAndWatermarks(WatermarkStrategy.<Ev>forMonotonousTimestamps().withTimestampAssigner((e, prev) -> e.ts))
        .filter(new Relevant(mask));
    CEP.pattern(in, p).process(new Count(verify, gen), Types.LONG).addSink(new DiscardingSink<>());
    return env.executeAsync("enum-flinkcep");
  }

  static String progress(long now, long t0, String phase) {
    final long tf = M.tFirst;
    return "{\"phase\":\"" + phase + "\",\"t\":" + String.format("%.3f", (now - t0) / 1e9) + ",\"proc\":"
        + (tf > 0 ? String.format("%.3f", (now - tf) / 1e9) : "null") + ",\"processed\":" + (M.lastId + 1) + ",\"emitted\":" + M.emitted
        + ",\"matches\":" + M.matches + "}";
  }

  static final double SETUP_CAP_S = 60;  // MiniCluster start-up and deployment, before the first event
  static final double WARM_CAP_S = 60;   // processing time of the warm-up job (it normally takes well under 1 s)
  static final long WARM_TAU = 3;        // warm-up windows hold WARM_TAU + 1 consecutive events
  static int generation = 0;

  /** Meter values of one job: read when the job finished, or at its deadline. */
  static final class Snap {
    long tFirst, tStop, tLastMatch, matches, distinct, maxSpan, emitted;
    int lastId;

    static Snap take(long tStop) {
      Snap x = new Snap();
      x.tStop = tStop;  // read the time first: the job keeps running until the JVM halts
      x.matches = M.matches;
      x.lastId = M.lastId;
      x.tFirst = M.tFirst;
      x.tLastMatch = M.tLastMatch;
      x.distinct = M.distinct;
      x.maxSpan = M.maxSpan;
      x.emitted = M.emitted;
      return x;
    }
  }

  static void halt(int status) {
    System.out.flush();
    System.err.flush();
    Runtime.getRuntime().halt(status);
  }

  static void fail(int status, String msg) {
    System.out.println("{\"engine\":\"flinkcep\",\"error\":" + q(msg) + "}");
    halt(status);
  }

  /** Runs one job (a new generation). Returns its meters when it finished, or null at the deadline: limitS seconds
   *  after the source emitted its first event (start-up is not part of the budget; it is capped by SETUP_CAP_S). At
   *  the deadline the meters are read into deadlineSnap and the job is left running (it cannot be cancelled in the
   *  middle of a watermark); the caller must halt the JVM. */
  static Snap deadlineSnap;

  static Snap runJob(List<Elem> el, long tau, int mask, int n, boolean warm, boolean verify, double limitS, String phase) throws Exception {
    final int gen = ++generation;
    M.reset(gen);
    final long t0 = System.nanoTime();
    JobClient jc = start(build(el, tau, gen), mask, n, warm, verify, gen);
    // the per-job MiniCluster of executeAsync shuts down when the job ends: wait on the result future, not the status
    CompletableFuture<JobExecutionResult> res = jc.getJobExecutionResult();
    long nextLog = t0 + 1_000_000_000L;
    while (!res.isDone()) {
      final long now = System.nanoTime();
      final long tf = M.tFirst;
      if (tf == 0 && (now - t0) / 1e9 >= SETUP_CAP_S) fail(2, phase + ": no event within " + SETUP_CAP_S + " s of the job start");
      if (tf != 0 && (now - tf) / 1e9 >= limitS) {
        deadlineSnap = Snap.take(now);
        return null;
      }
      if (now >= nextLog) {
        System.err.println("PROGRESS " + progress(now, t0, phase));
        nextLog = now + 1_000_000_000L;
      }
      Thread.sleep(20);
    }
    res.get();  // rethrows a failure
    Snap x = Snap.take(M.tClose);
    if (x.tFirst == 0 || x.tStop == 0) fail(1, phase + ": job finished without first-event or close time");
    return x;
  }

  static String q(String s) {
    return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
  }

  public static void main(String[] args) {
    try {
      run(args);
    } catch (Throwable t) {  // e.g. a failed job: report it instead of leaving the JVM to the MiniCluster threads
      t.printStackTrace();
      fail(1, String.valueOf(t));
    }
  }

  static void run(String[] args) throws Exception {
    Map<String, String> a = new HashMap<>();
    for (String s : args) {
      int i = s.indexOf('=');
      if (i < 0) throw new IllegalArgumentException("expected key=value: " + s);
      a.put(s.substring(0, i), s.substring(i + 1));
    }
    final String stream = a.get("stream"), spec = a.get("pattern");
    final long limit = Long.parseLong(a.getOrDefault("limit", "9223372036854775807"));
    final long tau = Long.parseLong(a.get("tau"));
    final double timeout = Double.parseDouble(a.getOrDefault("timeout", "300"));
    final int warmEv = Integer.parseInt(a.getOrDefault("warmup_events", "20000"));
    final boolean verify = a.getOrDefault("verify", "0").equals("1");

    final double uptimeMain = ManagementFactory.getRuntimeMXBean().getUptime() / 1e3;
    final long tl0 = System.nanoTime();
    load(stream, limit);
    final double loadS = (System.nanoTime() - tl0) / 1e9;
    List<Elem> el = parse(spec);
    int mask = 0;
    for (Elem e : el) mask |= e.mask;
    int relevant = 0;
    for (int i = 0; i < N; ++i) if ((bit(TY[i] & 0xff) & mask) != 0) ++relevant;

    // warm-up stream: the pattern's types in order of first appearance, cyclically, timestamps 0, 1, 2, ...
    StringBuilder wtypes = new StringBuilder();
    for (Elem e : el)
      for (int c = 0; c < 31; ++c)
        if ((e.mask >> c & 1) != 0 && wtypes.indexOf(String.valueOf((char) ('A' + c))) < 0) wtypes.append((char) ('A' + c));
    WTS = new long[warmEv];
    WTY = new byte[warmEv];
    for (int i = 0; i < warmEv; ++i) {
      WTS[i] = i;
      WTY[i] = (byte) wtypes.charAt(i % wtypes.length());
    }
    double warmProc = 0;
    long warmMatches = 0;
    final long tw0 = System.nanoTime();
    if (warmEv > 0) {
      Snap w = runJob(el, WARM_TAU, mask, warmEv, true, false, WARM_CAP_S, "warmup");
      if (w == null) fail(2, "warm-up job did not finish within " + WARM_CAP_S + " s");
      warmProc = (w.tStop - w.tFirst) / 1e9;
      warmMatches = w.matches;
    }
    long gc0 = 0;
    for (GarbageCollectorMXBean g : ManagementFactory.getGarbageCollectorMXBeans()) gc0 += Math.max(0, g.getCollectionTime());
    for (MemoryPoolMXBean mp : ManagementFactory.getMemoryPoolMXBeans()) mp.resetPeakUsage();

    final double warmWall = (System.nanoTime() - tw0) / 1e9;
    final long ts0 = System.nanoTime();
    Snap r = runJob(el, tau, mask, N, false, verify, timeout, "measure");
    final boolean done = r != null;
    if (!done) r = deadlineSnap;
    final double procS = (r.tStop - r.tFirst) / 1e9;
    final double setupS = (r.tFirst - ts0) / 1e9;
    long gc1 = 0;
    for (GarbageCollectorMXBean g : ManagementFactory.getGarbageCollectorMXBeans()) gc1 += Math.max(0, g.getCollectionTime());
    long peak = 0;
    for (MemoryPoolMXBean mp : ManagementFactory.getMemoryPoolMXBeans())
      if (mp.getType() == MemoryType.HEAP) peak += mp.getPeakUsage().getUsed();
    final int processed = done ? N : r.lastId + 1;

    StringBuilder o = new StringBuilder();
    o.append("{\"engine\":\"flinkcep\",\"pattern\":").append(q(spec)).append(",\"tau\":").append(tau)
        .append(",\"within_ms\":").append(tau + 1).append(",\"events\":").append(N).append(",\"relevant\":").append(relevant)
        .append(",\"processed\":").append(processed).append(",\"timeout\":").append(!done)
        .append(",\"matches\":").append(r.matches).append(",\"distinct\":").append(r.distinct).append(",\"max_span\":").append(r.maxSpan)
        .append(",\"proc_s\":").append(String.format("%.6f", procS)).append(",\"setup_s\":").append(String.format("%.6f", setupS))
        .append(",\"last_match_s\":").append(r.tLastMatch > 0 && r.tLastMatch <= r.tStop ? String.format("%.6f", (r.tLastMatch - r.tFirst) / 1e9) : "null")
        .append(",\"load_s\":").append(String.format("%.6f", loadS)).append(",\"warmup_proc_s\":").append(String.format("%.6f", warmProc))
        .append(",\"warmup_matches\":").append(warmMatches).append(",\"warmup_wall_s\":").append(String.format("%.3f", warmWall))
        .append(",\"jvm_uptime_at_main_s\":").append(String.format("%.3f", uptimeMain))
        .append(",\"measure_wall_s\":").append(String.format("%.3f", (System.nanoTime() - ts0) / 1e9)).append(",\"emitted\":").append(r.emitted)
        .append(",\"throughput\":").append(procS > 0 ? String.format("%.1f", processed / procS) : "null")
        .append(",\"gc_ms\":").append(gc1 - gc0).append(",\"peak_heap\":").append(peak).append(",\"max_heap\":").append(Runtime.getRuntime().maxMemory())
        .append(",\"flink_version\":").append(q(EnvironmentInformation.getVersion()))
        .append(",\"jvm\":").append(q(System.getProperty("java.vm.name") + " " + System.getProperty("java.runtime.version")))
        .append(",\"config\":{\"mode\":\"local MiniCluster, 1 slot\",\"parallelism\":1,\"time\":\"event time, forMonotonousTimestamps\",")
        .append("\"object_reuse\":true,\"generic_types\":\"disabled (no Kryo)\",\"state_backend\":\"hashmap (heap)\",\"chaining\":true,")
        .append("\"checkpointing\":false,\"after_match_skip\":\"NO_SKIP\",\"warmup\":").append(q(warmEv > 0 ? warmEv + " synthetic events cycling " + wtypes + ", within " + (WARM_TAU + 1) + ", run to completion" : "none"))
        .append(",\"deadline\":\"meters read at the deadline, JVM halted (no cancel)\"")
        .append(",\"pipeline\":\"source>watermarks>filter(pattern types)>keyBy(NullByteKeySelector)>CepOperator>PatternProcessFunction(count)>discard\"}}");
    System.out.println(o);
    halt(0);  // at the deadline the job is still running; after a finished job the MiniCluster threads would linger
  }
}
