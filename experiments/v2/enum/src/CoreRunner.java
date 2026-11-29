import java.io.BufferedOutputStream;
import java.io.FileDescriptor;
import java.io.FileOutputStream;
import java.io.PrintStream;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryPoolMXBean;
import java.lang.management.MemoryType;
import java.util.Arrays;

/**
 * Runs CORE (the CORE-FAT-1.0-SNAPSHOT.jar of the SuSe reproducibility package, main class edu.puc.core.Main) with
 * the given command-line arguments (the driver passes -q QUERYFILE -s STREAMFILE -o) in this JVM, and adds what the
 * jar does not report itself:
 *   - main_s: wall time of CORE's main (query compilation, CSV ingestion, evaluation, enumeration), without JVM
 *     start-up;
 *   - a deadline: after TIMEOUT seconds the JVM exits (status 124) so that /usr/bin/time still reports the peak RSS;
 *   - peak heap.
 * CORE itself prints, for every event that reaches its engine, "enumeration_seconds," and then the cumulative match
 * count with print(long), without a separator (Profiler.print). System.out is replaced by a stream that ends every
 * print(long) with a newline, so the records are lines "secs,matches" and a record cut off by the deadline is a
 * line without its count; the stream has an 8 KB buffer (the JVM's has 128 bytes) and is flushed every second and at
 * exit. The driver reads the last complete record and counts the records.
 * The summary goes to stderr as one line "CORERUNNER {json}" from a shutdown hook, so it is also printed when CORE
 * calls System.exit itself or the deadline fires. Every second a line "CORERUNNER_PROGRESS {json}" (elapsed main
 * time) goes to stderr, for runs that end without the hook (out of memory with -XX:+ExitOnOutOfMemoryError).
 *
 * usage: CoreRunner TIMEOUT_SECONDS <CORE arguments...>
 */
public class CoreRunner {
  static volatile boolean timedOut = false;

  public static void main(String[] args) throws Throwable {
    final double timeout = Double.parseDouble(args[0]);
    final String[] rest = Arrays.copyOfRange(args, 1, args.length);
    System.setOut(new PrintStream(new BufferedOutputStream(new FileOutputStream(FileDescriptor.out), 8192), false) {
      @Override
      public void print(long l) {
        synchronized (this) {
          super.print(l);
          super.print('\n');
        }
      }
    });
    final long t0 = System.nanoTime();
    Runtime.getRuntime().addShutdownHook(new Thread(() -> {
      final double s = (System.nanoTime() - t0) / 1e9;
      long peak = 0;
      for (MemoryPoolMXBean mp : ManagementFactory.getMemoryPoolMXBeans())
        if (mp.getType() == MemoryType.HEAP) peak += mp.getPeakUsage().getUsed();
      System.out.flush();
      System.err.println("CORERUNNER {\"main_s\":" + String.format("%.6f", s) + ",\"timeout\":" + timedOut + ",\"peak_heap\":" + peak
          + ",\"max_heap\":" + Runtime.getRuntime().maxMemory() + ",\"jvm\":\"" + System.getProperty("java.vm.name") + " "
          + System.getProperty("java.runtime.version") + "\"}");
      System.err.flush();
    }));
    Thread dog = new Thread(() -> {
      final long end = t0 + (long) (timeout * 1e9);
      try {
        while (true) {
          final long now = System.nanoTime();
          if (now >= end) break;
          Thread.sleep(Math.min(1000, Math.max(1, (end - now) / 1_000_000)));
          System.out.flush();
          System.err.println("CORERUNNER_PROGRESS {\"t\":" + String.format("%.3f", (System.nanoTime() - t0) / 1e9) + "}");
        }
      } catch (InterruptedException e) {
        return;
      }
      timedOut = true;
      System.exit(124);
    });
    dog.setDaemon(true);
    dog.start();
    Class.forName("edu.puc.core.Main").getMethod("main", String[].class).invoke(null, (Object) rest);
  }
}
