import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.io.Serializable;
import java.util.Arrays;

/**
 * The automaton of a query as compiled by the C++ code (src/abax/automaton.hpp, exported by export_automaton.cpp)
 * and the kernels of src/abax/kernel.hpp (step_row, mul_right, mul_left, set_identity, row_times, final_sum) over
 * XF numbers (Xf.java) stored as parallel arrays: mantissas double[] and exponents long[].  The operations and their
 * order are those of the C++ kernels, so the Java engines compute the same XF values as bench_v2 num=xfloat.
 */
public final class AbaxAutomaton implements Serializable {
  private static final long serialVersionUID = 1L;
  public String regex;
  public int n, init, nsym;
  public boolean[] isFinal;
  public final int[] symOf = new int[256];  // type char -> symbol id, -1: irrelevant
  public char[] symChar;
  // programs: flattened (dst, src) pairs
  public int[][] right, left;
  public boolean[] rightTmp, rightGen, leftTmp, leftGen;

  public static AbaxAutomaton load(String path) throws IOException {
    AbaxAutomaton A = new AbaxAutomaton();
    Arrays.fill(A.symOf, -1);
    try (BufferedReader rd = new BufferedReader(new FileReader(path))) {
      String line;
      while ((line = rd.readLine()) != null) {
        String[] t = line.trim().split("\\s+");
        switch (t[0]) {
          case "regex": A.regex = line.trim().substring(6); break;
          case "n": A.n = Integer.parseInt(t[1]); break;
          case "init": A.init = Integer.parseInt(t[1]); break;
          case "final":
            A.isFinal = new boolean[A.n];
            for (int q = 0; q < A.n; ++q) A.isFinal[q] = Integer.parseInt(t[1 + q]) != 0;
            break;
          case "nsym":
            A.nsym = Integer.parseInt(t[1]);
            A.symChar = new char[A.nsym];
            A.right = new int[A.nsym][]; A.left = new int[A.nsym][];
            A.rightTmp = new boolean[A.nsym]; A.rightGen = new boolean[A.nsym];
            A.leftTmp = new boolean[A.nsym]; A.leftGen = new boolean[A.nsym];
            break;
          case "sym": {
            int s = Integer.parseInt(t[1]);
            A.symChar[s] = t[2].charAt(0);
            A.symOf[t[2].charAt(0) & 0xff] = s;
            break;
          }
          case "right": case "left": {
            int s = Integer.parseInt(t[1]), k = Integer.parseInt(t[4]);
            int[] ops = new int[2 * k];
            for (int i = 0; i < 2 * k; ++i) ops[i] = Integer.parseInt(t[5 + i]);
            if (t[0].equals("right")) { A.right[s] = ops; A.rightTmp[s] = t[2].equals("1"); A.rightGen[s] = t[3].equals("1"); }
            else { A.left[s] = ops; A.leftTmp[s] = t[2].equals("1"); A.leftGen[s] = t[3].equals("1"); }
            break;
          }
          default: throw new IOException("automaton file: unknown line " + line);
        }
      }
    }
    if (A.n <= 0 || A.n > 64 || A.isFinal == null) throw new IOException("automaton file: incomplete " + path);
    return A;
  }

  /** r <- r (I + T_c), r = (m, e) at offset off (kernel.hpp step_row); tm/te: scratch of n numbers. */
  public void stepRow(int c, double[] m, long[] e, int off, double[] tm, long[] te) {
    final int[] ops = right[c];
    if (!rightTmp[c]) {
      for (int k = 0; k < ops.length; k += 2) {
        final int s = off + ops[k + 1];
        Xf.add(m, e, off + ops[k], m[s], e[s]);
      }
    } else {
      System.arraycopy(m, off, tm, 0, n);
      System.arraycopy(e, off, te, 0, n);
      if (rightGen[c]) for (int i = 0; i < n; ++i) { m[off + i] = 0.0; e[off + i] = 0; }
      for (int k = 0; k < ops.length; k += 2) Xf.add(m, e, off + ops[k], tm[ops[k + 1]], te[ops[k + 1]]);
    }
  }

  /** M <- M (I + T_c)  (column operations; kernel.hpp mul_right). */
  public void mulRight(int c, double[] m, long[] e, int off, double[] tm, long[] te) {
    for (int i = 0; i < n; ++i) stepRow(c, m, e, off + i * n, tm, te);
  }

  /** M <- (I + T_c) M  (row operations; kernel.hpp mul_left); tm/te: scratch of n*n numbers. */
  public void mulLeft(int c, double[] m, long[] e, int off, double[] tm, long[] te) {
    final int[] ops = left[c];
    if (!leftTmp[c]) {
      for (int k = 0; k < ops.length; k += 2) {
        final int d = off + ops[k] * n, s = off + ops[k + 1] * n;
        if (d == s) {
          for (int j = 0; j < n; ++j) Xf.add(m, e, d + j, m[d + j], e[d + j]);
        } else {
          for (int j = 0; j < n; ++j) Xf.add(m, e, d + j, m[s + j], e[s + j]);
        }
      }
    } else {
      final int nn = n * n;
      System.arraycopy(m, off, tm, 0, nn);
      System.arraycopy(e, off, te, 0, nn);
      if (leftGen[c]) for (int i = 0; i < nn; ++i) { m[off + i] = 0.0; e[off + i] = 0; }
      for (int k = 0; k < ops.length; k += 2) {
        final int d = off + ops[k] * n, s = ops[k + 1] * n;
        for (int j = 0; j < n; ++j) Xf.add(m, e, d + j, tm[s + j], te[s + j]);
      }
    }
  }

  public void setIdentity(double[] m, long[] e, int off) {
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) { m[off + i * n + j] = i == j ? 1.0 : 0.0; e[off + i * n + j] = 0; }
  }

  /** out <- r M  (kernel.hpp row_times). */
  public void rowTimes(double[] rm, long[] re, int roff, double[] Mm, long[] Me, int moff, double[] om, long[] oe, int ooff) {
    for (int j = 0; j < n; ++j) { om[ooff + j] = 0.0; oe[ooff + j] = 0; }
    for (int k = 0; k < n; ++k) {
      final double rk = rm[roff + k];
      final long rke = re[roff + k];
      final int row = moff + k * n;
      for (int j = 0; j < n; ++j) Xf.addProduct(om, oe, ooff + j, rk, rke, Mm[row + j], Me[row + j]);
    }
  }

  /** log2 of final_sum(A, r) (kernel.hpp final_sum: the empty match is never reported). */
  public double finalSumLog2(double[] m, long[] e, int off, double[] s2m, long[] s2e) {
    s2m[0] = 0.0; s2e[0] = 0;
    for (int q = 0; q < n; ++q)
      if (isFinal[q] && q != init) Xf.add(s2m, s2e, 0, m[off + q], e[off + q]);
    if (isFinal[init]) {  // s += r[init] - 1
      s2m[1] = m[off + init]; s2e[1] = e[off + init];
      Xf.add(s2m, s2e, 1, -1.0, 0);
      Xf.add(s2m, s2e, 0, s2m[1], s2e[1]);
    }
    return Xf.log2(s2m[0], s2e[0]);
  }
}
