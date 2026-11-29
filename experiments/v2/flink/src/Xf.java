/**
 * "Extended float" of src/abax/num.hpp (struct XF): value = m * 2^e with m = 0 or |m| in [1, 2) and a 64-bit
 * exponent, so that counts beyond the double range (Kleene closures over long windows) stay representable.  The
 * operations are bit-for-bit those of the C++ XF (normalisation by exponent-field surgery, alignment by exact powers
 * of two, operands more than 64 binades apart are absorbed).
 */
public final class Xf {
  private Xf() {}
  private static final long EXP_MASK = 0x7ffL << 52, ONE_EXP = 1023L << 52;
  private static final double INV_LN2 = 1.0 / Math.log(2.0);

  static double pow2neg(long d) { return Double.longBitsToDouble((1023L - d) << 52); }  // 2^-d, 0 <= d < 64

  /** a[i] <- normalized(mm, ee). */
  static void setNorm(double[] am, long[] ae, int i, double mm, long ee) {
    if (mm == 0.0) { am[i] = 0.0; ae[i] = 0; return; }
    long bits = Double.doubleToRawLongBits(mm);
    final int ex = (int) ((bits >>> 52) & 0x7ff) - 1023;
    bits = (bits & ~EXP_MASK) | ONE_EXP;
    am[i] = Double.longBitsToDouble(bits);
    ae[i] = ee + ex;
  }

  /** a[i] <- a[i] + (bm, be)   (operator+ of XF with a = a[i]). */
  static void add(double[] am, long[] ae, int i, double bm, long be) {
    final double a = am[i];
    if (a == 0.0) { am[i] = bm; ae[i] = be; return; }
    if (bm == 0.0) return;
    final long d = ae[i] - be;
    if (d >= 0) {
      if (d >= 64) return;
      setNorm(am, ae, i, a + bm * pow2neg(d), ae[i]);
    } else {
      if (d <= -64) { am[i] = bm; ae[i] = be; return; }
      setNorm(am, ae, i, bm + a * pow2neg(-d), be);
    }
  }

  /** a[i] <- a[i] + (xm, xe) * (ym, ye). */
  static void addProduct(double[] am, long[] ae, int i, double xm, long xe, double ym, long ye) {
    if (xm == 0.0 || ym == 0.0) {  // the product is XF() = (0, 0)
      if (am[i] == 0.0) { am[i] = 0.0; ae[i] = 0; }
      return;
    }
    long bits = Double.doubleToRawLongBits(xm * ym);
    final int ex = (int) ((bits >>> 52) & 0x7ff) - 1023;
    bits = (bits & ~EXP_MASK) | ONE_EXP;
    add(am, ae, i, Double.longBitsToDouble(bits), xe + ye + ex);
  }

  static double log2(double m, long e) { return m == 0.0 ? Double.NEGATIVE_INFINITY : (double) e + Math.log(Math.abs(m)) * INV_LN2; }
}
