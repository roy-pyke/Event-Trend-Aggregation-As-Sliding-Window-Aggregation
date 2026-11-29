"""Sanity check of the growth claim behind the lower bound for infinite languages:
for a pumping decomposition x y^j z of L, F(k) = #matches of (xy)^k z satisfies F(k) >= 2^(k-1) and F(k+1)/F(k) -> lambda >= 2.
Also checks the polynomial growth used for finite languages (F(k) = #matches of g^k)."""
from fractions import Fraction
from algebra import dp_row, final_sum
from regex_nfa import to_dfa

def F(aut, word):
    return final_sum(aut, dp_row(aut, word))

cases = [("AB*C", "A", "B", "C"), ("A(B|G)*A", "A", "G", "A"), ("(AB)*", "", "AB", ""), ("A(BA)*", "A", "BA", ""), ("(AA)*B", "", "AA", "B"),
         ("A+", "A", "A", ""), ("a(b*c)*d(e|f)g*", "a", "bc", "df"), ("A*G(A|B)*G*A", "G", "B", "A"), ("(A|B)*C", "", "A", "C")]
for rx, x, y, z in cases:
    aut = to_dfa(rx)
    g = x + y
    vals = [F(aut, list(g * k + z)) for k in range(1, 41)]
    assert all(v >= 2 ** (k - 1) for k, v in enumerate(vals, start=1)), rx
    ratios = [float(Fraction(b, a)) for a, b in zip(vals, vals[1:])]
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    print(f"{rx:18s} g={g:4s} z={z:3s} ratio F(k+1)/F(k): k=5 {ratios[4]:.4f}  k=20 {ratios[19]:.6f}  k=39 {ratios[38]:.6f}   (>= 2: {ratios[38] >= 2 - 1e-9})")

print("finite languages (polynomial growth, strictly increasing):")
for rx, g in [("ABC", "ABC"), ("AB|CD|AD", "AB"), ("(A|B)C(A|B)", "ACA"), ("AA", "AA")]:
    aut = to_dfa(rx)
    vals = [F(aut, list(g * k)) for k in range(1, 30)]
    assert all(b > a for a, b in zip(vals, vals[1:])), rx
    # finite differences of order deg+1 vanish for a polynomial
    diffs, order = vals, 0
    while any(diffs) and order < 12:
        diffs = [b - a for a, b in zip(diffs, diffs[1:])]; order += 1
    print(f"{rx:14s} g={g:4s} F(1..5)={vals[:5]}  polynomial of degree {order - 1}")

# Convexity argument of the lower bound for finite languages (Table "landscape"):
# F is a convex sequence with F(0) = 0, hence F(k')/F(k) >= k'/k for k' >= k >= 1, so a (1 +- eps)-approximation of
# F(k) determines k up to a factor (1 + eps)/(1 - eps).
print("finite languages: F convex, F(0) = 0, F(k')/F(k) >= k'/k:")
for rx, g in [("ABC", "ABC"), ("AB|CD|AD", "AB"), ("AB|CD|AD", "AD"), ("(A|B)C(A|B)", "ACA"), ("AA", "AA"), ("A", "A"), ("A?B", "B"), ("ABCDE", "ABCDE")]:
    aut = to_dfa(rx)
    vals = [0] + [F(aut, list(g * k)) for k in range(1, 40)]
    assert all(vals[k + 2] - 2 * vals[k + 1] + vals[k] >= 0 for k in range(len(vals) - 2)), rx
    assert all(Fraction(vals[k2], vals[k1]) >= Fraction(k2, k1) for k1 in range(1, 40) for k2 in range(k1, 40)), rx
    # decoding rule of the proof: k~ = max{j : F(j) <= F~/(1-eps)} lies in [k, (1+3eps)k] for every admissible estimate
    for eps in (Fraction(1, 10), Fraction(3, 10)):
        for k in range(1, 12):
            for est in (vals[k] * (1 - eps), vals[k], vals[k] * (1 + eps)):
                kt = max(j for j in range(len(vals)) if vals[j] <= est / (1 - eps))
                assert k <= kt <= (1 + 3 * eps) * k, (rx, k, kt)
    print(f"{rx:14s} g={g:6s} ok")

# Persistence of the power relation (Lemma "persist" (ii)): v_c >= v_a^(1-eps) entry-wise is preserved by
# non-negative integer matrices and by adding a non-negative integer vector.
import random
random.seed(1)
for trial in range(20000):
    n = random.randint(1, 5)
    eps = random.choice([0.01, 0.1, 0.3, 0.7])
    va = [random.choice([0, 1, 2, random.randint(0, 10**6), random.randint(0, 10**18)]) for _ in range(n)]
    vc = [min(a, int(a ** (1 - eps)) + 1 + random.randint(0, 3)) if a else 0 for a in va]
    assert all(c >= a ** (1 - eps) - 1e-9 and c <= a for a, c in zip(va, vc))
    N = [[random.choice([0, 0, 1, 1, 2, random.randint(0, 50)]) for _ in range(n)] for _ in range(n)]
    w = [random.choice([0, 0, 1, 5]) for _ in range(n)]
    ua = [sum(va[p] * N[p][q] for p in range(n)) + w[q] for q in range(n)]
    uc = [sum(vc[p] * N[p][q] for p in range(n)) + w[q] for q in range(n)]
    assert all(c >= a ** (1 - eps) * (1 - 1e-12) for a, c in zip(ua, uc)), (va, vc, N, w, eps)
print("power relation persists under 20000 random non-negative integer updates")

# Decoding step of the magnitude lower bound: with c copies of the gadget per one and the worst admissible upper
# bound hi = F(ck)^(1/(1-eps)), the decoded value k^ = floor(max{j : F(j) <= hi} / c) satisfies k <= k^ <= (1+3 eps) k
# once c is large enough.
print("magnitude lower bound, decoding  k <= k^ <= (1 + 3 eps) k:")
def step_row(aut, row, c):  # one step of the reference recurrence  row <- row (I + T_c)
    add = [0] * aut.n
    for p, q in aut.edges(c):
        add[q] += row[p]
    return [a + b for a, b in zip(row, add)]
for rx, x, y, z in [("A+", "A", "A", ""), ("AB*C", "A", "B", "C"), ("A(B|G)*A", "A", "G", "A"), ("(A|B)*C", "", "A", "C"), ("a(b*c)*d(e|f)g*", "a", "bc", "df")]:
    aut = to_dfa(rx)
    g = x + y
    for eps, c in ((Fraction(3, 10), 60), (Fraction(1, 10), 400)):
        K = 6
        J = int(c * K / (1 - eps)) + 4 * c
        # F(j) for all j <= J in one pass: keep the row after g^j and finish with z
        vals, row = [], dp_row(aut, [])
        for j in range(J + 1):
            r = list(row)
            for ch in z:
                r = step_row(aut, r, ch)
            vals.append(final_sum(aut, r))
            for ch in g:
                row = step_row(aut, row, ch)
        worst = Fraction(0)
        for k in range(1, K + 1):
            f = vals[c * k]
            # largest j with F(j) <= f^(1/(1-eps)), i.e. F(j)^(1-eps) <= f, compared exactly on integers
            num, den = (1 - eps).numerator, (1 - eps).denominator
            j = max(jj for jj in range(J + 1) if vals[jj] ** num <= f ** den)
            assert j < J, "search range too small"
            kh = j // c
            assert k <= kh <= (1 + 3 * eps) * k, (rx, eps, c, k, kh)
            worst = max(worst, Fraction(kh, k))
        print(f"{rx:18s} eps={float(eps):.1f} c={c:4d}  worst k^/k = {float(worst):.3f}  (bound {float(1 + 3 * eps):.2f})")
