"""Semiring generalisation (reference implementation): SUM / AVG via dual numbers, MIN via a (min, min) semiring.

Event e of type c with weight w(e) is mapped to  M_e = I (+) w(e) T_c  over a commutative semiring K.
(prod M_e)[p][q] = (+)_{position sets I leading p -> q} (x)_{i in I} w(e_i).
"""
import random
from itertools import combinations

from algebra import accepts
from regex_nfa import to_dfa


class Dual:
    """a + b*x with x^2 = 0 (expectation semiring): a counts matches, b sums the payloads over all matches."""
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a, self.b = a, b

    def __add__(self, o):
        return Dual(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        return Dual(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)

    def __eq__(self, o):
        return (self.a, self.b) == (o.a, o.b)

    def __repr__(self):
        return f"({self.a} + {self.b}x)"


class MinSR:
    """(K, min, min) with a separate zero: BOT is neutral for (+) and absorbing for (x); +inf is the unit of (x)."""
    __slots__ = ("v",)
    BOT = object()

    def __init__(self, v):
        self.v = v

    def __add__(self, o):
        if self.v is MinSR.BOT:
            return o
        if o.v is MinSR.BOT:
            return self
        return MinSR(min(self.v, o.v))

    def __mul__(self, o):
        if self.v is MinSR.BOT or o.v is MinSR.BOT:
            return MinSR(MinSR.BOT)
        return MinSR(min(self.v, o.v))


def identity(n, zero, one):
    return [[one if i == j else zero for j in range(n)] for i in range(n)]


def event_matrix(aut, c, w, zero, one):
    m = identity(aut.n, zero, one)
    for p, q in aut.edges(c):
        m[p][q] = m[p][q] + w
    return m


def matmul(a, b, zero):
    n = len(a)
    out = [[zero for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for k in range(n):
            for j in range(n):
                out[i][j] = out[i][j] + a[i][k] * b[k][j]
    return out


class TwoStacks:
    """Plain two-stacks over full matrices; works for every semiring (no subtraction)."""

    def __init__(self, n, zero, one):
        self.n, self.zero, self.one = n, zero, one
        self.front, self.back_vals = [], []
        self.back = identity(n, zero, one)

    def push(self, m):
        self.back_vals.append(m)
        self.back = matmul(self.back, m, self.zero)

    def pop(self):
        if not self.front:
            acc = identity(self.n, self.zero, self.one)
            for m in reversed(self.back_vals):
                acc = matmul(m, acc, self.zero)
                self.front.append(acc)
            self.back_vals, self.back = [], identity(self.n, self.zero, self.one)
        self.front.pop()

    def product(self):
        return matmul(self.front[-1], self.back, self.zero) if self.front else self.back


def brute(aut, events):
    """(count, sum of payloads over all matches, min payload over all matches) of a window, by enumeration."""
    cnt = tot = 0
    mn = None
    for r in range(1, len(events) + 1):
        for idx in combinations(range(len(events)), r):
            if accepts(aut, [events[i][0] for i in idx]):
                cnt += 1
                tot += sum(events[i][1] for i in idx)
                m = min(events[i][1] for i in idx)
                mn = m if mn is None else min(mn, m)
    return cnt, tot, mn


def test(rounds=150, seed=3):
    rng = random.Random(seed)
    queries = ["ABC", "A(B|C)*D", "AB+C", "(AB)*", "A?B+", "(AA)*B", "A(B|C)?D*"]
    for _ in range(rounds):
        rx = rng.choice(queries)
        aut = to_dfa(rx)
        n, f0 = aut.n, aut.init
        sum_win = TwoStacks(n, Dual(0, 0), Dual(1, 0))
        min_win = TwoStacks(n, MinSR(MinSR.BOT), MinSR(float("inf")))
        window, w = [], rng.randint(1, 7)
        for _ in range(rng.randint(1, 14)):
            c, v = rng.choice(aut.alphabet), rng.randint(0, 9)
            if len(window) == w:
                window.pop(0); sum_win.pop(); min_win.pop()
            window.append((c, v))
            sum_win.push(event_matrix(aut, c, Dual(1, v), Dual(0, 0), Dual(1, 0)))
            min_win.push(event_matrix(aut, c, MinSR(v), MinSR(MinSR.BOT), MinSR(float("inf"))))
            cnt, tot, mn = brute(aut, window)
            ps, pm = sum_win.product(), min_win.product()
            acc = Dual(0, 0)
            accm = MinSR(MinSR.BOT)
            for q in aut.final:
                acc = acc + ps[f0][q]
                if q != f0:                      # the empty match (weight = unit) is excluded
                    accm = accm + pm[f0][q]
            if f0 in aut.final:
                acc = acc - Dual(1, 0)
            assert (acc.a, acc.b) == (cnt, tot), (rx, window, acc, cnt, tot)
            if f0 not in aut.final:
                got = None if accm.v is MinSR.BOT else accm.v
                assert got == mn, (rx, window, got, mn)
    print(f"semiring tests passed ({rounds} random windows): COUNT, SUM (dual numbers), MIN ((min,min) semiring)")


if __name__ == "__main__":
    test()
