"""Reference (exact, big-integer) implementations of window aggregation of subsequence matches.

Every event of type c is mapped to the matrix  M_c = I + T_c  over the naturals, where T_c is the 0/1
transition matrix of the automaton on c ("skip the event" + "take the event").  For a window w = c_1..c_n
    row_init( M_{c_1} ... M_{c_n} )[q] = number of (partial) matches of w that end in state q
(including the empty one in the initial state).  Hence window aggregation of matches is ordinary
sliding-window aggregation in the (non-commutative) monoid of |Z| x |Z| matrices.

Two query semantics are implemented:
  * window semantics      : number of matches inside the window (t - tau, t]          (A-Seq / GRETA / COGRA),
  * span semantics (SuSe) : number of matches seen so far whose span last-first <= tau (cumulative).
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
from itertools import combinations

from regex_nfa import Automaton


# ----------------------------------------------------------------------------- brute force oracle
def accepts(aut: Automaton, word) -> int:
    """Number of accepting runs of `aut` on `word` (0/1 for a DFA)."""
    cur = {aut.init: 1}
    for c in word:
        nxt = {}
        for p, k in cur.items():
            for q in aut.trans[p].get(c, ()):
                nxt[q] = nxt.get(q, 0) + k
        cur = nxt
        if not cur:
            return 0
    return sum(k for q, k in cur.items() if q in aut.final)


def brute_window_count(aut: Automaton, types) -> int:
    """Number of non-empty index subsets (weighted by #accepting runs) whose word is accepted."""
    n = len(types)
    total = 0
    for r in range(1, n + 1):
        for idx in combinations(range(n), r):
            total += accepts(aut, [types[i] for i in idx])
    return total


def brute_span_count(aut: Automaton, events, tau) -> int:
    """All matches in the whole stream with ts[last] - ts[first] <= tau."""
    n = len(events)
    total = 0
    for r in range(1, n + 1):
        for idx in combinations(range(n), r):
            if events[idx[-1]][1] - events[idx[0]][1] <= tau:
                total += accepts(aut, [events[i][0] for i in idx])
    return total


# ----------------------------------------------------------------------------- matrices
def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def event_matrix(aut: Automaton, c):
    m = identity(aut.n)
    for p, q in aut.edges(c):
        m[p][q] += 1
    return m


def matmul(a, b):
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def row_times(row, m):
    n = len(row)
    return [sum(row[k] * m[k][j] for k in range(n)) for j in range(n)]


def final_sum(aut, row, include_empty=False):
    s = sum(row[q] for q in aut.final)
    if not include_empty and aut.init in aut.final:
        s -= 1  # the empty match
    return s


def dp_row(aut: Automaton, types):
    """Left-to-right DP: row_init(prod M_c).  O(|w| * edges)."""
    row = [0] * aut.n
    row[aut.init] = 1
    for c in types:
        add = [0] * aut.n
        for p, q in aut.edges(c):
            add[q] += row[p]
        row = [x + y for x, y in zip(row, add)]
    return row


# ----------------------------------------------------------------------------- SWAG: two stacks
class TwoStackWindow:
    """FIFO window over the matrix monoid, storing only *row vectors* on the front stack.

    front[i] = e_init^T M_{c_i} ... M_{c_flip}   (computed by one backward sweep at flip time)
    back     = M_{c_flip+1} ... M_{c_now}        (full matrix, right-multiplied by elementary matrices)
    query    = front.top * back                  (a row vector: counts per state for the whole window)
    """

    def __init__(self, aut: Automaton):
        self.aut = aut
        self.n = aut.n
        self.front = []          # stack of row vectors, top = oldest element
        self.back_types = []     # raw types of the back part (needed for the flip)
        self.back = identity(self.n)
        self.e0 = [1 if i == aut.init else 0 for i in range(self.n)]

    def __len__(self):
        return len(self.front) + len(self.back_types)

    def push(self, c):
        self.back_types.append(c)
        # back <- back * (I + T_c): column q gets += column p for every edge p -> q
        edges = self.aut.edges(c)
        if edges:
            for r in self.back:
                add = {}
                for p, q in edges:
                    add[q] = add.get(q, 0) + r[p]
                for q, v in add.items():
                    r[q] += v

    def pop(self):
        if not self.front:
            self._flip()
        self.front.pop()

    def _flip(self):
        # suffix products of the back part, keeping only the initial-state row of each
        f = identity(self.n)
        rows = []
        for c in reversed(self.back_types):
            # f <- (I + T_c) * f : row p gets += row q for every edge p -> q
            add = {}
            for p, q in self.aut.edges(c):
                add.setdefault(p, [0] * self.n)
                add[p] = [x + y for x, y in zip(add[p], f[q])]
            for p, v in add.items():
                f[p] = [x + y for x, y in zip(f[p], v)]
            rows.append(list(f[self.aut.init]))
        self.front = rows            # last appended row belongs to the oldest element -> top of stack
        self.back_types = []
        self.back = identity(self.n)

    def row(self):
        top = self.front[-1] if self.front else self.e0
        return row_times(top, self.back)


# ----------------------------------------------------------------------------- SWAG: group inverse
class InverseWindow:
    """Subtract-on-evict: W <- M_c^{-1} W.  Exact with rationals; requires det(I + T_c) != 0."""

    def __init__(self, aut: Automaton):
        self.aut = aut
        self.n = aut.n
        self.w = [[Fraction(int(i == j)) for j in range(self.n)] for i in range(self.n)]
        self.inv = {}

    def _inverse(self, c):
        if c not in self.inv:
            n = self.n
            a = [[Fraction(x) for x in r] + [Fraction(int(i == j)) for j in range(n)]
                 for i, r in enumerate(event_matrix(self.aut, c))]
            for col in range(n):
                piv = next((r for r in range(col, n) if a[r][col] != 0), None)
                if piv is None:
                    raise ZeroDivisionError(f"I + T_{c} is singular")
                a[col], a[piv] = a[piv], a[col]
                d = a[col][col]
                a[col] = [x / d for x in a[col]]
                for r in range(n):
                    if r != col and a[r][col] != 0:
                        fct = a[r][col]
                        a[r] = [x - fct * y for x, y in zip(a[r], a[col])]
            self.inv[c] = [r[n:] for r in a]
        return self.inv[c]

    def push(self, c):
        self.w = matmul(self.w, [[Fraction(x) for x in r] for r in event_matrix(self.aut, c)])

    def pop(self, c):
        self.w = matmul(self._inverse(c), self.w)

    def row(self):
        r = self.w[self.aut.init]
        assert all(x.denominator == 1 for x in r)
        return [int(x) for x in r]


# ----------------------------------------------------------------------------- stream drivers
def window_counts(aut: Automaton, events, tau, engine="twostack"):
    """Yield (ts, #matches inside the time window [ts - tau, ts]) after every event."""
    buf = deque()
    win = TwoStackWindow(aut) if engine == "twostack" else InverseWindow(aut)
    for c, ts in events:
        while buf and ts - buf[0][1] > tau:
            old = buf.popleft()
            win.pop() if engine == "twostack" else win.pop(old[0])
        buf.append((c, ts))
        win.push(c)
        yield ts, final_sum(aut, win.row())


def span_counts(aut: Automaton, events, tau, engine="twostack"):
    """Yield (ts, cumulative #matches with span <= tau) after every event  (SuSe's ground truth)."""
    buf = deque()
    win = TwoStackWindow(aut) if engine == "twostack" else InverseWindow(aut)
    total = 0
    for c, ts in events:
        while buf and ts - buf[0][1] > tau:
            old = buf.popleft()
            win.pop() if engine == "twostack" else win.pop(old[0])
        row = win.row()                      # partial matches inside [ts - tau, ts)
        total += sum(row[p] for p, q in aut.edges(c) if q in aut.final)
        buf.append((c, ts))
        win.push(c)
        yield ts, total
