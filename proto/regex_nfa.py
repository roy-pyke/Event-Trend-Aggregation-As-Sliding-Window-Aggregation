"""Regex -> NFA -> DFA for subsequence (skip-till-any-match) aggregation.

Supported syntax (same as SuSe): concatenation, |, *, +, ?, '.', parentheses, single-character symbols.

Two automata are produced:
  * eps-free NFA  (run-counting semantics; this is what SuSe's count rules do),
  * minimal trim DFA (one run per matching index set -> counts *distinct* subsequence matches).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

WILDCARD = "."


# ----------------------------------------------------------------------------- parsing
class RegexError(ValueError):
    pass


def parse(regex: str):
    """Return an AST: ('sym', c) | ('any',) | ('cat', a, b) | ('alt', a, b) | ('star', a) | ('eps',)."""
    pos = 0

    def peek():
        return regex[pos] if pos < len(regex) else None

    def alt():
        nonlocal pos
        node = cat()
        while peek() == "|":
            pos += 1
            node = ("alt", node, cat())
        return node

    def cat():
        node = None
        while peek() is not None and peek() not in "|)":
            nxt = rep()
            node = nxt if node is None else ("cat", node, nxt)
        return node if node is not None else ("eps",)

    def rep():
        nonlocal pos
        node = atom()
        while peek() is not None and peek() in "*+?":
            op = regex[pos]
            pos += 1
            if op == "*":
                node = ("star", node)
            elif op == "+":
                node = ("cat", node, ("star", node))
            else:
                node = ("alt", node, ("eps",))
        return node

    def atom():
        nonlocal pos
        c = peek()
        if c is None:
            raise RegexError("unexpected end")
        if c == "(":
            pos += 1
            node = alt()
            if peek() != ")":
                raise RegexError(f"expected ) at {pos}")
            pos += 1
            return node
        if c in "*+?|)":
            raise RegexError(f"unexpected {c!r} at {pos}")
        pos += 1
        return ("any",) if c == WILDCARD else ("sym", c)

    tree = alt()
    if pos != len(regex):
        raise RegexError(f"trailing input at {pos}")
    return tree


# ----------------------------------------------------------------------------- automata
@dataclass
class Automaton:
    """eps-free automaton. trans[state][symbol] -> sorted tuple of successor states."""
    n: int
    init: int
    final: frozenset
    trans: list  # list[dict[str, tuple[int, ...]]]
    alphabet: tuple = field(default=())

    def is_deterministic(self):
        return all(len(t) <= 1 for d in self.trans for t in d.values())

    def edges(self, symbol):
        """List of (src, dst) pairs taken on `symbol`."""
        return [(p, q) for p in range(self.n) for q in self.trans[p].get(symbol, ())]


def _thompson(tree, alphabet):
    ids = count()
    eps = {}  # state -> set
    sym = {}  # state -> {c: set}

    def new():
        s = next(ids)
        eps[s] = set()
        sym[s] = {}
        return s

    def build(t):
        kind = t[0]
        s, f = new(), new()
        if kind == "eps":
            eps[s].add(f)
        elif kind == "sym":
            sym[s].setdefault(t[1], set()).add(f)
        elif kind == "any":
            for c in alphabet:
                sym[s].setdefault(c, set()).add(f)
        elif kind == "cat":
            a, b = build(t[1]), build(t[2])
            eps[s].add(a[0]); eps[a[1]].add(b[0]); eps[b[1]].add(f)
        elif kind == "alt":
            a, b = build(t[1]), build(t[2])
            eps[s] |= {a[0], b[0]}; eps[a[1]].add(f); eps[b[1]].add(f)
        elif kind == "star":
            a = build(t[1])
            eps[s] |= {a[0], f}; eps[a[1]] |= {a[0], f}
        else:
            raise AssertionError(kind)
        return s, f

    s, f = build(tree)
    return s, f, eps, sym, next(ids)


def _symbols(tree, acc):
    if tree[0] == "sym":
        acc.add(tree[1])
    for child in tree[1:]:
        if isinstance(child, tuple):
            _symbols(child, acc)
    return acc


def to_dfa(regex: str, extra_alphabet: str = "") -> Automaton:
    """Minimal trim DFA of L(regex) over the symbols occurring in the regex (+ extra_alphabet)."""
    tree = parse(regex)
    alphabet = tuple(sorted(_symbols(tree, set()) | set(extra_alphabet)))
    s, f, eps, sym, _ = _thompson(tree, alphabet)

    def closure(states):
        stack, seen = list(states), set(states)
        while stack:
            u = stack.pop()
            for v in eps[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        return frozenset(seen)

    start = closure({s})
    index = {start: 0}
    order = [start]
    trans = [{}]
    i = 0
    while i < len(order):
        cur = order[i]
        for c in alphabet:
            nxt = set()
            for u in cur:
                nxt |= sym[u].get(c, set())
            if not nxt:
                continue
            nxt = closure(nxt)
            if nxt not in index:
                index[nxt] = len(order); order.append(nxt); trans.append({})
            trans[i][c] = index[nxt]
        i += 1
    final = {i for i, st in enumerate(order) if f in st}
    n = len(order)

    # trim: keep states that can reach a final state (all are reachable by construction)
    rev = [set() for _ in range(n)]
    for p in range(n):
        for q in trans[p].values():
            rev[q].add(p)
    live, stack = set(final), list(final)
    while stack:
        u = stack.pop()
        for v in rev[u]:
            if v not in live:
                live.add(v); stack.append(v)
    if 0 not in live:  # empty language
        return Automaton(1, 0, frozenset(), [{}], alphabet)

    # Moore minimisation on the live part (missing transitions = dead sink)
    states = sorted(live)
    block = {q: (1 if q in final else 0) for q in states}
    while True:
        sig = {q: (block[q], tuple(block.get(trans[q].get(c), -1) if trans[q].get(c) in live else -1
                                   for c in alphabet)) for q in states}
        ids, new_block = {}, {}
        for q in states:
            new_block[q] = ids.setdefault(sig[q], len(ids))
        if len(ids) == len(set(block.values())):
            block = new_block
            break
        block = new_block
    # renumber with the initial state first
    remap, m = {}, 0
    for q in [0] + states:
        b = block[q]
        if b not in remap:
            remap[b] = m; m += 1
    mtrans = [{} for _ in range(m)]
    mfinal = set()
    for q in states:
        b = remap[block[q]]
        if q in final:
            mfinal.add(b)
        for c, r in trans[q].items():
            if r in live:
                mtrans[b][c] = (remap[block[r]],)
    return Automaton(m, remap[block[0]], frozenset(mfinal), mtrans, alphabet)


def to_nfa(regex: str, extra_alphabet: str = "") -> Automaton:
    """eps-free NFA obtained from the Thompson construction (run-counting semantics as in SuSe)."""
    tree = parse(regex)
    alphabet = tuple(sorted(_symbols(tree, set()) | set(extra_alphabet)))
    s, f, eps, sym, n = _thompson(tree, alphabet)

    def closure(u):
        stack, seen = [u], {u}
        while stack:
            x = stack.pop()
            for v in eps[x]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        return seen

    cl = {u: closure(u) for u in range(n)}
    # keep the start state and every state that is the target of a symbol transition
    keep = {s} | {v for u in range(n) for tg in sym[u].values() for v in tg}
    trans = {u: {} for u in keep}
    for u in keep:
        for x in cl[u]:
            for c, tg in sym[x].items():
                trans[u].setdefault(c, set()).update(tg)
    final = {u for u in keep if f in cl[u]}
    # reachable part, renumbered
    order, seen = [s], {s}
    for u in order:
        for tg in trans[u].values():
            for v in sorted(tg):
                if v not in seen:
                    seen.add(v); order.append(v)
    # merge states with identical (finality, outgoing transitions) until fixpoint (as SuSe does)
    rep = {u: u for u in order}
    changed = True
    while changed:
        changed = False
        sigs = {}
        for u in order:
            if rep[u] != u:
                continue
            sig = (u in final, tuple(sorted((c, tuple(sorted({rep[v] for v in tg}))) for c, tg in trans[u].items())))
            if sig in sigs:
                rep[u] = sigs[sig]; changed = True
            else:
                sigs[sig] = u
        for u in order:
            while rep[rep[u]] != rep[u]:
                rep[u] = rep[rep[u]]
    reps = [u for u in order if rep[u] == u]
    idx = {u: i for i, u in enumerate(reps)}
    out = [{} for _ in reps]
    for u in reps:
        for c, tg in trans[u].items():
            out[idx[u]][c] = tuple(sorted({idx[rep[v]] for v in tg}))
    return Automaton(len(reps), idx[rep[s]], frozenset(idx[u] for u in reps if u in final), out, alphabet)


if __name__ == "__main__":
    for rx in ["ABC", "A(B|G)*A", "A*G(A|B)*G*A", "A(B*C)*D", "a(b*c)*d(e|f)g*", "(AB)*", "(AA)*", "A?B+"]:
        d, nfa = to_dfa(rx), to_nfa(rx)
        print(f"{rx:20s} DFA states={d.n} final={sorted(d.final)}  NFA states={nfa.n} det={nfa.is_deterministic()}")
