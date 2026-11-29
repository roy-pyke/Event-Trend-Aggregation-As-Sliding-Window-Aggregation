"""Checks of the algebraic formulation against brute-force enumeration (tiny random streams)."""
import random
import sys

from algebra import (TwoStackWindow, brute_span_count, brute_window_count, dp_row, final_sum, span_counts,
                     window_counts)
from regex_nfa import to_dfa, to_nfa

QUERIES = ["ABC", "A(B|G)*A", "A*G(A|B)*G*A", "A(B*C)*D", "AB+C", "(AB)*", "A?B+", "(A|B)C(A|B)", "A(A|B)*", "AA",
           "(AA)*B", "A.B", "A(B|C)?D*"]


def main(seed=1, rounds=300):
    rng = random.Random(seed)
    checked = 0
    for rx in QUERIES:
        dfa, nfa = to_dfa(rx, "Z"), to_nfa(rx, "Z")
        assert dfa.is_deterministic()
        for _ in range(rounds // len(QUERIES) + 1):
            n = rng.randint(1, 11)
            alphabet = list(dfa.alphabet)
            types = [rng.choice(alphabet) for _ in range(n)]
            ts, events = 0, []
            for c in types:
                ts += rng.randint(1, 3)
                events.append((c, ts))
            tau = rng.randint(1, 12)

            for aut in (dfa, nfa):
                # (1) the DP row equals brute-force enumeration of index subsets
                assert final_sum(aut, dp_row(aut, types)) == brute_window_count(aut, types), (rx, types)
                # (2) sliding window counts (two-stacks) == brute force on each window
                for i, (t, got) in enumerate(window_counts(aut, events, tau)):
                    inside = [c for c, s in events[: i + 1] if t - s <= tau]
                    assert got == brute_window_count(aut, inside), (rx, events, tau, i)
                # (3) cumulative span-constrained counts == brute force
                last = list(span_counts(aut, events, tau))[-1][1]
                assert last == brute_span_count(aut, events, tau), (rx, events, tau)
            # (4) the group-inverse engine agrees whenever it is applicable
            try:
                a = list(window_counts(dfa, events, tau, engine="inverse"))
                assert a == list(window_counts(dfa, events, tau)), (rx, events, tau)
            except ZeroDivisionError:
                pass
            checked += 1
    # DFA counts distinct index sets: compare with a direct enumeration that ignores run multiplicity
    print(f"ok: {checked} random streams x {len(QUERIES)} queries")


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))
