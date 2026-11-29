// Quickstart: count the subsequence matches of a regular expression over a sliding window.
//
//   cmake -S . -B build && cmake --build build -j && build/quickstart
//
// The pattern A(B|C)*D under skip-till-any-match: a match is any subsequence of the window that reads A, then any
// number of Bs and Cs, then D; events in between may be skipped.  Each event type c acts as the matrix
// M_c = I + T_c on the automaton states, so the summary of a window is a matrix product and expiring events is
// sliding-window aggregation (see docs/GUIDE.md).
#include <cstdio>
#include <vector>

#include "abax/automaton.hpp"
#include "abax/drivers.hpp"
#include "abax/engines.hpp"
#include "abax/stream.hpp"

using namespace abax;

int main() {
  // 1. Regular expression -> minimal deterministic automaton (one transition matrix T_c per event type).
  const Automaton A = compile("A(B|C)*D");

  // 2. A stream of (type, timestamp) events.  X is not mentioned by the pattern: it is irrelevant and never buffered.
  const std::vector<RawEvent> raw = {{'A', 1}, {'B', 2}, {'X', 3}, {'C', 4}, {'D', 5}, {'A', 6},
                                     {'B', 7}, {'D', 8}, {'C', 9}, {'D', 10}, {'B', 11}, {'D', 12}};
  const std::vector<Event> events = map_stream(raw, A);

  // 3. Window semantics (A-Seq, GRETA, COGRA): WITHIN 6 SLIDE 2 reports, at T = 2, 4, ..., the number of matches
  //    contained in the window (T - 6, T].  RowStackRT is the de-amortised engine; BigInt counts are exact.
  {
    using Engine = RowStackRT<BigInt>;
    Engine engine(A);
    WindowQuery<Engine, BigInt> query(A, engine, /*w=*/6, /*slide=*/2);
    auto emit = [](std::uint64_t T, const BigInt& count) {
      std::printf("WITHIN 6 SLIDE 2   window (%2llu, %2llu]: %s matches\n", (unsigned long long)(T > 6 ? T - 6 : 0),
                  (unsigned long long)T, num_str(count).c_str());
    };
    for (const Event& e : events) query.on_event(e.ts, e.sym, emit);
    query.finish(events.back().ts, emit);
  }

  // 4. Span semantics (SuSe): the number of matches seen so far whose first and last event are at most tau apart.
  //    Inverse evicts by subtraction; it is exact with integer counts.
  {
    using Engine = Inverse<BigInt>;
    Engine engine(A);
    SpanQuery<Engine, BigInt> query(A, engine, /*tau=*/6);
    for (const Event& e : events) query.on_event(e.ts, e.sym);
    std::printf("span <= 6: %s matches in total\n", num_str(query.total()).c_str());
  }
  return 0;
}
