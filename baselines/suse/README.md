# SuSe baseline

SuSe (Steven Purtzel and Matthias Weidlich, *SuSe: Summary Selection for Regular Expression Subsequence Aggregation
over Streams*, SIGMOD 2025) is the most recent approach to the problem and the main baseline of the paper. Its code
lives at <https://github.com/spurtzel/SuSe>. That repository has no license file, so this repository contains only
build files and patches. `scripts/setup_suse.sh` clones commit `9b57e59` (2025-08-27) into `third_party/SuSe`, applies
the patches and builds:

| Binary | Counters | Used for |
|---|---|---|
| `summary_selector` | 128-bit (as published) | E1: SuSe, FIFO and Random strategies (`results/suse_runs/nasdaq_grid.json`) |
| `summary_selector_wide` | 512-bit | E1: SuSe without wrap-around (`nasdaq_suse_wide.json`), E1b, E2b |
| `summary_selector_unbounded` | arbitrary precision | E10: windows much larger than the summary (Table 4) |
| `suse_tests` | | the authors' unit tests; run by `setup_suse.sh` |

## Patches

* `patches/0001-nfa-fix-undefined-behaviour.patch` fixes two cases of undefined behaviour in `src/nfa.cpp` that
  break Kleene queries under clang/libc++. First, `eliminate_epsilon_transitions` iterated over an
  `std::unordered_set` while inserting into it (iterator invalidation); it now iterates over a snapshot, and the
  outer fixpoint loop still picks up new targets. Second, `kleene()` left `new_start.is_final` uninitialised; it is
  now `false`. Without these fixes every Kleene query returned 0 matches on macOS and 5 of the authors' unit tests
  failed. With them all tests pass, and the `suse` and `fifo` outputs are identical to the authors' Linux build run
  in Docker on the checked streams. (`random` differs value by value between libc++ and libstdc++, because
  `std::uniform_int_distribution` is implemented differently. Both are standard-conforming.)
* `patches/0002-selectable-counter-width.patch` adds a compile-time choice of the match-counter type in
  `src/summary_selector.cpp`: `SUSE_WIDE_COUNTERS` (512 bits) or `SUSE_UNBOUNDED_COUNTERS` (`cpp_int`). The authors
  count in `uint128_t`, which wraps around silently at about 3.4·10³⁸, while the true aggregates of their own NASDAQ
  benchmark reach 10⁵⁸. The algorithms are unchanged; where no counter overflows, the outputs equal those of the
  128-bit build.

`CMakeLists.txt` differs from the authors' build only in taking Boost from the system instead of a 7z download and
in dropping `-Werror`, because Apple clang emits extra warnings. On macOS, `setup_suse.sh` points CMake to
Homebrew's Boost, because Boost headers shipped with Anaconda pull in an incompatible fmt.
