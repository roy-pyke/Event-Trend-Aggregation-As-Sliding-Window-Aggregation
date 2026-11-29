// Prints the automaton that bench_v2 compiles for a regex (abax::compile, skip-till-any-match policy), in the text
// format read by AbaxAutomaton.java, so that the Flink jobs run exactly the programs of the C++ engines.
//   build: c++ -O2 -std=c++20 -I../../../src -o export_automaton export_automaton.cpp
//   usage: export_automaton 'E(H|K)*E' [policy]  > automaton.txt
// Format (one item per line):
//   regex RX | n N | init I | final f_0 .. f_{n-1} | nsym S | sym ID CHAR PLAIN
//   right ID NEEDS_TMP GENERAL K dst src ...   (row step  r <- r M_c,  kernel.hpp step_row)
//   left  ID NEEDS_TMP GENERAL K dst src ...   (matrix step F <- M_c F, kernel.hpp mul_left)
#include <cstdio>
#include <string>

#include "abax/automaton.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s REGEX [policy]\n", argv[0]);
    return 2;
  }
  const abax::Automaton A = abax::compile(argv[1], abax::parse_policy(argc > 2 ? argv[2] : "any"));
  std::printf("regex %s\nn %d\ninit %d\nfinal", argv[1], A.n, A.init);
  for (int q = 0; q < A.n; ++q) std::printf(" %d", A.is_final[q] ? 1 : 0);
  std::printf("\nnsym %d\n", A.nsym);
  for (int s = 0; s < A.nsym; ++s) std::printf("sym %d %c %d\n", s, A.sym_char[s], A.plain[s] ? 1 : 0);
  auto prog = [](const char* tag, int s, const abax::Program& p) {
    std::printf("%s %d %d %d %zu", tag, s, p.needs_tmp ? 1 : 0, p.general ? 1 : 0, p.ops.size());
    for (const auto& [d, r] : p.ops) std::printf(" %d %d", d, r);
    std::printf("\n");
  };
  for (int s = 0; s < A.nsym; ++s) prog("right", s, A.right[s]);
  for (int s = 0; s < A.nsym; ++s) prog("left", s, A.left[s]);
  for (int s = 0; s < A.nsym; ++s)
    if (A.sym(A.sym_char[s]) != s) {
      std::fprintf(stderr, "symbol table mismatch\n");
      return 1;
    }
  return 0;
}
