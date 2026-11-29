// Regular expression -> minimal trim DFA, plus the per-symbol "update programs" used by all engines.
//
// Syntax (same as SuSe): single-character symbols, concatenation, '|', '*', '+', '?', '.', parentheses.
// A DFA is unambiguous, so runs of the skip-automaton correspond one-to-one to matching index sets.
//
// Beyond skip-till-any-match.  Tag every event of a window as taken or skipped.  A match semantics is *regular* if
// the tagged windows that are matches form a regular language (closed under prepending and appending skipped
// events).  A DFA for that language has two partial functions per event type c: take (delta) and skip, and the
// event acts on the counters of partial matches as the matrix  M_c = S_c + T_c.  Skip-till-any-match is S_c = I.
// Supported here:
//   * negation      "A!BC", "A![BD]C": no event of the listed types between the two neighbouring events of a match;
//   * Policy::Next        skip-till-next-match: an event that can extend a partial match must not be skipped
//                         (a match may end at any accepting point);
//   * Policy::Contiguous  the events of a match are adjacent in the stream.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace abax {

// A sequence of in-place vector updates  x[dst] += x[src]  that realises  x <- x + (linear map)(x_old).
// If the dependency graph is cyclic the program is executed through a temporary (needs_tmp).
struct Program {
  std::vector<std::pair<int, int>> ops;  // (dst, src), in a valid in-place order when !needs_tmp
  bool needs_tmp = false;
  bool general = false;                  // ops are ALL arcs of the map:  x_new[dst] = sum of x_old[src]  (implies needs_tmp)

  static Program arcs(std::vector<std::pair<int, int>> raw) {
    Program p;
    p.ops = std::move(raw);
    p.needs_tmp = p.general = true;
    return p;
  }
  static Program build(std::vector<std::pair<int, int>> raw) {
    Program p;
    const int m = static_cast<int>(raw.size());
    // op j must run before op i whenever op i modifies what op j reads (dst_i == src_j), i != j
    std::vector<std::vector<int>> succ(m);
    std::vector<int> indeg(m, 0);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < m; ++j)
        if (i != j && raw[i].first == raw[j].second) {
          succ[j].push_back(i);
          ++indeg[i];
        }
    std::vector<int> order, ready;
    for (int i = 0; i < m; ++i)
      if (!indeg[i]) ready.push_back(i);
    while (!ready.empty()) {
      const int u = ready.back();
      ready.pop_back();
      order.push_back(u);
      for (int v : succ[u])
        if (--indeg[v] == 0) ready.push_back(v);
    }
    if (static_cast<int>(order.size()) == m) {
      for (int i : order) p.ops.push_back(raw[i]);
    } else {
      p.ops = std::move(raw);
      p.needs_tmp = true;
    }
    return p;
  }
};

struct Automaton {
  int n = 0;                       // number of states
  int init = 0;
  std::vector<std::uint8_t> is_final;
  int nsym = 0;                    // number of relevant symbols (symbols that label at least one transition)
  std::array<std::int16_t, 256> sym_of{};  // char -> symbol id, or -1 if the symbol is irrelevant for the query
  std::vector<char> sym_char;
  std::vector<std::vector<int>> delta;                   // delta[sym][state] = successor or -1
  std::vector<std::vector<std::pair<int, int>>> edges;   // edges[sym] = (src, dst)
  std::vector<std::vector<int>> skip;                    // skip[sym][state] = state of a partial match that does not
                                                         // consume an event of this type (-1: it is discarded)
  std::vector<std::uint8_t> plain;                       // skip[sym] is the identity:  M_c = I + T_c
  bool any_match = true;                                 // all symbols plain (skip-till-any-match, no negation)
  std::vector<Program> right;      // row-vector step  r <- r M_c:  r[dst] += r[src]   (plain symbols)
  std::vector<Program> left;       // matrix step      F <- M_c F:  row[src] += row[dst]
  std::vector<std::vector<int>> final_src;  // final_src[sym] = states p with delta(p, sym) final
  std::vector<std::uint8_t> starts;         // symbol labels a transition out of the initial state
  std::vector<std::uint8_t> unimodular;     // I + T_c has determinant +-1 (inverse is integral)
  std::vector<std::uint8_t> invertible;     // I + T_c is invertible over the rationals
  bool finite_language = false;
  int longest_word = 0;            // length of the longest accepted word (finite languages only)
  std::string regex;

  bool all_invertible() const { return std::all_of(invertible.begin(), invertible.end(), [](auto b) { return b; }); }
  bool all_unimodular() const { return std::all_of(unimodular.begin(), unimodular.end(), [](auto b) { return b; }); }
  int sym(char c) const { return sym_of[static_cast<unsigned char>(c)]; }
};

namespace detail {

struct Node {
  enum Kind { Eps, Sym, Any, Cat, Alt, Star } kind;
  char c = 0;
  std::string guard;  // Sym/Any: event types that must not occur between the previous event of the match and this one
  std::shared_ptr<Node> a, b;
};
using NodeP = std::shared_ptr<Node>;

class Parser {
 public:
  explicit Parser(const std::string& s) : s_(s) {}
  NodeP parse() {
    auto t = alt();
    if (pos_ != s_.size()) throw std::invalid_argument("regex: trailing input at " + std::to_string(pos_));
    return t;
  }

 private:
  const std::string& s_;
  std::size_t pos_ = 0;
  int peek() const { return pos_ < s_.size() ? static_cast<unsigned char>(s_[pos_]) : -1; }
  static NodeP mk(Node::Kind k, NodeP a = nullptr, NodeP b = nullptr, char c = 0) {
    auto n = std::make_shared<Node>();
    n->kind = k; n->a = std::move(a); n->b = std::move(b); n->c = c;
    return n;
  }
  NodeP alt() {
    auto node = cat();
    while (peek() == '|') { ++pos_; node = mk(Node::Alt, node, cat()); }
    return node;
  }
  NodeP cat() {
    NodeP node;
    while (peek() != -1 && peek() != '|' && peek() != ')') {
      auto nxt = rep();
      node = node ? mk(Node::Cat, node, nxt) : nxt;
    }
    return node ? node : mk(Node::Eps);
  }
  NodeP rep() {
    auto node = atom();
    while (peek() == '*' || peek() == '+' || peek() == '?') {
      const char op = s_[pos_++];
      if (op == '*') node = mk(Node::Star, node);
      else if (op == '+') node = mk(Node::Cat, node, mk(Node::Star, node));
      else node = mk(Node::Alt, node, mk(Node::Eps));
    }
    return node;
  }
  NodeP atom() {
    const int c = peek();
    if (c == -1) throw std::invalid_argument("regex: unexpected end");
    if (c == '(') {
      ++pos_;
      auto node = alt();
      if (peek() != ')') throw std::invalid_argument("regex: expected ) at " + std::to_string(pos_));
      ++pos_;
      return node;
    }
    if (c == '*' || c == '+' || c == '?' || c == '|' || c == ')')
      throw std::invalid_argument("regex: unexpected operator at " + std::to_string(pos_));
    if (c == '!') {  // negation guard for the next symbol:  !B  or  ![BD]
      ++pos_;
      std::string g;
      if (peek() == '[') {
        ++pos_;
        while (peek() != -1 && peek() != ']') g.push_back(s_[pos_++]);
        if (peek() != ']') throw std::invalid_argument("regex: expected ] at " + std::to_string(pos_));
        ++pos_;
      } else if (peek() != -1) {
        g.push_back(s_[pos_++]);
      }
      const int d = peek();
      if (g.empty() || d == -1 || d == '(' || d == '*' || d == '+' || d == '?' || d == '|' || d == ')' || d == '!')
        throw std::invalid_argument("regex: a negation must be followed by a symbol, at " + std::to_string(pos_));
      ++pos_;
      auto node = d == '.' ? mk(Node::Any) : mk(Node::Sym, nullptr, nullptr, static_cast<char>(d));
      node->guard = g;
      return node;
    }
    ++pos_;
    return c == '.' ? mk(Node::Any) : mk(Node::Sym, nullptr, nullptr, static_cast<char>(c));
  }
};

inline void collect_symbols(const NodeP& t, std::set<char>& acc) {
  if (!t) return;
  if (t->kind == Node::Sym) acc.insert(t->c);
  for (char g : t->guard) acc.insert(g);
  collect_symbols(t->a, acc);
  collect_symbols(t->b, acc);
}

struct Thompson {
  std::vector<std::set<int>> eps;
  std::vector<std::map<char, std::set<int>>> sym;
  const std::vector<char>& alphabet;
  explicit Thompson(const std::vector<char>& al) : alphabet(al) {}
  int fresh() {
    eps.emplace_back();
    sym.emplace_back();
    return static_cast<int>(eps.size()) - 1;
  }
  std::pair<int, int> build(const NodeP& t) {
    const int s = fresh(), f = fresh();
    switch (t->kind) {
      case Node::Eps: eps[s].insert(f); break;
      case Node::Sym: sym[s][t->c].insert(f); break;
      case Node::Any:
        for (char c : alphabet) sym[s][c].insert(f);
        break;
      case Node::Cat: {
        auto a = build(t->a);
        auto b = build(t->b);
        eps[s].insert(a.first); eps[a.second].insert(b.first); eps[b.second].insert(f);
        break;
      }
      case Node::Alt: {
        auto a = build(t->a);
        auto b = build(t->b);
        eps[s].insert(a.first); eps[s].insert(b.first); eps[a.second].insert(f); eps[b.second].insert(f);
        break;
      }
      case Node::Star: {
        auto a = build(t->a);
        eps[s].insert(a.first); eps[s].insert(f); eps[a.second].insert(a.first); eps[a.second].insert(f);
        break;
      }
    }
    return {s, f};
  }
};

}  // namespace detail

// Compile `regex` to a minimal trim DFA.  `extra_alphabet` adds symbols for the wildcard '.' to range over.
inline Automaton compile_tagged(const std::string& regex, const std::string& extra_alphabet = "");

inline Automaton compile(const std::string& regex, const std::string& extra_alphabet = "") {
  using namespace detail;
  if (regex.find('!') != std::string::npos) return compile_tagged(regex, extra_alphabet);
  const NodeP tree = Parser(regex).parse();
  std::set<char> symset;
  collect_symbols(tree, symset);
  for (char c : extra_alphabet) symset.insert(c);
  const std::vector<char> alphabet(symset.begin(), symset.end());

  Thompson th(alphabet);
  const auto [s, f] = th.build(tree);
  auto closure = [&](std::set<int> st) {
    std::vector<int> stack(st.begin(), st.end());
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      for (int v : th.eps[u])
        if (st.insert(v).second) stack.push_back(v);
    }
    return st;
  };

  // subset construction
  std::map<std::set<int>, int> index;
  std::vector<std::set<int>> order;
  std::vector<std::map<char, int>> trans;
  index[closure({s})] = 0;
  order.push_back(closure({s}));
  trans.emplace_back();
  for (std::size_t i = 0; i < order.size(); ++i) {
    for (char c : alphabet) {
      std::set<int> nxt;
      for (int u : order[i]) {
        auto it = th.sym[u].find(c);
        if (it != th.sym[u].end()) nxt.insert(it->second.begin(), it->second.end());
      }
      if (nxt.empty()) continue;
      nxt = closure(nxt);
      auto [it, fresh] = index.emplace(nxt, static_cast<int>(order.size()));
      if (fresh) {
        order.push_back(nxt);
        trans.emplace_back();
      }
      trans[i][c] = it->second;
    }
  }
  const int total = static_cast<int>(order.size());
  std::vector<char> fin(total, 0);
  for (int i = 0; i < total; ++i) fin[i] = order[i].count(f) ? 1 : 0;

  // trim (co-reachability)
  std::vector<std::vector<int>> rev(total);
  for (int p = 0; p < total; ++p)
    for (auto& [c, q] : trans[p]) rev[q].push_back(p);
  std::vector<char> live(total, 0);
  std::vector<int> stack;
  for (int i = 0; i < total; ++i)
    if (fin[i]) { live[i] = 1; stack.push_back(i); }
  while (!stack.empty()) {
    const int u = stack.back();
    stack.pop_back();
    for (int v : rev[u])
      if (!live[v]) { live[v] = 1; stack.push_back(v); }
  }

  Automaton A;
  A.regex = regex;
  A.sym_of.fill(-1);
  if (!live[0]) {  // empty language
    A.n = 1;
    A.is_final = {0};
    return A;
  }

  // Moore minimisation on live states (a missing transition goes to an implicit dead sink = -1)
  std::vector<int> block(total, -1);
  for (int q = 0; q < total; ++q)
    if (live[q]) block[q] = fin[q];
  for (;;) {
    std::map<std::pair<int, std::vector<int>>, int> ids;
    std::vector<int> nb(total, -1);
    for (int q = 0; q < total; ++q) {
      if (!live[q]) continue;
      std::vector<int> sig;
      for (char c : alphabet) {
        auto it = trans[q].find(c);
        sig.push_back(it != trans[q].end() && live[it->second] ? block[it->second] : -1);
      }
      nb[q] = ids.emplace(std::make_pair(block[q], sig), static_cast<int>(ids.size())).first->second;
    }
    std::set<int> old_ids;
    for (int q = 0; q < total; ++q)
      if (live[q]) old_ids.insert(block[q]);
    const bool stable = ids.size() == old_ids.size();
    block = nb;
    if (stable) break;
  }
  // renumber blocks in BFS order from the initial state (stable, deterministic numbering)
  std::map<int, int> remap;
  std::vector<int> rep;
  remap[block[0]] = 0;
  rep.push_back(0);
  for (std::size_t i = 0; i < rep.size(); ++i)
    for (char c : alphabet) {
      auto it = trans[rep[i]].find(c);
      if (it == trans[rep[i]].end() || !live[it->second]) continue;
      if (remap.emplace(block[it->second], static_cast<int>(rep.size())).second) rep.push_back(it->second);
    }
  A.n = static_cast<int>(rep.size());
  A.init = 0;
  A.is_final.assign(A.n, 0);
  for (int b = 0; b < A.n; ++b) A.is_final[b] = fin[rep[b]];

  for (char c : alphabet) {
    std::vector<int> row(A.n, -1);
    bool any = false;
    for (int b = 0; b < A.n; ++b) {
      auto it = trans[rep[b]].find(c);
      if (it != trans[rep[b]].end() && live[it->second]) {
        row[b] = remap[block[it->second]];
        any = true;
      }
    }
    if (!any) continue;
    A.sym_of[static_cast<unsigned char>(c)] = static_cast<std::int16_t>(A.nsym++);
    A.sym_char.push_back(c);
    A.delta.push_back(row);
  }

  for (int c = 0; c < A.nsym; ++c) {
    std::vector<std::pair<int, int>> e, r, l;
    std::vector<int> fs;
    for (int p = 0; p < A.n; ++p) {
      const int q = A.delta[c][p];
      if (q < 0) continue;
      e.emplace_back(p, q);
      r.emplace_back(q, p);  // r[q] += r[p]
      l.emplace_back(p, q);  // row[p] += row[q]
      if (A.is_final[q]) fs.push_back(p);
    }
    A.edges.push_back(e);
    A.right.push_back(Program::build(r));
    A.left.push_back(Program::build(l));
    A.final_src.push_back(fs);
    A.starts.push_back(A.delta[c][A.init] >= 0);
    // I + T_c for a partial function delta_c: singular iff delta_c has an even cycle; unimodular iff acyclic
    bool has_cycle = false, even_cycle = false;
    for (int p = 0; p < A.n; ++p) {
      int q = p, len = 0;
      do {
        q = A.delta[c][q];
        ++len;
      } while (q >= 0 && q != p && len <= A.n);
      if (q == p) {
        has_cycle = true;
        if (len % 2 == 0) even_cycle = true;
      }
    }
    A.unimodular.push_back(!has_cycle);
    A.invertible.push_back(!even_cycle);
  }

  // finiteness: the DFA (all states useful) accepts a finite language iff its transition graph is acyclic
  std::vector<int> color(A.n, 0), depth(A.n, 0);
  bool cyclic = false;
  auto dfs = [&](auto&& self, int u) -> void {
    color[u] = 1;
    for (int c = 0; c < A.nsym; ++c) {
      const int v = A.delta[c][u];
      if (v < 0) continue;
      if (color[v] == 1) cyclic = true;
      else if (color[v] == 0) self(self, v);
      if (!cyclic) depth[u] = std::max(depth[u], depth[v] + 1);
    }
    color[u] = 2;
  };
  dfs(dfs, A.init);
  A.finite_language = !cyclic;
  A.longest_word = cyclic ? -1 : depth[A.init];
  std::vector<int> ident(A.n);
  for (int q = 0; q < A.n; ++q) ident[q] = q;
  A.skip.assign(A.nsym, ident);
  A.plain.assign(A.nsym, 1);
  // step_row and the weighted kernels copy a row into a fixed buffer of 64 numbers (as finish_tagged checks)
  if (A.n > 64) throw std::invalid_argument("automaton has more than 64 states");
  return A;
}

// ------------------------------------------------------------------------------------------------
// Regular match semantics beyond skip-till-any-match (see the header comment).
enum class Policy { Any, Next, Contiguous };

inline Policy parse_policy(const std::string& s) {
  if (s == "any" || s.empty()) return Policy::Any;
  if (s == "next") return Policy::Next;
  if (s == "contiguous") return Policy::Contiguous;
  throw std::invalid_argument("unknown policy " + s + " (any|next|contiguous)");
}

namespace detail {

// DFA over tagged symbols: for base symbol c, tagged symbol c = "take an event of type c", K + c = "skip" it.
struct TDfa {
  int K = 0;
  std::vector<std::vector<int>> tr;  // tr[state][tagged symbol] = successor or -1; state 0 is initial
  std::vector<char> fin;
};

// trim, minimise, renumber, and assemble the Automaton.  chars[c] is the character of base symbol c; if
// other >= 0, base symbol `other` stands for every character that is not listed.
inline Automaton finish_tagged(const TDfa& raw, const std::vector<char>& chars, int other, const std::string& regex) {
  const int total = static_cast<int>(raw.tr.size()), K = raw.K, T = 2 * K;
  std::vector<std::vector<int>> rev(total);
  for (int p = 0; p < total; ++p)
    for (int t = 0; t < T; ++t)
      if (raw.tr[p][t] >= 0) rev[raw.tr[p][t]].push_back(p);
  std::vector<char> live(total, 0);
  std::vector<int> stack;
  for (int i = 0; i < total; ++i)
    if (raw.fin[i]) { live[i] = 1; stack.push_back(i); }
  while (!stack.empty()) {
    const int u = stack.back();
    stack.pop_back();
    for (int v : rev[u])
      if (!live[v]) { live[v] = 1; stack.push_back(v); }
  }
  Automaton A;
  A.regex = regex;
  A.sym_of.fill(-1);
  if (!live[0]) {
    A.n = 1;
    A.is_final = {0};
    return A;
  }
  auto succ = [&](int q, int t) { return raw.tr[q][t] >= 0 && live[raw.tr[q][t]] ? raw.tr[q][t] : -1; };
  std::vector<int> block(total, -1);
  for (int q = 0; q < total; ++q)
    if (live[q]) block[q] = raw.fin[q];
  for (;;) {
    std::map<std::pair<int, std::vector<int>>, int> ids;
    std::vector<int> nb(total, -1);
    for (int q = 0; q < total; ++q) {
      if (!live[q]) continue;
      std::vector<int> sig(T);
      for (int t = 0; t < T; ++t) sig[t] = succ(q, t) >= 0 ? block[succ(q, t)] : -1;
      nb[q] = ids.emplace(std::make_pair(block[q], sig), static_cast<int>(ids.size())).first->second;
    }
    std::set<int> old_ids;
    for (int q = 0; q < total; ++q)
      if (live[q]) old_ids.insert(block[q]);
    const bool stable = ids.size() == old_ids.size();
    block = nb;
    if (stable) break;
  }
  std::map<int, int> remap;
  std::vector<int> rep;
  remap[block[0]] = 0;
  rep.push_back(0);
  for (std::size_t i = 0; i < rep.size(); ++i)
    for (int t = 0; t < T; ++t) {
      const int q = succ(rep[i], t);
      if (q >= 0 && remap.emplace(block[q], static_cast<int>(rep.size())).second) rep.push_back(q);
    }
  A.n = static_cast<int>(rep.size());
  if (A.n > 64) throw std::invalid_argument("automaton has more than 64 states");
  A.init = 0;
  A.is_final.assign(A.n, 0);
  for (int b = 0; b < A.n; ++b) A.is_final[b] = raw.fin[rep[b]];

  for (int c = 0; c < K; ++c) {
    std::vector<int> take(A.n, -1), skip(A.n, -1);
    bool any = false, ident = true;
    for (int b = 0; b < A.n; ++b) {
      const int q = succ(rep[b], c), r = succ(rep[b], K + c);
      if (q >= 0) { take[b] = remap[block[q]]; any = true; }
      if (r >= 0) skip[b] = remap[block[r]];
      if (skip[b] != b) ident = false;
    }
    if (!any && ident) continue;  // the symbol does not influence any partial match
    if (skip[A.init] != A.init) throw std::logic_error("tagged automaton: the initial state must wait");
    const auto id = static_cast<std::int16_t>(A.nsym++);
    if (c == other) {  // every character that is not a base symbol of its own
      for (int ch = 0; ch < 256; ++ch) {
        bool listed = false;
        for (int x = 0; x < K; ++x) listed = listed || (x != other && chars[x] == static_cast<char>(ch));
        if (!listed) A.sym_of[static_cast<std::size_t>(ch)] = id;
      }
    } else {
      A.sym_of[static_cast<unsigned char>(chars[c])] = id;
    }
    A.sym_char.push_back(c == other ? '~' : chars[c]);
    A.delta.push_back(take);
    A.skip.push_back(skip);
    A.plain.push_back(ident);
    if (!ident) A.any_match = false;
  }

  for (int c = 0; c < A.nsym; ++c) {
    std::vector<std::pair<int, int>> e, r, l;
    std::vector<int> fs;
    for (int p = 0; p < A.n; ++p) {
      const int q = A.delta[c][p];
      if (q < 0) continue;
      e.emplace_back(p, q);
      r.emplace_back(q, p);
      l.emplace_back(p, q);
      if (A.is_final[q]) fs.push_back(p);
    }
    A.edges.push_back(e);
    A.final_src.push_back(fs);
    A.starts.push_back(A.delta[c][A.init] >= 0);
    if (A.plain[c]) {
      A.right.push_back(Program::build(r));
      A.left.push_back(Program::build(l));
      bool has_cycle = false, even_cycle = false;
      for (int p = 0; p < A.n; ++p) {
        int q = p, len = 0;
        do {
          q = A.delta[c][q];
          ++len;
        } while (q >= 0 && q != p && len <= A.n);
        if (q == p) {
          has_cycle = true;
          if (len % 2 == 0) even_cycle = true;
        }
      }
      A.unimodular.push_back(!has_cycle);
      A.invertible.push_back(!even_cycle);
    } else {  // M_c = S_c + T_c: all arcs, executed through a temporary
      for (int p = 0; p < A.n; ++p)
        if (A.skip[c][p] >= 0) {
          r.emplace_back(A.skip[c][p], p);
          l.emplace_back(p, A.skip[c][p]);
        }
      A.right.push_back(Program::arcs(r));
      A.left.push_back(Program::arcs(l));
      A.unimodular.push_back(0);
      A.invertible.push_back(0);
    }
  }

  // number of taken events is bounded iff the graph of takes and non-trivial skips is acyclic
  std::vector<int> color(A.n, 0), depth(A.n, 0);
  bool cyclic = false;
  auto dfs = [&](auto&& self, int u) -> void {
    color[u] = 1;
    for (int c = 0; c < A.nsym; ++c)
      for (int v : {A.delta[c][u], A.skip[c][u]}) {
        if (v < 0 || (v == u && v == A.skip[c][u] && v != A.delta[c][u])) continue;
        if (color[v] == 1) cyclic = true;
        else if (color[v] == 0) self(self, v);
        if (!cyclic) depth[u] = std::max(depth[u], depth[v] + 1);
      }
    color[u] = 2;
  };
  dfs(dfs, A.init);
  A.finite_language = !cyclic;
  A.longest_word = cyclic ? -1 : depth[A.init];
  return A;
}

}  // namespace detail

// Skip-till-any-match with negation guards, through the tagged construction (also valid without guards, where
// it yields the same automaton as compile()).
inline Automaton compile_tagged(const std::string& regex, const std::string& extra_alphabet) {
  using namespace detail;
  const NodeP tree = Parser(regex).parse();
  std::set<char> symset;
  collect_symbols(tree, symset);
  for (char c : extra_alphabet) symset.insert(c);
  const std::vector<char> alphabet(symset.begin(), symset.end());
  const int K = static_cast<int>(alphabet.size());
  auto idx = [&](char c) { return static_cast<int>(std::lower_bound(alphabet.begin(), alphabet.end(), c) - alphabet.begin()); };

  // Thompson construction over tagged symbols; an atom is  (skip of every type not in its guard)* take
  std::vector<std::vector<int>> eps;
  std::vector<std::vector<std::pair<int, int>>> tr;
  auto fresh = [&] {
    eps.emplace_back();
    tr.emplace_back();
    return static_cast<int>(eps.size()) - 1;
  };
  auto build = [&](auto&& self, const NodeP& t) -> std::pair<int, int> {
    const int s = fresh(), f = fresh();
    switch (t->kind) {
      case Node::Eps: eps[s].push_back(f); break;
      case Node::Sym:
      case Node::Any:
        for (int x = 0; x < K; ++x)
          if (t->guard.find(alphabet[x]) == std::string::npos) tr[s].emplace_back(K + x, s);
        if (t->kind == Node::Sym) tr[s].emplace_back(idx(t->c), f);
        else
          for (int x = 0; x < K; ++x) tr[s].emplace_back(x, f);
        break;
      case Node::Cat: {
        const auto a = self(self, t->a);
        const auto b = self(self, t->b);
        eps[s].push_back(a.first); eps[a.second].push_back(b.first); eps[b.second].push_back(f);
        break;
      }
      case Node::Alt: {
        const auto a = self(self, t->a);
        const auto b = self(self, t->b);
        eps[s].push_back(a.first); eps[s].push_back(b.first); eps[a.second].push_back(f); eps[b.second].push_back(f);
        break;
      }
      case Node::Star: {
        const auto a = self(self, t->a);
        eps[s].push_back(a.first); eps[s].push_back(f); eps[a.second].push_back(a.first); eps[a.second].push_back(f);
        break;
      }
    }
    return {s, f};
  };
  const auto [s0, f0] = build(build, tree);
  const int lead = fresh(), tail = fresh();  // skipped events before the first and after the last event of a match
  eps[lead].push_back(s0);
  eps[f0].push_back(tail);
  for (int x = 0; x < K; ++x) {
    tr[lead].emplace_back(K + x, lead);
    tr[tail].emplace_back(K + x, tail);
  }
  auto closure = [&](std::set<int> st) {
    std::vector<int> stack(st.begin(), st.end());
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      for (int v : eps[u])
        if (st.insert(v).second) stack.push_back(v);
    }
    return st;
  };
  TDfa raw;
  raw.K = K;
  std::map<std::set<int>, int> index;
  std::vector<std::set<int>> order;
  index[closure({lead})] = 0;
  order.push_back(closure({lead}));
  raw.tr.emplace_back(2 * K, -1);
  for (std::size_t i = 0; i < order.size(); ++i) {
    for (int t = 0; t < 2 * K; ++t) {
      std::set<int> nxt;
      for (int u : order[i])
        for (const auto& [sym, v] : tr[u])
          if (sym == t) nxt.insert(v);
      if (nxt.empty()) continue;
      nxt = closure(nxt);
      auto [it, isnew] = index.emplace(nxt, static_cast<int>(order.size()));
      if (isnew) {
        order.push_back(nxt);
        raw.tr.emplace_back(2 * K, -1);
      }
      raw.tr[i][t] = it->second;
    }
    if (order.size() > 4096) throw std::invalid_argument("regex: automaton too large");
  }
  raw.fin.resize(order.size());
  for (std::size_t i = 0; i < order.size(); ++i) raw.fin[i] = order[i].count(tail) ? 1 : 0;
  return finish_tagged(raw, alphabet, -1, regex);
}

// Compile under a selection policy.  Negation guards are available with Policy::Any only.
inline Automaton compile(const std::string& regex, Policy policy, const std::string& extra_alphabet = "") {
  using namespace detail;
  if (policy == Policy::Any) return compile(regex, extra_alphabet);
  if (regex.find('!') != std::string::npos) throw std::invalid_argument("negation is only supported with policy any");
  const Automaton D = compile(regex, extra_alphabet);
  if (D.nsym == 0) return D;
  const bool contiguous = policy == Policy::Contiguous;
  TDfa raw;
  raw.K = D.nsym + (contiguous ? 1 : 0);   // contiguity: one more base symbol for all other event types
  const int K = raw.K, start = 0, done = D.n + 1;
  raw.tr.assign(static_cast<std::size_t>(D.n) + 2, std::vector<int>(2 * static_cast<std::size_t>(K), -1));
  raw.fin.assign(static_cast<std::size_t>(D.n) + 2, 0);
  raw.fin[start] = D.is_final[D.init];
  raw.fin[done] = 1;
  for (int q = 0; q < D.n; ++q) raw.fin[1 + q] = D.is_final[q];
  for (int c = 0; c < K; ++c) {
    const bool real = c < D.nsym;
    raw.tr[start][K + c] = start;   // before the first event of the match: wait
    raw.tr[done][K + c] = done;     // after the last one
    if (real && D.delta[c][D.init] >= 0) raw.tr[start][c] = 1 + D.delta[c][D.init];
    for (int q = 0; q < D.n; ++q) {
      const int to = real ? D.delta[c][q] : -1;
      if (to >= 0) raw.tr[1 + q][c] = 1 + to;
      if (!contiguous && to < 0) raw.tr[1 + q][K + c] = 1 + q;        // irrelevant here: skip
      else if (D.is_final[q]) raw.tr[1 + q][K + c] = done;            // the match ends before this event
    }
  }
  std::vector<char> chars = D.sym_char;
  if (contiguous) chars.push_back('\0');
  Automaton A = finish_tagged(raw, chars, contiguous ? D.nsym : -1, regex);
  return A;
}

}  // namespace abax
