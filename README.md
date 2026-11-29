# Event Trend Aggregation as Sliding-Window Aggregation

Code, benchmark drivers, experiment scripts and raw measurements for the paper

> Rui Wang. *Event Trend Aggregation as Sliding-Window Aggregation: Window-Independent Plans for Fine Slides over
> Large Windows.* 2026. [`arxiv/paper.pdf`](arxiv/paper.pdf)

**Status.** Preprint; not peer-reviewed. The acknowledgments of the paper state how generative AI was used.

Event trend aggregation counts or aggregates the subsequence matches of a regular expression in a sliding window.
Mapping an event of type `c` to the matrix `I + T_c`, with `T_c` the transitions of the pattern's automaton on `c`,
turns a window into a matrix product, so the problem is sliding-window aggregation over a non-commutative monoid.
The library **Abax** implements the plans of the paper for this product (RowStack, RowStack-RT, Inverse), the
counter layouts of prior work as further plans, a calibrated plan selector and a vector smooth histogram.

## Layout

| Path | Contents |
|---|---|
| [`arxiv/`](arxiv) | The paper: `paper.pdf` and the LaTeX sources as uploaded to arXiv (`main.tex`, `main.bbl`, figures). |
| [`src/abax/`](src/abax) | Header-only C++20 library: automata, event-matrix kernels, window engines, query drivers, number types, plan selector, histogram, out-of-order engine, semirings, and the plans of prior work. |
| [`examples/quickstart.cpp`](examples/quickstart.cpp) | A short program that counts matches over a sliding window. Start here. |
| [`tests/`](tests) | Randomised differential tests of every engine against a big-integer oracle. |
| [`bench/`](bench) | Benchmark drivers (`key=value` arguments, JSON output) called by the experiment scripts. |
| [`experiments/`](experiments) | `v2/run2.py` runs the experiments of the paper, `v2/plots2.py` turns the measurements into every figure, table row and number of the paper, `v2/convert_*.py` build the real streams. `run.py`, `e1_*.py` and `plots.py` are the first experiment campaign, which still supplies the numbers on the SuSe benchmark. |
| [`results/`](results) | Raw measurements (JSON). `results/v2/` belongs to `experiments/v2/`. |
| [`paper2/`](paper2), [`paper/numbers.tex`](paper/numbers.tex) | Generated files: the number macros, table rows and figures that `plots2.py` writes, and the macros of the first campaign that it reads. |
| [`proto/`](proto) | Exact Python reference implementation, cross-checked against brute-force enumeration. |
| [`baselines/ibm_swag/`](baselines/ibm_swag) | Headers of the IBM sliding-window-aggregators library (Apache License 2.0, upstream commit in `UPSTREAM_COMMIT.txt`), used for the ablation. |
| [`baselines/suse/`](baselines/suse), [`scripts/`](scripts) | Build files and two patches for the SuSe authors' code, and scripts that fetch and build it. SuSe has no license file, so its code is not redistributed here. |
| [`data/`](data) | Provenance, statistics and checksums of the streams. The streams themselves are not included. |

The measurements and scripts also cover experiments that the arXiv version of the paper does not report (key
scaling, multiple cores, out-of-order events, Flink, enumeration engines, match sampling).

## Build and test

Requirements: a C++20 compiler with `unsigned __int128` (Clang or GCC on a 64-bit target), CMake 3.16 or newer and
GMP with its C++ bindings; Python 3.10 or newer with `numpy` and `matplotlib` for the scripts. The measurements were
taken on macOS (Apple M4 Pro) with Apple clang 17.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
build/test_engines 1      # differential tests, a few seconds
build/quickstart          # count matches of A(B|C)*D over a toy stream
```

## From the measurements to the numbers of the paper

```bash
python3 experiments/v2/plots2.py
```

rewrites `paper2/numbers2.tex`, `paper2/table2_*.tex`, `paper2/claims2.json` and `paper2/figs/` from `results/`.
The macros and table rows come out identical to the committed files, apart from the time stamp in the first line of
`numbers2.tex`; the figures are redrawn. Every number in the text of the paper is one of these macros, and `claims2.json` records
how each was computed.

## Re-running the experiments

The streams are built from public datasets, which this repository does not copy:

* Citi Bike trips of July 2023, the Google cluster trace of 2011, REES46 e-commerce events of October 2019, the
  DEBS 2022 Grand Challenge trades and the BPI Challenge 2017 log: download them (references [9], [13], [24], [52]
  and [53] of the paper) and convert them with `experiments/v2/convert_*.py`; `convert_all.sh` shows the calls.
  `data/v2/*.json` lists the size and statistics of every converted stream.
* The SuSe benchmark streams (NASDAQ, Citi Bike): `scripts/setup_suse.sh` and `scripts/prepare_data.py`, checked
  against `data/SHA256SUMS`.
* Synthetic streams: `experiments/v2/gen_streams.py`.

`python3 experiments/v2/run2.py <experiment> ...` then runs an experiment and appends its records to
`results/v2/<experiment>.json`; the docstring of `run2.py` describes the protocol (separate processes, repetitions,
time budgets). Its binaries are expected in `build2/` (set `ABAX_BUILD` to use another directory). The Flink,
FlinkCEP and CORE harnesses (`experiments/v2/flink`, `experiments/v2/enum`) need those systems' jars, which are not
included.

## License

The code of this repository is under the MIT License (see `LICENSE`). `baselines/ibm_swag/` keeps its own licenses
(Apache License 2.0; `date.h` is under the MIT License of its authors).
