# Datasets

The real-world streams are those of the SuSe benchmark (<https://github.com/spurtzel/SuSe>, commit `9b57e59`).
They are not copied into this repository. Generate them with

```bash
scripts/setup_suse.sh --fetch      # clone SuSe into third_party/SuSe (sources and data)
python3 scripts/prepare_data.py    # write the files below and verify them against SHA256SUMS
```

| File | Source in the SuSe repository | Content |
|---|---|---|
| `nasdaq.stream`, `nasdaq.probs` | `real-world_datasets/NASDAQ/` | 458,326 events over 7 types (the SuSe stream: all tickers of one trading day, concatenated, numbered 1..N) and the authors' alphabet probabilities |
| `citibike.stream`, `citibike.probs` | `real-world_datasets/citi_bike/` (two parts) | 3,776,256 events over 11 types and the authors' alphabet probabilities |
| `nasdaq_keyed.stream` | `reproducibility_submission/real_world_experiments/NASDAQ/NASDAQ_20151102_1.txt` | the same NASDAQ records with their real minute timestamps and ticker, ordered by time (lines `TYPE MINUTE KEY`), produced by `experiments/make_keyed_nasdaq.py` with the authors' event-type rules |

Format: `TYPE TIMESTAMP TYPE TIMESTAMP ...`, whitespace-separated. The SuSe files are UTF-16 text; `prepare_data.py`
only re-encodes them as UTF-8 with single spaces, so the event sequence is unchanged. `SHA256SUMS` lists the exact
files used in the paper.

Synthetic streams are generated on the fly by the benchmark drivers (`stream=synthetic:N:ALPHABET:ZIPF:SEED`) or by
`experiments/run.py`.
