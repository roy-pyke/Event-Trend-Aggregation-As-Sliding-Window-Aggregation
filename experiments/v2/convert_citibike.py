"""Citi Bike July 2023 -> time-ordered event stream with SuSe's event-type classification.

The classification (types A-K, Z) is SuSe's citibike_event_stream_generator.py, reproduced line by line,
including its quirks (ride duration from timedelta.seconds, i.e. ignoring whole days; the "central" stations
are the start stations whose *last* ride started closest to the mean start position).  Unlike SuSe's benchmark
stream, which keeps the CSV row order, the events here are ordered by ride start time; ts is milliseconds since
2023-07-01 00:00 (rides starting in July only).  key = start station, value = ride duration in minutes.

usage: python3 -I convert_citibike.py <202307-citibike-tripdata.zip or directory of CSVs> <out.bin>
"""
import csv
import io
import os
import sys
import zipfile
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import abxs  # noqa: E402


def safe_float(value, default=0.0):
    try:
        return float(value)
    except ValueError:
        return default


def csv_sources(src):
    if os.path.isdir(src):
        for name in sorted(os.listdir(src)):
            if name.endswith(".csv"):
                yield name, open(os.path.join(src, name), newline="")
        return
    z = zipfile.ZipFile(src)
    for name in sorted(z.namelist()):
        if name.endswith(".csv") and not name.startswith("__MACOSX") and "/._" not in name:
            yield name, io.TextIOWrapper(z.open(name), newline="")


def rows(src):
    for name, f in csv_sources(src):
        r = csv.reader(f)
        header = next(r)
        assert header[2] == "started_at" and header[5] == "start_station_id", header
        for row in r:
            yield row
        f.close()


def main():
    src, out = sys.argv[1], sys.argv[2]
    # pass 1: SuSe's extract_dataset_information
    station_counter, route_counter = Counter(), Counter()
    total_duration, ride_count = 0.0, 0
    total_lat = total_lng = 0.0
    for row in rows(src):
        station_counter[row[5]] += 1
        station_counter[row[7]] += 1
        d = (datetime.fromisoformat(row[3]) - datetime.fromisoformat(row[2])).seconds / 60
        total_duration += d
        ride_count += 1
        route_counter[(row[5], row[7])] += 1
        total_lat += safe_float(row[8])
        total_lng += safe_float(row[9])
    avg_lat, avg_lng = total_lat / ride_count, total_lng / ride_count
    closest = {}
    for row in rows(src):
        lat, lng = safe_float(row[8]), safe_float(row[9])
        closest[row[5]] = ((avg_lat - lat) ** 2 + (avg_lng - lng) ** 2) ** 0.5
    central = set(s for s, _ in sorted(closest.items(), key=lambda x: x[1])[:20])
    busiest = set(s for s, _ in station_counter.most_common(20))
    routes = set(r for r, _ in route_counter.most_common(50))
    avg = total_duration / ride_count

    # pass 2: classify (SuSe's classify_event) and collect start times
    starts, types, stations, durs = [], bytearray(), [], []
    for row in rows(src):
        st, en = datetime.fromisoformat(row[2]), datetime.fromisoformat(row[3])
        duration = (en - st).seconds / 60
        s0, s1, member = row[5], row[7], row[12]
        route = (s0, s1)
        busy = s0 in busiest or s1 in busiest
        cen = s0 in central or s1 in central
        if route in routes and member == "member":
            t = "A"
        elif route in routes:
            t = "B"
        elif duration < avg / 2 and busy:
            t = "C"
        elif duration < avg and busy:
            t = "D"
        elif busy:
            t = "E"
        elif duration > avg and cen:
            t = "F"
        elif s0 in central and member == "casual":
            t = "G"
        elif cen:
            t = "H"
        elif duration < avg and member == "casual":
            t = "I"
        elif member == "member" and not busy:
            t = "J"
        elif not busy:
            t = "K"
        else:
            t = "Z"
        starts.append(st.timestamp())
        types.append(ord(t))
        stations.append(s0)
        durs.append((en - st).total_seconds() / 60)
    starts = np.array(starts)
    # a few rides in the July file started weeks earlier; keep the rides that start in July 2023
    lo, hi = datetime(2023, 7, 1).timestamp(), datetime(2023, 8, 1).timestamp()
    inside = np.flatnonzero((starts >= lo) & (starts < hi))
    order = inside[np.argsort(starts[inside], kind="stable")]
    t0 = lo
    ts = np.round((starts[order] - t0) * 1000).astype(np.uint64)
    types = np.frombuffer(bytes(types), dtype=np.uint8)[order]
    keys, nkeys = abxs.dense_ids([stations[i] for i in order])
    vals = np.array(durs, dtype=np.float32)[order]
    abxs.write(out, ts, types, keys, vals,
               meta={"dataset": "Citi Bike 2023-07 (time-ordered, SuSe classification)", "ts_unit": "ms",
                     "key": "start station", "value": "ride duration (min)", "avg_duration_min": avg,
                     "start": datetime.fromtimestamp(t0).isoformat(), "rides_in_file": ride_count, "dropped_outside_july": int(len(starts) - len(order))})
    print("wrote", out, len(ts), "events", nkeys, "stations")


if __name__ == "__main__":
    main()
