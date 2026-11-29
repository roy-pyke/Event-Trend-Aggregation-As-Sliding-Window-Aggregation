#!/bin/zsh
# Converts the downloaded raw datasets to data/v2/*.bin (run from the project root).
set -u
R=data/raw; O=data/v2; S=experiments/v2
mkdir -p $O
python3 -I $S/convert_citibike.py $R/citibike2023/202307-citibike-tripdata.zip $O/citibike_2023_07.bin > $O/citibike.log 2>&1 &
python3 -I $S/convert_gcluster.py $R/gcluster $O/gcluster_job.bin > $O/gcluster.log 2>&1 &
python3 -I $S/convert_bpi2017.py $R/bpi2017/BPI_Challenge_2017.xes.gz $O/bpi2017.bin > $O/bpi2017.log 2>&1 &
python3 -I $S/convert_rees46.py $R/rees46/2019-Oct.csv.gz $O/rees46_2019_10.bin > $O/rees46.log 2>&1 &
wait
echo all-done
