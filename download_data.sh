#!/bin/sh
# Downloads the public source data into data/raw (about 2.3 GB; the last file alone is 1.9 GB).
# Pass --no-signals to skip that file. It is needed only by code/r4_costs.py, whose output is in results/.
set -e
cd "$(dirname "$0")"; mkdir -p data/raw/alt data/raw/jkp; cd data/raw
OAP="https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/Data-Release-2026.10"
get() { [ -s "$2" ] || { echo "$2"; curl -fL --retry 5 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
# Open Source Asset Pricing, release 2026.10
get "$OAP/SignalDoc.csv" SignalDoc.csv
get "$OAP/Portfolios/Full%20Sets%20OP/PredictorPortsFull.parquet" op.parquet
get "$OAP/Portfolios/Full%20Sets%20OP/PlaceboPortsFull.parquet" placebo.parquet
get "$OAP/Portfolios/Full%20Sets%20Alt/PredictorAltPorts_LiqScreen_VWforce.parquet" vwforce.parquet
get "$OAP/DailyPortfolios/Predictor.parquet" daily.parquet
for f in LiqScreen_ME_gt_NYSE20pct LiqScreen_NYSEonly LiqScreen_Price_gt_5; do get "$OAP/Portfolios/Full%20Sets%20Alt/PredictorAltPorts_$f.parquet" "alt/$f.parquet"; done
# Jensen, Kelly and Pedersen: monthly capped value-weighted factors, and their list of factor details
for c in usa world_ex_us jpn gbr emerging; do
  get "https://jkpfactors.s3.amazonaws.com/public/%5B${c}%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip" "jkp/$c.zip"
  mkdir -p "jkp/x_$c"; unzip -oq "jkp/$c.zip" -d "jkp/x_$c"
done
get "https://raw.githubusercontent.com/bkelly-lab/ReplicationCrisis/master/GlobalFactors/Factor%20Details.xlsx" jkp/fd.xlsx
# Firm-level signals, for trading costs only
[ "$1" = "--no-signals" ] || get "$OAP/Firm%20Level%20Characteristics/signed_predictors_dl_wide.parquet" signals_wide.parquet
