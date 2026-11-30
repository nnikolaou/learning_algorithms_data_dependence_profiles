"""Real regression streams with natural time order (for the drift and streaming experiments).

The raw files are not downloaded automatically: place them in data_cache/real_streams/ (any of the accepted
file names below; .csv or .csv.gz). Each loader returns (X, y) in time order, with identifier, date and leakage
columns removed. Calendar fields that index absolute time (year, running index) are dropped so that a learner
cannot simply read the drift off a clock feature; periodic fields (month, hour, weekday) are kept.

  bike_hourly     UCI Bike Sharing (hour.csv), target: rentals per hour (log1p)
  beijing_pm25    UCI Beijing PM2.5 (PRSA_data_2010.1.1-2014.12.31.csv), target: PM2.5 (log1p)
  elec_demand     Electricity NSW (elec2 / electricity-normalized.csv), target: nswdemand
  kc_house        King County house sales (kc_house_data.csv), ordered by sale date, target: log price
  airlines_delay  optional; one year of the ASA Data Expo 2009 airline on-time data (e.g. 2008.csv[.bz2]), or any
                  CSV with a 'DepDelay' or 'ArrDelay' column in time order (thinned to at most 200k rows, order kept)
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data_cache" / "real_streams"
FILES = {
    "bike_hourly": ["hour.csv", "bike_hour.csv", "Bike_Sharing_Demand.csv"],
    "beijing_pm25": ["PRSA_data_2010.1.1-2014.12.31.csv", "beijing_pm25.csv"],
    "elec_demand": ["electricity-normalized.csv", "elec2.csv", "electricity.csv"],
    "kc_house": ["kc_house_data.csv", "house_sales.csv"],
    "airlines_delay": ["airlines_delay.csv", "airlines.csv", "2008.csv", "2007.csv", "2006.csv"],
}
REAL_STREAMS = list(FILES)


def available():
    return [k for k in FILES if _path(k) is not None]


def _path(name):
    for f in FILES[name]:
        for p in (ROOT / f, ROOT / (f + ".gz"), ROOT / (f + ".bz2")):
            if p.exists():
                return p
    return None


def _num(df):
    """One-hot encode string columns, coerce the rest to float, fill gaps by the column median."""
    obj = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    df = pd.get_dummies(df, columns=obj, dtype=float)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.fillna(df.median()).to_numpy(float)


def load(name):
    p = _path(name)
    if p is None:
        raise FileNotFoundError(f"{name}: put one of {FILES[name]} in {ROOT}")
    df = pd.read_csv(p, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}
    drop = lambda *cs: df.drop(columns=[low[c] for c in cs if c in low])
    if name == "bike_hourly":
        t = low.get("cnt") or low.get("count")
        y = np.log1p(df[t].to_numpy(float))
        df = drop("instant", "dteday", "yr", "year", "casual", "registered", t.lower())
    elif name == "beijing_pm25":
        t = low["pm2.5"]; df = df[df[t].notna()]
        y = np.log1p(df[t].to_numpy(float))
        df = drop("no", "year", "day", t.lower())
    elif name == "elec_demand":
        y = df[low["nswdemand"]].to_numpy(float)
        df = drop("date", "class", "nswdemand")
    elif name == "kc_house":
        o = np.argsort(pd.to_datetime(df[low["date"]].astype(str).str[:8], format="%Y%m%d", errors="coerce")
                       .to_numpy(), kind="stable")
        df = df.iloc[o]; y = np.log(df[low["price"]].to_numpy(float))
        df = drop("id", "date", "price", "zipcode", "lat", "long")
    elif name == "airlines_delay":
        df = df.iloc[::max(1, len(df) // 200000)].iloc[:200000]; t = low.get("depdelay") or low["arrdelay"]; df = df[df[t].notna()]
        v = df[t].to_numpy(float); y = np.sign(v) * np.log1p(np.abs(v))
        df = drop("year", "depdelay", "arrdelay", "deptime", "arrtime", "actualelapsedtime", "airtime",
                  "taxiin", "taxiout", "cancelled", "diverted", "carrierdelay", "weatherdelay", "nasdelay",
                  "securitydelay", "lateaircraftdelay", "tailnum", "flightnum")
        for c in list(df.columns):                       # high-cardinality strings -> frequency codes
            if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 50:
                df[c] = df[c].map(df[c].value_counts(normalize=True))
    X = _num(df)
    keep = X.std(0) > 0
    return X[:, keep], y
