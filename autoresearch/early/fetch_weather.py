"""E11: fetch daily Stockholm weather once from the free Open-Meteo archive into ~/.cache/hm/weather_stockholm.parquet.

Only the public coordinates and the date range are sent; no project data leaves the machine.
Usage: .venv/bin/python fetch_weather.py
"""
import json
import os
import urllib.request

import pandas as pd

OUT = os.path.expanduser("~/.cache/hm/weather_stockholm.parquet")
URL = ("https://archive-api.open-meteo.com/v1/archive?latitude=59.33&longitude=18.07"
       "&start_date=2018-01-01&end_date=2020-12-31&timezone=Europe%2FStockholm"
       "&daily=temperature_2m_mean,temperature_2m_max,precipitation_sum,snowfall_sum,sunshine_duration")


def main():
    if os.path.exists(OUT):
        print("exists", OUT, pd.read_parquet(OUT).shape)
        return
    req = urllib.request.Request(URL, headers={"User-Agent": "research-client"})
    d = json.load(urllib.request.urlopen(req, timeout=60))["daily"]
    df = pd.DataFrame(d)
    df["date"] = pd.to_datetime(df.pop("time"))
    df["sunshine_duration"] = df["sunshine_duration"] / 3600.0   # hours
    df.to_parquet(OUT, index=False)
    print(df.shape, df.isna().sum().to_dict())
    print(df.describe().T)


if __name__ == "__main__":
    main()
