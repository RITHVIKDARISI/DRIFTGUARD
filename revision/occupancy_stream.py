"""Reconstruct the UCI Occupancy Detection stream from the authors' pinned release.

Candanedo (2016), DOI 10.24432/C5X01N, CC BY 4.0.
Only the timestamp orders records; the five measured covariates are lagged later.
The three original partitions are combined into a single ordered replay, not
treated as three independent streams. The clock counts records, not minutes.
"""
import hashlib
import io
import urllib.request
import pandas as pd

REV="ba2b1d7b53a71292ff61b867d3e16f0e539c7eb6"
BASE=f"https://raw.githubusercontent.com/LuisM78/Occupancy-detection-data/{REV}/"
BLOBS={"datatest.txt":"fabde16ea48463cb12010e1126cd02f63470a366",
       "datatraining.txt":"2ec954aec32f93e75afb43676099cf17cd4434ec",
       "datatest2.txt":"ba53ab46cd1e8b5aee73d475eebf6c3b9f5912a0"}
COLS=["Temperature","Humidity","Light","CO2","HumidityRatio","Occupancy"]


def prepare(path):
    frames=[]
    for filename,expected in BLOBS.items():
        with urllib.request.urlopen(BASE+filename,timeout=60) as response:
            data=response.read()
        sha=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        if sha!=expected:
            raise ValueError(f"Unexpected upstream blob for {filename}: {sha}")
        frames.append(pd.read_csv(io.BytesIO(data),index_col=0))
    frame=pd.concat(frames,ignore_index=True)
    frame["date"]=pd.to_datetime(frame["date"],errors="raise")
    frame=frame.sort_values("date",kind="stable")
    assert len(frame)==20560
    assert frame.date.is_unique and frame.date.is_monotonic_increasing
    assert not frame[COLS].isna().any().any()
    frame[COLS].to_csv(path,index=False)
    return dict(source=BASE,blobs=BLOBS,dataset_doi="10.24432/C5X01N",
                first=str(frame.date.iloc[0]),last=str(frame.date.iloc[-1]),
                records=len(frame),license="CC BY 4.0")
