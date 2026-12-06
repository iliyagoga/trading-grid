from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import time
import requests
import pandas as pd
from .models import InstrumentSpec

BASE = "https://www.okx.com"
COLS = ["timestamp", "open", "high", "low", "close", "volume", "volume_ccy", "volume_quote", "confirm"]


def ms(value: str | datetime | pd.Timestamp) -> int:
    ts = pd.Timestamp(value, tz="UTC") if not isinstance(value, pd.Timestamp) else value.tz_convert("UTC")
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp() * 1000)


def _get(path: str, params: dict, session=requests) -> dict:
    last = None
    for attempt in range(6):
        try:
            response = session.get(BASE + path, params=params, timeout=30)
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(min(2 ** attempt, 20)); continue
            response.raise_for_status()
            payload = response.json()
            if payload.get("code") != "0":
                code = str(payload.get("code", ""))
                if code in {"50011", "50040"} or code.startswith("5"):
                    last = RuntimeError(f"OKX transient API error: {payload}")
                    time.sleep(min(2 ** attempt, 20))
                    continue
                raise RuntimeError(f"OKX API error: {payload}")
            return payload
        except (requests.RequestException, ValueError) as exc:
            last = exc
            if attempt == 5:
                break
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"OKX request failed after retries: {last}")


def fetch_candles(inst_id: str, bar: str, start: str, end: str) -> pd.DataFrame:
    start_ms, end_ms = ms(start), ms(end)
    cursor = end_ms
    rows = []
    while cursor > start_ms:
        payload = _get("/api/v5/market/history-candles", {"instId": inst_id, "bar": bar, "after": str(cursor), "limit": "300"})
        batch = payload["data"]
        if not batch:
            break
        rows.extend(batch)
        oldest = min(int(row[0]) for row in batch)
        if oldest >= cursor:
            break
        cursor = oldest
        time.sleep(0.11)
    df = pd.DataFrame(rows, columns=COLS)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["confirm"] = pd.to_numeric(df["confirm"], errors="coerce").fillna(0).astype(int)
    df = df[(df.confirm == 1) & (df.timestamp >= pd.to_datetime(start_ms, unit="ms", utc=True)) & (df.timestamp < pd.to_datetime(end_ms, unit="ms", utc=True))]
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def fetch_funding(inst_id: str, start: str, end: str) -> pd.DataFrame:
    # OKX's ordinary history endpoint is limited to three months. Its public
    # historical-data listing exposes monthly module-3 ZIP files for older dates.
    try:
        archived = _fetch_funding_archives(inst_id, start, end)
        if not archived.empty:
            return archived
    except Exception as exc:
        print(f"WARNING: funding archive download failed; trying recent REST history: {exc}")
    start_ms, end_ms = ms(start), ms(end)
    cursor = end_ms
    rows = []
    while cursor > start_ms:
        payload = _get("/api/v5/public/funding-rate-history", {"instId": inst_id, "after": str(cursor), "limit": "400"})
        batch = payload["data"]
        if not batch:
            break
        rows.extend(batch)
        oldest = min(int(row["fundingTime"]) for row in batch)
        if oldest >= cursor:
            break
        cursor = oldest
        time.sleep(0.21)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "fundingRate"])
    df["timestamp"] = pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms", utc=True)
    df["fundingRate"] = pd.to_numeric(df["realizedRate"].where(df["realizedRate"].notna(), df["fundingRate"]), errors="coerce")
    return df[(df.timestamp >= pd.to_datetime(start_ms, unit="ms", utc=True)) & (df.timestamp <= pd.to_datetime(end_ms, unit="ms", utc=True))][["timestamp", "fundingRate"]].drop_duplicates("timestamp").sort_values("timestamp")


def _funding_frame(raw: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(raw)) as archive:
        frames = []
        for name in archive.namelist():
            if not name.lower().endswith(".csv"):
                continue
            with archive.open(name) as stream:
                frame = pd.read_csv(stream)
                frame.columns = [str(c).strip().lower().replace(" ", "").replace("_", "") for c in frame.columns]
                tcol = next((c for c in ("fundingtime", "ts", "timestamp") if c in frame), None)
                rcol = next((c for c in ("realizedrate", "fundingrate") if c in frame), None)
                if tcol and rcol:
                    frames.append(pd.DataFrame({"timestamp": pd.to_datetime(pd.to_numeric(frame[tcol], errors="coerce"), unit="ms", utc=True), "fundingRate": pd.to_numeric(frame[rcol], errors="coerce")}))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["timestamp", "fundingRate"])


def _fetch_funding_archives(inst_id: str, start: str, end: str) -> pd.DataFrame:
    start_ts = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=1)
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    family = inst_id.removesuffix("-SWAP")
    cursor = start_ts
    frames = []
    while cursor < end_ts:
        chunk_end = min(cursor + pd.DateOffset(months=9), end_ts)
        query_start = int(cursor.timestamp() * 1000)
        query_end = int(chunk_end.timestamp() * 1000)
        payload = _get("/api/v5/public/market-data-history", {"module": "3", "instType": "SWAP", "instFamilyList": family, "dateAggrType": "monthly", "begin": str(query_start), "end": str(query_end)})
        for group in payload.get("data", [{}])[0].get("details", []):
            for file in group.get("groupDetails", []):
                response = requests.get(file["url"], timeout=60)
                response.raise_for_status()
                frame = _funding_frame(response.content)
                if not frame.empty:
                    frames.append(frame)
        cursor = chunk_end + pd.Timedelta(days=1)
        time.sleep(0.21)
    if not frames:
        return pd.DataFrame(columns=["timestamp", "fundingRate"])
    start_cut, end_cut = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    df = pd.concat(frames, ignore_index=True).dropna(subset=["timestamp", "fundingRate"])
    return df[(df.timestamp >= start_cut) & (df.timestamp <= end_cut)].drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def fetch_instrument(inst_id: str) -> InstrumentSpec:
    data = _get("/api/v5/public/instruments", {"instType": "SWAP", "instId": inst_id})["data"]
    if not data:
        raise ValueError(f"Instrument not found: {inst_id}")
    d = data[0]
    return InstrumentSpec(inst_id, float(d["ctVal"]), d.get("ctValCcy", ""), float(d["lotSz"]), float(d["minSz"]), float(d["tickSz"]), d.get("ctType", "linear"))


def load_or_fetch(inst_id: str, bar: str, start: str, end: str, cache_dir: str | Path) -> pd.DataFrame:
    p = Path(cache_dir) / f"{inst_id}_{bar}_{start}_{end}.csv"
    if p.exists():
        df = pd.read_csv(p, parse_dates=["timestamp"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if not df.empty:
            return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    prefix = f"{inst_id}_{bar}_{start}_"
    older = []
    for candidate in p.parent.glob(f"{prefix}*.csv"):
        candidate_end = candidate.stem.removeprefix(prefix)
        if start < candidate_end < end:
            older.append((candidate_end, candidate))
    if older:
        old_end, old_path = max(older)
        old = pd.read_csv(old_path, parse_dates=["timestamp"])
        newer = fetch_candles(inst_id, bar, old_end, end)
        df = pd.concat([old, newer], ignore_index=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    else:
        df = fetch_candles(inst_id, bar, start, end)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return df


def report_gaps(df: pd.DataFrame, bar: str) -> int:
    if len(df) < 2:
        return 0
    minutes = {"1m": 1, "5m": 5, "15m": 15, "1H": 60, "4H": 240, "1D": 1440}.get(bar)
    if not minutes:
        return 0
    gaps = int((df.timestamp.diff().dropna() > pd.Timedelta(minutes=minutes)).sum())
    return gaps
