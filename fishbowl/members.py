"""Download weekly CSI 300 snapshots to a resumable, local-only directory."""

import time
from pathlib import Path

import pandas as pd


def check(frame, day):
    if len(frame) != 300 or frame.code.nunique() != 300 or frame.updateDate.nunique() != 1:
        raise ValueError(f"{day}: incomplete CSI 300 snapshot ({len(frame)} rows)")
    if not 0 <= (pd.Timestamp(day) - pd.Timestamp(frame.updateDate.iloc[0])).days < 7:
        raise ValueError(f"{day}: stale or future snapshot")
    return sorted(frame.code.str.upper().str.replace(".", "", regex=False))


def fetch(start, end, folder):
    import baostock as bs

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if bs.login().error_code != "0":
        raise RuntimeError("BaoStock login failed")
    try:
        for i, day in enumerate(pd.date_range(start, end, freq="W-MON").strftime("%Y-%m-%d")):
            path = folder / f"{day}.txt"
            if path.exists() and len(set(path.read_text().splitlines())) == 300:
                continue
            for attempt in range(3):
                try:
                    data = bs.query_hs300_stocks(day).get_data()
                    codes = check(data, day)
                    path.write_text("\n".join(codes) + "\n")
                    break
                except ValueError as exc:
                    if "stale or future" in str(exc):
                        print(day, exc, flush=True)
                        break
                    time.sleep(1 + attempt)
                except (OSError, AttributeError, KeyError) as exc:
                    print(day, exc, flush=True)
                    time.sleep(1 + attempt)
                    bs.login()
            else:
                print(f"Missing weekly snapshot: {day}", flush=True)
            if i % 50 == 0:
                print(day, flush=True)
    finally:
        bs.logout()


if __name__ == "__main__":
    fetch("2010-01-04", "2026-09-24", "data/members")
