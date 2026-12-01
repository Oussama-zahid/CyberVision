"""Tiny synthetic CIC-IDS2017 look-alike reproducing the real files' quirks.

Quirks reproduced: latin-1 en dash (``\\x96``) in web-attack labels, 12-hour clock without
AM/PM, minute resolution, blank lines, ``Infinity`` values, negative durations, an exact
duplicate column (``Fwd Header Length.1``), a redundant twin (``Subflow Fwd Packets``), a
constant column, exact duplicate rows, a feature vector seen under two labels, real-looking
IP addresses, and an extreme value placed in the *test* part of a window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "Flow ID", " Source IP", " Source Port", " Destination IP", " Destination Port",
    " Protocol", " Timestamp", " Flow Duration", " Total Fwd Packets",
    " Total Backward Packets", "Total Length of Fwd Packets", " Total Length of Bwd Packets",
    " Fwd Packet Length Max", " Fwd Packet Length Min", " Fwd Packet Length Mean",
    "Flow Bytes/s", "FIN Flag Count", " Fwd Header Length", " Fwd Header Length.1",
    " CWE Flag Count", "Subflow Fwd Packets", "Init_Win_bytes_forward", " Label",
]  # fmt: skip

EXTREME_DURATION = 1e13


def _rows(
    rng: np.random.Generator, n: int, label: str, date: str, hours: tuple[int, int]
) -> list[list[object]]:
    """``n`` consistent flows with minute timestamps spread over ``hours`` (24 h clock)."""
    start, end = hours[0] * 60, hours[1] * 60
    minutes = np.sort(rng.integers(start, end, size=n))
    attack = label != "BENIGN"
    rows = []
    for m in minutes:
        h24, mm = divmod(int(m), 60)
        h12 = h24 - 12 if h24 > 12 else h24  # 12-hour clock without AM/PM
        n_fwd = int(rng.integers(1, 40)) + (20 if attack else 0)
        total = int(rng.integers(n_fwd, n_fwd * 1500))
        mean = total / n_fwd
        duration = float(rng.integers(1, 10_000_000))
        rows.append(
            [
                f"10.0.0.{rng.integers(1, 255)}-192.168.10.{rng.integers(1, 255)}",
                f"192.168.10.{rng.integers(1, 255)}",
                int(rng.integers(1024, 65535)),
                f"172.16.0.{rng.integers(1, 255)}",
                80 if attack else 443,
                6,
                f"{date} {h12}:{mm:02d}",
                duration,
                n_fwd,
                int(rng.integers(0, 30)),
                total,
                int(rng.integers(0, 30_000)),
                mean * float(rng.uniform(1.0, 2.0)),
                mean * float(rng.uniform(0.0, 1.0)),
                mean,
                total / duration * 1e6,
                int(rng.integers(0, 2)),
                n_fwd * 20,
                n_fwd * 20,
                0,
                n_fwd,
                int(rng.integers(-1, 65535)),
                label,
            ]
        )
    return rows


def write_synthetic_cic(raw_dir: Path, seed: int = 0) -> dict[str, int]:
    """Write two raw CSV files; return counts of injected anomalies."""
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)

    tue = (
        _rows(rng, 700, "BENIGN", "4/7/2017", (8, 16))
        + _rows(rng, 160, "FTP-Patator", "4/7/2017", (9, 12))
        + _rows(rng, 5, "Heartbleed", "4/7/2017", (15, 16))
    )
    wed = (
        _rows(rng, 700, "BENIGN", "5/7/2017", (8, 17))
        + _rows(rng, 90, "Web Attack \x96 Brute Force", "5/7/2017", (9, 10))
        + _rows(rng, 60, "Web Attack \x96 XSS", "5/7/2017", (10, 11))
        + _rows(rng, 180, "Bot", "5/7/2017", (13, 16))
    )
    tue_df = pd.DataFrame(tue, columns=COLUMNS)
    wed_df = pd.DataFrame(wed, columns=COLUMNS)

    # anomalies (Tuesday) ---------------------------------------------------------
    tue_df.loc[3, "Flow Bytes/s"] = np.inf
    tue_df.loc[4, "Flow Bytes/s"] = np.nan
    tue_df.loc[5, " Flow Duration"] = -1.0
    dup = tue_df.iloc[10:15].copy()  # exact duplicates (all columns)
    conflict = tue_df.iloc[[20, 21]].copy()  # same features, other label
    conflict[" Label"] = "FTP-Patator"
    tue_df = pd.concat([tue_df, dup, conflict], ignore_index=True)
    # extreme value in the LAST FTP-Patator flow -> necessarily in the test part
    ftp = tue_df.index[tue_df[" Label"] == "FTP-Patator"]
    late = tue_df.loc[ftp, " Timestamp"].map(_minutes).idxmax()
    tue_df.loc[late, " Flow Duration"] = EXTREME_DURATION

    for df, name in ((tue_df, "Tuesday-WorkingHours.pcap_ISCX.csv"),
                     (wed_df, "Wednesday-workingHours.pcap_ISCX.csv")):  # fmt: skip
        path = raw_dir / name
        df.to_csv(path, index=False, encoding="latin-1")
        with path.open("a", encoding="latin-1", newline="") as fh:
            fh.write(",,,,,,,,,,,,,,,,,,,,,,\n" * 3)  # blank trailing rows, like the real file
    return {"dup_rows": len(dup), "conflict_rows": len(conflict) * 2}


def _minutes(ts: str) -> int:
    h12, mm = (int(x) for x in ts.split(" ")[1].split(":"))
    return (h12 + 12 if h12 < 8 else h12) * 60 + mm
