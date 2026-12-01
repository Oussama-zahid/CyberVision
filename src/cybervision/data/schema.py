"""Raw CIC-IDS2017 schema handling: canonical column names, labels and timestamps.

Facts about the ``GeneratedLabelledFlows`` (TrafficLabelling) CSVs, verified on the files
(see docs/decisions.md, ADR-001 and ADR-012):

* encoding is latin-1; web-attack labels contain the cp1252 en dash ``\\x96``;
* timestamps are day-first (``d/m/yyyy``) and written on a **12-hour clock without AM/PM**
  (afternoon flows appear as 1:00-5:xx). Capture hours are ~08:00-17:30, so an hour below
  ``workday_start_hour`` is shifted by +12 h;
* resolution is one minute for most files (Monday has seconds).
"""

from __future__ import annotations

import re

import pandas as pd

_NON_ALNUM = re.compile(r"[^0-9a-zA-Z]+")
_SPACES = re.compile(r"\s+")
_DASHES = ("\x96", "\u2013", "\u2014", "\ufffd")  # cp1252/en/em dash, U+FFFD
_TS_FORMATS = ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M")

META_COLUMNS = ("row_id", "label", "day", "timestamp", "source_file", "file_row")


def canonical_name(name: str) -> str:
    """``'Flow Bytes/s'`` -> ``'flow_bytes_s'``; ``'Init_Win_bytes_forward'`` -> lowercase."""
    return _NON_ALNUM.sub("_", str(name).strip()).strip("_").lower()


def normalize_label(label: object) -> str:
    """Normalise dashes and whitespace: ``'Web Attack \\x96 XSS'`` -> ``'Web Attack - XSS'``."""
    text = str(label)
    for dash in _DASHES:
        text = text.replace(dash, "-")
    return _SPACES.sub(" ", text).strip()


def parse_timestamps(
    raw: pd.Series, *, twelve_hour_clock: bool = True, workday_start_hour: int = 8
) -> pd.Series:
    """Parse day-first CIC timestamps; unparseable values become ``NaT``.

    With ``twelve_hour_clock``, hours ``< workday_start_hour`` are moved to the afternoon.
    """
    text = raw.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    for fmt in _TS_FORMATS:
        missing = parsed.isna()
        if not missing.any():
            break
        parsed[missing] = pd.to_datetime(text[missing], format=fmt, errors="coerce")
    if twelve_hour_clock:
        afternoon = parsed.dt.hour < workday_start_hour
        parsed = parsed.where(~afternoon, parsed + pd.Timedelta(hours=12))
    return parsed
