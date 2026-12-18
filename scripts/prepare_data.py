"""Download the two daily archives, then build the common industry panel."""

from hashlib import sha256
from io import BytesIO, StringIO
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.data import PROCESSED, RAW, forecast_calendar, prepare_panel, save_bytes

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
INDUSTRIES = "49_Industry_Portfolios_daily_CSV.zip"
FACTORS = "F-F_Research_Data_Factors_daily_CSV.zip"


def read_daily_table(raw, marker):
    """Find the requested daily table by its title or its header."""
    with ZipFile(BytesIO(raw)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError("Expected one CSV per archive.")
        lines = archive.read(csv_names[0]).decode("utf-8-sig").splitlines()

    first = [line.strip() for line in lines].index(marker)
    if not marker.startswith(","):
        first += 1
    stop = next(i for i in range(first, len(lines)) if not lines[i].strip())
    table = pd.read_csv(StringIO("\n".join(lines[first:stop])), index_col=0)
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m%d")
    table.index.name = "date"
    return table.replace([-99.99, -999.0], np.nan) / 100


def load_archive(filename, marker):
    path = RAW / filename
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(BASE_URL + filename, timeout=60) as response:
            raw = response.read()
    table = read_daily_table(raw, marker)
    if not path.exists():
        save_bytes(path, raw)
    print(f"{filename}  SHA-256 {sha256(raw).hexdigest()}")
    return table


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    industries = load_archive(INDUSTRIES, "Average Value Weighted Returns -- Daily")
    factors = load_archive(FACTORS, ",Mkt-RF,SMB,HML,RF")
    panel = prepare_panel(industries, factors)
    calendar = forecast_calendar(panel.index)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    save_bytes(PROCESSED / "daily_returns.csv", panel.to_csv(float_format="%.8f").encode())
    save_bytes(PROCESSED / "blocks.csv", calendar.to_csv(index=False).encode())
    print(f"{len(panel)} sessions, {panel.index[0].date()} to {panel.index[-1].date()}")
    print("49 industries + market, no missing returns")
    print(calendar.groupby("split", sort=False).agg(
        blocks=("target_start", "size"), first=("target_start", "min"), last=("target_end", "max")
    ))


if __name__ == "__main__":
    main()
