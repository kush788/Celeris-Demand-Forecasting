"""Initial input-file validation and profiling. Run with:
python -m demand_forecasting.data.profile
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from demand_forecasting.data.schema import REQUIRED_COLUMNS

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

DATE_COLUMNS = {
    "train.csv": ["Date", "Load_Timestamp"],
    "test.csv": ["Date"],
    "macro_indicators.csv": ["Date"],
    "sku_master.csv": ["Launch_Date", "EOL_Date"],
    "events_calendar.csv": ["Start_Date", "End_Date"],
    "inventory_stockouts.csv": ["Date"],
    "sample_submission.csv": ["Date"],
}

def profile_file(filename: str, required: list[str]) -> dict:
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Extract the supplied ZIP and copy {filename} into data/raw/."
        )

    df = pd.read_csv(path, low_memory=False)
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"{filename} is missing required columns: {missing_columns}")

    date_summary = {}
    for col in DATE_COLUMNS.get(filename, []):
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce")
            date_summary[col] = {
                "invalid_or_blank": int(parsed.isna().sum()),
                "min": None if parsed.notna().sum() == 0 else str(parsed.min()),
                "max": None if parsed.notna().sum() == 0 else str(parsed.max()),
            }

    duplicate_subset = None
    if filename == "train.csv":
        duplicate_subset = ["Record_ID"]
    elif filename in {"test.csv", "sample_submission.csv"}:
        duplicate_subset = ["Date", "SKU_ID", "Region"]

    duplicate_count = (
        int(df.duplicated(subset=duplicate_subset).sum())
        if duplicate_subset else int(df.duplicated().sum())
    )

    return {
        "file": filename,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "missing_by_column": {
            str(k): int(v) for k, v in df.isna().sum().items() if int(v) > 0
        },
        "duplicate_rows": duplicate_count,
        "duplicate_key": duplicate_subset or "all columns",
        "date_summary": date_summary,
    }

def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = [profile_file(name, cols) for name, cols in REQUIRED_COLUMNS.items()]
    payload = {"input_directory": str(RAW_DIR), "files": results}

    json_path = REPORT_DIR / "data_profile.json"
    txt_path = REPORT_DIR / "data_profile.txt"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = ["CELERIS DATA PROFILE", "=" * 72]
    for item in results:
        lines += [
            f"\n{item['file']}: {item['rows']:,} rows, {item['columns']} columns",
            f"Duplicate rows on {item['duplicate_key']}: {item['duplicate_rows']:,}",
            f"Missing values: {sum(item['missing_by_column'].values()):,}",
            f"Missing by column: {item['missing_by_column']}",
            f"Date summary: {item['date_summary']}",
        ]
    txt_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReports saved to: {REPORT_DIR}")

if __name__ == "__main__":
    main()
