"""
Data Cleaning & Structural Validation — task1

Transforms raw customer data into an analysis-ready dataset while
preserving data integrity through explicit, auditable rules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema import (
    MISSING_TOKENS,
    REQUIRED_COLUMNS,
    VALID_STATUSES,
    merge_reports,
    validate_row_integrity,
    validate_structure,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "customers_dirty.csv"
CLEAN_PATH = ROOT / "data" / "clean" / "customers_clean.csv"
REPORT_PATH = ROOT / "data" / "clean" / "validation_report.json"
AUDIT_PATH = ROOT / "data" / "clean" / "cleaning_audit.json"

DATE_FORMATS = [
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%b-%Y",
    "%d-%m-%y",
    "%m-%d-%y",
]


def _is_missing(value: object) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    text = str(value).strip().lower()
    return text in MISSING_TOKENS


def normalize_whitespace(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def normalize_email(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.lower()
    cleaned = cleaned.where(~cleaned.isin(MISSING_TOKENS), pd.NA)
    return cleaned


def normalize_phone(series: pd.Series) -> pd.Series:
    def to_digits(value: object) -> object:
        if _is_missing(value):
            return pd.NA
        digits = re.sub(r"\D", "", str(value))
        if len(digits) == 11 and digits.startswith("1"):
            digits = digits[1:]
        return digits if len(digits) == 10 else pd.NA

    return series.map(to_digits)


def parse_dates(series: pd.Series) -> pd.Series:
    result = pd.Series([pd.NaT] * len(series), index=series.index, dtype="datetime64[ns]")

    for fmt in DATE_FORMATS:
        mask = result.isna()
        if not mask.any():
            break
        parsed = pd.to_datetime(series[mask], format=fmt, errors="coerce")
        result.loc[mask] = parsed

    remaining = result.isna()
    if remaining.any():
        fallback = pd.to_datetime(series[remaining], errors="coerce")
        result.loc[remaining] = fallback

    return result


def normalize_status(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.lower()
    cleaned = cleaned.where(~cleaned.isin(MISSING_TOKENS), pd.NA)
    cleaned = cleaned.where(cleaned.isin(VALID_STATUSES), pd.NA)
    return cleaned


def normalize_revenue(series: pd.Series) -> pd.Series:
    def parse(value: object) -> object:
        if _is_missing(value):
            return pd.NA
        text = str(value).strip().replace("$", "").replace(",", "")
        try:
            return float(text)
        except ValueError:
            return pd.NA

    return series.map(parse)


def deduplicate(df: pd.DataFrame, audit: dict) -> pd.DataFrame:
    """Keep the most complete record per customer_id."""
    before = len(df)
    completeness = df.notna().sum(axis=1)
    df = df.assign(_completeness=completeness)
    df = df.sort_values("_completeness", ascending=False)
    df = df.drop_duplicates(subset=["customer_id"], keep="first")
    df = df.drop(columns=["_completeness"])
    audit["duplicates_removed"] = before - len(df)
    return df.reset_index(drop=True)


def clean_customers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    audit: dict = {
        "input_rows": len(df),
        "steps": [],
    }

    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    audit["steps"].append("normalized_column_names")

    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[REQUIRED_COLUMNS]

    df["customer_id"] = normalize_whitespace(df["customer_id"]).str.upper()
    df["full_name"] = normalize_whitespace(df["full_name"]).str.title()
    df["email"] = normalize_email(df["email"])
    df["phone"] = normalize_phone(df["phone"])
    df["signup_date"] = parse_dates(df["signup_date"])
    df["status"] = normalize_status(df["status"])
    df["monthly_revenue"] = normalize_revenue(df["monthly_revenue"])
    audit["steps"].append("normalized_field_formats")

    missing_before = int(df.isna().sum().sum())
    df = deduplicate(df, audit)
    audit["steps"].append("deduplicated_by_customer_id")

    # Drop rows that cannot satisfy minimum integrity (no id or no parseable core fields)
    invalid_mask = (
        df["customer_id"].isna()
        | (df["customer_id"].astype(str).str.strip() == "")
        | df["signup_date"].isna()
        | df["status"].isna()
        | ~df["email"].str.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", na=False)
    )
    dropped = int(invalid_mask.sum())
    if dropped:
        audit["rows_dropped_invalid"] = dropped
        df = df.loc[~invalid_mask].reset_index(drop=True)
    audit["steps"].append("removed_invalid_rows")

    # Impute missing revenue with median (preserves rows with otherwise valid data)
    median_revenue = df["monthly_revenue"].median()
    imputed = int(df["monthly_revenue"].isna().sum())
    if imputed and pd.notna(median_revenue):
        df["monthly_revenue"] = df["monthly_revenue"].fillna(median_revenue).astype(float)
        audit["revenue_imputed_with_median"] = imputed

    # Impute missing phone only when email + id are valid (optional contact field)
    phone_missing = df["phone"].isna()
    if phone_missing.any():
        audit["phone_still_missing"] = int(phone_missing.sum())

    df["signup_date"] = df["signup_date"].dt.strftime("%Y-%m-%d")
    audit["missing_values_after_cleaning"] = int(df.isna().sum().sum())
    audit["output_rows"] = len(df)

    return df, audit


def run_pipeline(
    raw_path: Path = RAW_PATH,
    clean_path: Path = CLEAN_PATH,
    report_path: Path = REPORT_PATH,
    audit_path: Path = AUDIT_PATH,
) -> dict:
    raw_df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    clean_df, audit = clean_customers(raw_df)

    structure_report = validate_structure(clean_df)
    integrity_report = validate_row_integrity(clean_df)
    validation = merge_reports(structure_report, integrity_report)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, index=False)

    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(validation, indent=2), encoding="utf-8")

    return {
        "validation": validation,
        "audit": audit,
        "clean_path": str(clean_path),
    }


if __name__ == "__main__":
    result = run_pipeline()
    status = "PASSED" if result["validation"]["passed"] else "FAILED"
    print(f"Validation: {status}")
    print(f"Rows in: {result['audit']['input_rows']} -> out: {result['audit']['output_rows']}")
    print(f"Clean data: {result['clean_path']}")
    if result["validation"]["errors"]:
        for err in result["validation"]["errors"]:
            print(f"  ERROR: {err}")
    if result["validation"]["warnings"]:
        for warn in result["validation"]["warnings"]:
            print(f"  WARN: {warn}")
