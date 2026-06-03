"""Structural schema and validation rules for customer records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "customer_id",
    "full_name",
    "email",
    "phone",
    "signup_date",
    "status",
    "monthly_revenue",
]

VALID_STATUSES = {"active", "inactive", "pending"}
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "-", "nan"}


@dataclass
class ValidationReport:
    passed: bool
    row_count: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        self.passed = False

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


def validate_structure(df: pd.DataFrame) -> ValidationReport:
    """Check that the dataframe matches the expected column contract."""
    report = ValidationReport(passed=True, row_count=len(df))

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]

    if missing_cols:
        report.add_error(f"Missing required columns: {missing_cols}")
    if extra_cols:
        report.add_warning(f"Unexpected columns will be dropped: {extra_cols}")

    if df.empty:
        report.add_error("Dataset has no rows after cleaning")

    duplicates = df.duplicated(subset=["customer_id"], keep=False)
    if duplicates.any():
        ids = df.loc[duplicates, "customer_id"].unique().tolist()
        report.add_error(f"Duplicate customer_id values remain: {ids}")

    return report


def validate_row_integrity(df: pd.DataFrame) -> ValidationReport:
    """Validate cleaned row-level constraints."""
    report = ValidationReport(passed=True, row_count=len(df))

    if "customer_id" in df.columns:
        blank_ids = df["customer_id"].astype(str).str.strip().eq("")
        if blank_ids.any():
            report.add_error(f"{blank_ids.sum()} row(s) with empty customer_id")

    if "email" in df.columns:
        invalid_email = ~df["email"].str.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", na=False)
        if invalid_email.any():
            count = int(invalid_email.sum())
            report.add_error(f"{count} row(s) with invalid email format")

    if "phone" in df.columns:
        has_phone = df["phone"].notna()
        bad_phone = has_phone & ~df["phone"].astype(str).str.match(r"^\d{10}$", na=False)
        if bad_phone.any():
            count = int(bad_phone.sum())
            report.add_error(f"{count} row(s) with non-normalized phone (expected 10 digits)")
        missing_phone = int((~has_phone).sum())
        if missing_phone:
            report.add_warning(f"{missing_phone} row(s) without phone (optional field)")

    if "signup_date" in df.columns:
        bad_dates = df["signup_date"].isna()
        if bad_dates.any():
            count = int(bad_dates.sum())
            report.add_error(f"{count} row(s) with unparseable signup_date")

    if "status" in df.columns:
        invalid_status = ~df["status"].isin(VALID_STATUSES)
        if invalid_status.any():
            values = df.loc[invalid_status, "status"].unique().tolist()
            report.add_error(f"Invalid status values: {values}")

    if "monthly_revenue" in df.columns:
        if not pd.api.types.is_numeric_dtype(df["monthly_revenue"]):
            report.add_error("monthly_revenue must be numeric")
        elif (df["monthly_revenue"] < 0).any():
            report.add_error("monthly_revenue cannot be negative")

    if "full_name" in df.columns:
        blank_names = df["full_name"].astype(str).str.strip().eq("")
        if blank_names.any():
            report.add_error(f"{blank_names.sum()} row(s) with empty full_name")

    return report


def merge_reports(*reports: ValidationReport) -> dict[str, Any]:
    """Combine multiple validation reports into a summary dict."""
    errors: list[str] = []
    warnings: list[str] = []
    for r in reports:
        errors.extend(r.errors)
        warnings.extend(r.warnings)

    return {
        "passed": len(errors) == 0,
        "row_count": reports[-1].row_count if reports else 0,
        "errors": errors,
        "warnings": warnings,
    }
