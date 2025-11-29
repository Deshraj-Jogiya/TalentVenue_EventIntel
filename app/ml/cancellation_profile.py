"""Which contracts cancel? Cancellation rate by how far ahead the contract was booked and by contract size, read straight from
the staged contract table the model trains on. Writes exports/cancellation_by_lead_time.csv and exports/cancellation_by_gross.csv."""
from pathlib import Path

import pandas as pd

WORKSPACE_DIR = Path(__file__).resolve().parents[2]
CONTRACTS = WORKSPACE_DIR / "data" / "staged" / "contract.parquet"
EXPORT_DIR = WORKSPACE_DIR / "exports"

LEAD_TIME_BINS = [-float("inf"), 30, 90, 180, float("inf")]
LEAD_TIME_LABELS = ["30 days or less", "31-90 days", "91-180 days", "Over 180 days"]


def lead_time_days(contracts: pd.DataFrame) -> pd.Series:
    """Days from booking to the event. Negative values are data-entry errors and count as 0, as in train_risk_model.py."""
    due = pd.to_datetime(contracts["CONTRACT_DUE_DATE"], errors="coerce")
    created = pd.to_datetime(contracts["CREATED_DATE"], errors="coerce")
    return (due - created).dt.days.clip(lower=0)


def rate_table(cancelled: pd.Series, groups: pd.Series, name: str) -> pd.DataFrame:
    """Contracts and cancellation rate per group, in the groups' own order."""
    frame = pd.DataFrame({name: groups, "cancelled": cancelled.astype(int)}).dropna(subset=[name])
    out = frame.groupby(name, observed=True, sort=False)["cancelled"].agg(contracts="count", cancellation_rate="mean")
    if isinstance(groups.dtype, pd.CategoricalDtype):
        out = out.reindex([c for c in groups.cat.categories if c in out.index])
    return out.reset_index().assign(cancellation_rate=lambda t: t["cancellation_rate"].round(4))


def profiles(contracts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cancelled = contracts["CANCELLATION_DATE"].notna()
    lead = pd.cut(lead_time_days(contracts), LEAD_TIME_BINS, labels=LEAD_TIME_LABELS)
    gross = pd.to_numeric(contracts["GROSS"], errors="coerce")
    fifths = pd.qcut(gross, 5, labels=["Smallest fifth", "Second fifth", "Middle fifth", "Fourth fifth", "Largest fifth"])
    return rate_table(cancelled, lead, "booked_ahead"), rate_table(cancelled, fifths, "contract_size")


if __name__ == "__main__":
    by_lead, by_gross = profiles(pd.read_parquet(CONTRACTS))
    EXPORT_DIR.mkdir(exist_ok=True)
    by_lead.to_csv(EXPORT_DIR / "cancellation_by_lead_time.csv", index=False)
    by_gross.to_csv(EXPORT_DIR / "cancellation_by_gross.csv", index=False)
    print(by_lead.to_string(index=False), "\n")
    print(by_gross.to_string(index=False))
