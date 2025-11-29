import pandas as pd

from app.ml.cancellation_profile import lead_time_days, profiles


def contracts(rows):
    return pd.DataFrame(rows, columns=["CREATED_DATE", "CONTRACT_DUE_DATE", "GROSS", "CANCELLATION_DATE"])


def test_negative_lead_time_counts_as_zero():
    frame = contracts([("2025-03-10", "2025-03-01", "100", None), ("2025-03-01", "2025-03-21", "100", None)])
    assert lead_time_days(frame).tolist() == [0, 20]


def test_rate_per_lead_time_group_in_booking_order():
    rows = [("2025-01-01", "2025-01-11", str(g), c) for g, c in [(100, "2025-01-05"), (200, None)]]
    rows += [("2025-01-01", "2025-03-01", str(g), c) for g, c in [(300, None), (400, None), (500, None), (600, "2025-02-01")]]
    by_lead, by_gross = profiles(contracts(rows))
    assert by_lead["booked_ahead"].tolist() == ["30 days or less", "31-90 days"]
    assert by_lead["contracts"].tolist() == [2, 4]
    assert by_lead["cancellation_rate"].tolist() == [0.5, 0.25]
    assert by_gross["contracts"].sum() == 6
