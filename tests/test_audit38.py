import pandas as pd
import pytest


@pytest.mark.parametrize(
    "day, expected",
    [
        ("2026-10-15", "before_record"),
        ("2026-10-16", "suspended"),
        ("2026-10-19", "delisted_pending"),
        ("2026-10-22", "delisted_pending"),
        ("2026-10-23", "registered"),
        ("2026-10-26", "certified"),
        ("2026-10-28", "certified"),
        ("2026-10-29", "listed"),
        ("2026-10-30", "listed"),
    ],
)
def test_stage_distinguishes_registration_from_first_unrestricted_listing(day, expected):
    from fishbowl.audit38 import stage

    assert stage(day) == expected


def test_gap_attribution_checks_identity_and_window():
    from fishbowl.audit38 import check_gaps

    pair = {"SH601059", "SH601198"}
    check_gaps("2026-10-19", pair)
    check_gaps("2026-10-30", set())
    with pytest.raises(ValueError, match="gap"):
        check_gaps("2026-10-23", {"SH601059", "SH600000"})
    with pytest.raises(ValueError, match="gap"):
        check_gaps("2026-10-30", pair)
    with pytest.raises(ValueError, match="gap"):
        check_gaps("2026-10-16", pair)


def test_freeze_compares_content_and_coverage_not_copy_time():
    from fishbowl.audit38 import verify_frozen

    ref = dict(files={"a": dict(sha256="old", saved_utc="first")}, bar_sessions=55)
    copy = dict(files={"a": dict(sha256="old", saved_utc="second")}, bar_sessions=55)
    verify_frozen("supplement", copy, ref)
    for changed in [
        dict(copy, files={}),
        dict(copy, files={"a": dict(sha256="new")}),
        dict(copy, bar_sessions=54),
    ]:
        with pytest.raises(ValueError, match="supplement"):
            verify_frozen("supplement", changed, ref)
    with pytest.raises(ValueError, match="inventory"):
        verify_frozen("inventory", {"inputs": {"weights": "a"}}, {"inputs": {"weights": "b"}})


def test_capital_differences_and_duplicate_bonus_remain_audit_only():
    from fishbowl.audit38 import action_details

    old = pd.DataFrame(
        dict(
            code=["SH600001", "SH600002"],
            date=pd.to_datetime(["2026-07-01", "2026-07-02"]),
            totalCount=[10, 20],
            freeCount=[8, 14],
            bonus=[3500, 0],
        )
    )
    cap = pd.DataFrame(
        dict(
            SECUCODE=["600001.SH", "600002.SH"],
            END_DATE=["2026-07-01", "2026-07-02"],
            NOTICE_DATE=["2026-07-01", "2026-07-03"],
            TOTAL_SHARES=[110000, 220000],
            LISTED_A_SHARES=[65000, 140000],
        )
    )
    cash = pd.DataFrame(
        dict(
            SECUCODE=["600001.SH"] * 2,
            EX_DIVIDEND_DATE=["2026-07-01"] * 2,
            PRETAX_BONUS_RMB=[2.1, 1.4],
        )
    )
    detail = action_details(old, cap, cash)
    assert detail["total_only"] == detail["listed_only"] == 1
    assert detail["both"] == 0 and detail["late_mismatches"] == 1
    assert detail["duplicate_groups"] == detail["sum_matches_local"] == 1
    assert cash.PRETAX_BONUS_RMB.tolist() == [2.1, 1.4]
    # A matched B-share key must not broaden the v3.7 A-share comparison.
    others = action_details(
        old.assign(code=["SH900001", "SH900002"]),
        cap.assign(SECUCODE=["900001.SH", "900002.SH"]),
        cash.assign(SECUCODE="900001.SH"),
    )
    assert all(v == 0 for v in others.values())


def test_swap_counts_only_missing_old_quotes_and_verifies_halt(tmp_path):
    from fishbowl.audit38 import swap_summary

    dates = pd.bdate_range("2026-10-16", "2026-10-30")
    pools = {}
    for d in dates:
        pools[d] = {"SH600000"}
        if d != dates[-1]:
            pools[d].update(["SH601059", "SH601198"])
        codes = ["sh.600000"]
        if d == dates[0]:
            codes.extend(["sh.601059", "sh.601198"])
        pd.DataFrame(dict(code=codes, tradestatus=[1] + [0] * (len(codes) - 1))).to_csv(
            tmp_path / f"bars-{d.date()}.csv", index=False
        )
    result = swap_summary(tmp_path, pools)
    assert result["missing_by_stage"] == dict(
        delisted_pending=8, registered=2, certified=6, listed=2
    )
    assert result["suspended_on_record_date"] == 2
    first = tmp_path / "bars-2026-10-16.csv"
    pd.read_csv(first).assign(tradestatus=1).to_csv(first, index=False)
    with pytest.raises(ValueError, match="suspension"):
        swap_summary(tmp_path, pools)


def test_reject_existing_output_before_touching_inputs(tmp_path):
    from fishbowl.audit38 import main

    existing = tmp_path / "coverage_days.csv"
    existing.write_text("retain")
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--data",
                ".",
                "--reports",
                ".",
                "--weights",
                ".",
                "--extra",
                ".",
                "--out",
                str(tmp_path),
            ]
        )
    assert error.value.code == 2
    assert existing.read_text() == "retain"
