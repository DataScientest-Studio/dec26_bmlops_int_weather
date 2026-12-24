"""Retraining rule (Track A): decide each day whether the model should be retrained, and say why.

Rule, evaluated once per data day (`as_of` = newest date in the database), in this order:
  1. Nothing recorded yet            -> train  (no_training_recorded)
  2. Degradation persists            -> train  (persistent_degradation), but only if the last training is at least
     `min_gap_days` old. A region (or the overall model) counts as persistent when the degradation check says
     `degraded` for it on `consecutive_checks` checks in a row. Checks made before the last training do not count:
     a new model starts with a clean slate. By default (`require_same_season`) only degradation measured against the
     same season of earlier years counts: in the first year of production there is no such reference, the check cannot
     tell season from degradation, and acting on it would mostly retrain for nothing (the 90-day fallback covers
     that year).
  3. Last training is `fallback_days` old or older -> train (scheduled_fallback), so a model never gets stale
     just because nothing triggered.
  4. Otherwise                       -> skip.
Every decision is stored (table `retrain_decisions`) with its reason, and every training is stored (table
`training_events`), so the history can be audited. Days are DATA days, not wall-clock days, so the rule behaves the
same in the simulation and in production.

A single degradation check has roughly 5 % false alarms (see degradation.py), which is why one check never
triggers a retrain: three in a row by chance is very unlikely (about 1 in 8000 per region).
"""
import json
import os
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
from sqlalchemy import create_engine, text

from src.data.daily_batches import DB_URL, get_last_date
from src.monitoring.degradation import degradation_report

DECISIONS_TABLE = "retrain_decisions"
EVENTS_TABLE = "training_events"

_DDL = [
    f"""CREATE TABLE IF NOT EXISTS {DECISIONS_TABLE} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        decided_at TEXT NOT NULL,
        as_of_date TEXT NOT NULL UNIQUE,
        action TEXT NOT NULL,
        reason_code TEXT NOT NULL,
        reason TEXT NOT NULL,
        degraded_regions TEXT NOT NULL,
        payload TEXT NOT NULL
    )""",
    f"""CREATE TABLE IF NOT EXISTS {EVENTS_TABLE} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trained_at TEXT NOT NULL,
        data_up_to TEXT,
        trigger TEXT,
        model_version TEXT,
        promoted INTEGER
    )""",
]


def _now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")


def settings() -> Dict[str, Any]:
    """Rule parameters (environment variables override the agreed defaults 3 / 14 / 90)."""
    return {
        "consecutive_checks": int(os.getenv("RETRAIN_CONSECUTIVE_CHECKS", "3")),
        "min_gap_days": int(os.getenv("RETRAIN_MIN_GAP_DAYS", "14")),
        "fallback_days": int(os.getenv("RETRAIN_FALLBACK_DAYS", "90")),
        "require_same_season": os.getenv("RETRAIN_REQUIRE_SAME_SEASON", "true").lower() != "false",
    }


def ensure_tables(db_url: str = DB_URL) -> None:
    with create_engine(db_url).begin() as conn:
        for statement in _DDL:
            conn.execute(text(statement))


def record_training_event(trigger: Optional[str], model_version: Optional[str], promoted: Optional[bool],
                          data_up_to: Optional[str] = None, db_url: str = DB_URL) -> None:
    ensure_tables(db_url)
    with create_engine(db_url).begin() as conn:
        conn.execute(text(f"INSERT INTO {EVENTS_TABLE} (trained_at, data_up_to, trigger, model_version, promoted) "
                          "VALUES (:t, :d, :g, :v, :p)"),
                     {"t": _now(), "d": data_up_to or get_last_date(db_url), "g": trigger or "manual",
                      "v": None if model_version is None else str(model_version),
                      "p": None if promoted is None else int(bool(promoted))})


def last_training_date(db_url: str = DB_URL) -> Optional[str]:
    ensure_tables(db_url)
    with create_engine(db_url).connect() as conn:
        return conn.execute(text(f"SELECT MAX(data_up_to) FROM {EVENTS_TABLE}")).scalar()


SAME_SEASON = "same_season_earlier_years"


def _degraded_now(report: Dict[str, Any], require_same_season: bool):
    """(regions that count as degraded today, regions flagged but ignored because the reference is unreliable)."""
    flagged = [(s["segment"], s.get("reference_basis")) for s in report.get("segments", [])
               if s.get("status") == "degraded"]
    overall = report.get("overall") or {}
    if overall.get("status") == "degraded":
        flagged.append(("ALL", overall.get("reference_basis")))
    if not flagged and report.get("degraded"):      # reports without per-segment detail
        flagged = [(name, SAME_SEASON) for name in report["degraded"]]
    counted = [n for n, basis in flagged if not require_same_season or basis == SAME_SEASON]
    ignored = [n for n, basis in flagged if require_same_season and basis != SAME_SEASON]
    return counted, ignored


def _streaks(today: List[str], previous: List[List[str]]) -> Dict[str, int]:
    """For each region degraded today: how many checks in a row (today included) it has been degraded."""
    streaks = {}
    for name in today:
        n = 1
        for earlier in previous:               # newest first
            if name not in earlier:
                break
            n += 1
        streaks[name] = n
    return streaks


def evaluate_retrain(
    as_of: Optional[str] = None,
    consecutive_checks: Optional[int] = None,
    min_gap_days: Optional[int] = None,
    fallback_days: Optional[int] = None,
    require_same_season: Optional[bool] = None,
    dry_run: bool = False,
    report_fn: Callable[..., Dict[str, Any]] = degradation_report,
    db_url: str = DB_URL,
) -> Dict[str, Any]:
    ensure_tables(db_url)
    defaults = settings()
    params = {
        "consecutive_checks": consecutive_checks or defaults["consecutive_checks"],
        "min_gap_days": defaults["min_gap_days"] if min_gap_days is None else min_gap_days,
        "fallback_days": fallback_days or defaults["fallback_days"],
        "require_same_season": defaults["require_same_season"] if require_same_season is None else require_same_season,
    }
    as_of = as_of or get_last_date(db_url)
    if as_of is None:
        raise RuntimeError("No observations in the database yet.")
    engine = create_engine(db_url)

    with engine.connect() as conn:                      # one decision per data day (idempotent)
        stored = conn.execute(text(f"SELECT payload FROM {DECISIONS_TABLE} WHERE as_of_date = :d"),
                              {"d": as_of}).scalar()
    if stored:
        return {**json.loads(stored), "repeated": True}

    last_train = last_training_date(db_url)
    days_since = None if last_train is None else (pd.Timestamp(as_of) - pd.Timestamp(last_train)).days

    report = report_fn(db_url=db_url)
    degraded, ignored = _degraded_now(report, params["require_same_season"])
    with engine.connect() as conn:
        rows = conn.execute(text(
            f"SELECT degraded_regions FROM {DECISIONS_TABLE} WHERE as_of_date < :d "
            + ("AND as_of_date > :t " if last_train else "") + "ORDER BY as_of_date DESC LIMIT :n"),
            {"d": as_of, "t": last_train, "n": params["consecutive_checks"]}).fetchall()
    streaks = _streaks(degraded, [json.loads(r[0]) for r in rows])
    persistent = sorted(name for name, n in streaks.items() if n >= params["consecutive_checks"])

    if last_train is None:
        action, code, reason = "train", "no_training_recorded", "No training has been recorded yet."
    elif persistent and days_since >= params["min_gap_days"]:
        action, code = "train", "persistent_degradation"
        reason = (f"Degradation persisted for {params['consecutive_checks']} checks in a row in "
                  f"{', '.join(persistent)}; last training {days_since} days ago.")
    elif persistent:
        action, code = "skip", "gap_not_elapsed"
        reason = (f"Degradation persists in {', '.join(persistent)} but the last training was only {days_since} days "
                  f"ago (minimum gap {params['min_gap_days']}).")
    elif days_since >= params["fallback_days"]:
        action, code = "train", "scheduled_fallback"
        reason = f"Scheduled fallback: {days_since} days since the last training (limit {params['fallback_days']})."
    else:
        action, code = "skip", "no_trigger"
        reason = (f"No persistent degradation (degraded today: {', '.join(degraded) or 'none'}); "
                  f"{days_since} days since the last training.")

    decision = {
        "action": action, "reason_code": code, "reason": reason, "as_of": as_of,
        "degraded_now": degraded, "ignored_unreliable": ignored, "streaks": streaks, "persistent": persistent,
        "last_training": last_train, "days_since_training": days_since, "params": params,
        "recorded": not dry_run, "repeated": False,
    }
    if not dry_run:
        with engine.begin() as conn:
            conn.execute(text(
                f"INSERT INTO {DECISIONS_TABLE} (decided_at, as_of_date, action, reason_code, reason, "
                "degraded_regions, payload) VALUES (:t, :d, :a, :c, :r, :g, :p)"),
                {"t": _now(), "d": as_of, "a": action, "c": code, "r": reason,
                 "g": json.dumps(degraded), "p": json.dumps(decision)})
    return decision


def decision_history(limit: int = 100, db_url: str = DB_URL) -> Dict[str, Any]:
    ensure_tables(db_url)
    engine = create_engine(db_url)
    decisions = pd.read_sql(text(
        f"SELECT as_of_date, action, reason_code, reason, degraded_regions FROM {DECISIONS_TABLE} "
        "ORDER BY as_of_date DESC LIMIT :n"), engine, params={"n": int(limit)})
    events = pd.read_sql(text(f"SELECT * FROM {EVENTS_TABLE} ORDER BY id DESC LIMIT :n"), engine,
                         params={"n": int(limit)})
    return {"decisions": decisions.to_dict("records"), "training_events": events.to_dict("records")}
