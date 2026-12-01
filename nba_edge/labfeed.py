"""Telemetry for the lab console: what the pipeline did, what the data looks like, and what happened recently.

Everything here is read from the store on each live pass and written into live.json under "lab":
  pipeline   recent cloud runs (start, seconds, ok), model and study timestamps, Odds API credits
  inventory  every table: rows, newest record, rows added in the last 24 hours
  events     the last 72 hours: line moves, injury-report changes, paper bets placed and settled, system jobs
  ledger     every paper bet with its game, result and closing-line value
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .store import Store, now

RUNS_KEPT = 300


def record_run(st: Store, started: datetime, ok: bool, games: int):
    """Called at the end of every cloud pass: a rolling log of runs for the heartbeat strip."""
    try:
        runs = json.loads(st.meta("runs") or "[]")
    except ValueError:
        runs = []
    runs.append([started.isoformat(timespec="seconds"), round((datetime.now(timezone.utc) - started).total_seconds(), 1),
                 int(ok), int(games)])
    st.meta("runs", json.dumps(runs[-RUNS_KEPT:]))
    st.meta("runs_total", str(int(st.meta("runs_total") or 0) + 1))


def _fair_home(mh, ma):
    def imp(m):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(m < 0, -m / (-m + 100.0), 100.0 / (m + 100.0))
    ih, ia = imp(np.asarray(mh, float)), imp(np.asarray(ma, float))
    return ih / (ih + ia)


def _since(hours):
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")


def inventory(st: Store):
    spec = [("games", "date", None, "Games and results"), ("odds", "ts", "ts", "Line snapshots"),
            ("injuries", "ts", "ts", "Injury-report rows"), ("player_games", "date", None, "Player box-score lines"),
            ("predictions", "ts", "ts", "Forecasts logged"), ("paper_bets", "ts", "ts", "Paper bets"),
            ("officials", None, None, "Referee assignments"), ("linescores", None, None, "Quarter scores"),
            ("summaries", "ts", "ts", "Game summaries fetched")]
    out = []
    for t, newest, added, label in spec:
        try:
            n = int(st.q(f"select count(*) n from {t}")["n"].iloc[0])
            last = st.q(f"select max({newest}) m from {t}")["m"].iloc[0] if newest else None
            new = int(st.q(f"select count(*) n from {t} where {added} >= ?", (_since(24),))["n"].iloc[0]) if added else None
            out.append({"table": t, "label": label, "rows": n, "newest": last, "added_24h": new})
        except Exception:  # noqa: BLE001
            continue
    return out


def _games(st: Store):
    return st.q("select game_id, date, home, away, start_utc, state, home_pts, away_pts from games").set_index("game_id")


def events(st: Store, hours=72, cap=160):
    G = _games(st)
    since = _since(hours)
    ev = []
    # line moves at ESPN (the reference book): a change of 1+ point of fair win probability or 1+ point of total
    o = st.q("select ts, game_id, ml_home, ml_away, total from odds where kind='live' and source='espn' "
             "and game_id in (select game_id from odds where kind='live' and source='espn' and ts >= ?) order by ts",
             (since,))
    for gid, q in o.groupby("game_id"):
        q = q.dropna(subset=["ml_home", "ml_away"])
        if len(q) < 2 or gid not in G.index:
            continue
        p = _fair_home(q["ml_home"], q["ml_away"])
        tot = q["total"].to_numpy(float)
        g = G.loc[gid]
        for i in range(1, len(q)):
            if q["ts"].iloc[i] < since:
                continue
            dp, dt = p[i] - p[i - 1], tot[i] - tot[i - 1] if np.isfinite(tot[i]) and np.isfinite(tot[i - 1]) else 0
            if abs(dp) >= 0.01:
                fav = g["home"] if dp > 0 else g["away"]
                ev.append({"ts": q["ts"].iloc[i], "kind": "line", "game": gid, "away": g["away"], "home": g["home"],
                           "text": f"{fav} moved {abs(dp) * 100:.1f} pts in its favour ({g['home']} {p[i - 1] * 100:.0f}% → {p[i] * 100:.0f}%)",
                           "size": round(float(abs(dp)), 4)})
            if abs(dt) >= 1:
                ev.append({"ts": q["ts"].iloc[i], "kind": "total", "game": gid, "away": g["away"], "home": g["home"],
                           "text": f"Total {tot[i - 1]:g} → {tot[i]:g}", "size": round(float(abs(dt)), 1)})
    # injury report: changes in the chance to play (what the model uses), not ESPN's text status, which flickers
    inj = st.q("select ts, team, player, status, fantasy, play_prob from injuries where ts >= ? order by ts",
               (_since(hours + 24),))
    if len(inj):
        def word(pp):
            return "out" if pp <= 0.02 else "doubtful" if pp < 0.3 else "questionable" if pp < 0.7 else "probable"
        snaps = [(ts, {(r.team, r.player): float(r.play_prob if r.play_prob is not None else 0.5)
                       for r in q.itertuples(index=False)}) for ts, q in inj.groupby("ts")]
        for (t0, a), (t1, b) in zip(snaps, snaps[1:]):
            if t1 < since:
                continue
            for k in set(a) | set(b):
                pa, pb = a.get(k), b.get(k)
                if pa is not None and pb is not None and abs(pa - pb) < 0.15:
                    continue
                if pa is None and pb is not None:
                    text = f"{k[1]} added to the report, {word(pb)} ({pb * 100:.0f}% to play)"
                elif pb is None:
                    text = f"{k[1]} off the report (was {word(pa)})"
                else:
                    text = f"{k[1]}: {word(pa)} → {word(pb)} ({pa * 100:.0f}% → {pb * 100:.0f}% to play)"
                ev.append({"ts": t1, "kind": "injury", "team": k[0], "text": text, "out": pb is not None and pb <= 0.02})
    # paper bets placed and settled
    b = st.q("select * from paper_bets")
    for r in b.itertuples(index=False):
        g = G.loc[r.game_id] if r.game_id in G.index else None
        if g is None:
            continue
        side = (g["home"] if r.side == "home" else g["away"] if r.side == "away" else f"{r.side} {r.line:g}")
        if r.ts >= since:
            ev.append({"ts": r.ts, "kind": "bet", "rule": r.rule, "game": r.game_id, "away": g["away"], "home": g["home"],
                       "text": f"{r.rule}: paper bet {side} {int(r.price):+d} at {r.book}"})
        if r.won is not None and not pd.isna(r.won) and g["start_utc"] and not getattr(r, "void", None):
            ts = (pd.Timestamp(g["start_utc"]) + pd.Timedelta(hours=2, minutes=30)).isoformat()
            if ts >= since:
                res = "won" if r.won == 1 else "pushed" if r.won == 2 else "lost"
                ev.append({"ts": ts, "kind": "settle", "rule": r.rule, "game": r.game_id, "away": g["away"],
                           "home": g["home"], "won": int(r.won),
                           "text": f"{r.rule}: {side} {res}, final {g['away']} {g['away_pts']:.0f}–{g['home_pts']:.0f} {g['home']}"})
    # system jobs
    for key, text in (("last_retrain", "Models retrained on the newest games"), ("oddsapi_last", "Prices pulled from regulated books")):
        v = st.meta(key)
        if v and v >= since:
            ev.append({"ts": v, "kind": "system", "text": text})
    ev.sort(key=lambda e: e["ts"], reverse=True)
    return ev[:cap]


def ledger(st: Store, labels: dict):
    b = st.q("select * from paper_bets order by ts")
    if b.empty:
        return []
    G = _games(st)
    out = []
    for r in b.itertuples(index=False):
        g = G.loc[r.game_id] if r.game_id in G.index else None
        f = lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else x  # noqa: E731
        out.append({"rule": r.rule, "label": labels.get(r.rule, r.rule), "game": r.game_id, "ts": r.ts,
                    "date": None if g is None else g["date"], "away": None if g is None else g["away"],
                    "home": None if g is None else g["home"], "side": r.side, "line": f(r.line), "price": f(r.price),
                    "book": r.book, "ev": f(r.ev), "stake": f(r.stake), "p_fair": f(r.p_fair_at_bet),
                    "p_close": f(r.p_fair_close), "clv": f(r.clv), "won": f(r.won), "pnl": f(r.pnl),
                    "score": None if g is None or pd.isna(g["home_pts"]) else [g["away_pts"], g["home_pts"]],
                    "void": f(getattr(r, "void", None))})
    return out


def lines(st: Store, game_ids):
    if not game_ids:
        return {}
    q = st.q(f"select ts, game_id, ml_home, ml_away, total from odds where kind='live' and source='espn' "
             f"and game_id in ({','.join('?' * len(game_ids))}) order by ts", tuple(game_ids))
    out = {}
    for gid, x in q.groupby("game_id"):
        x = x.dropna(subset=["ml_home", "ml_away"])
        if x.empty:
            continue
        p = _fair_home(x["ml_home"], x["ml_away"])
        out[gid] = {"ts": x["ts"].tolist(), "p": np.round(p, 4).tolist(),
                    "total": [None if pd.isna(v) else float(v) for v in x["total"]]}
    return out


def lab(st: Store, games: list, labels: dict):
    try:
        runs = json.loads(st.meta("runs") or "[]")
    except ValueError:
        runs = []
    pipeline = {"runs": runs[-96:], "runs_total": int(st.meta("runs_total") or 0),
                "last_retrain": st.meta("last_retrain"), "oddsapi_last": st.meta("oddsapi_last"),
                "oddsapi_left": st.meta("oddsapi_left"), "study_week": st.meta("study_week"),
                "backfilled": st.meta("backfilled")}
    out = {"pipeline": pipeline}
    for k, fn in (("inventory", lambda: inventory(st)), ("events", lambda: events(st)),
                  ("ledger", lambda: ledger(st, labels))):
        try:
            out[k] = fn()
        except Exception as e:  # noqa: BLE001
            out[k] = None
            out.setdefault("errors", {})[k] = repr(e)[:200]
    return out
