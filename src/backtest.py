#!/usr/bin/env python3
"""Walk-forward backtest of the football betting model.

For every match day in the test window it rebuilds the model using ONLY results
before that day (same HISTORY_DAYS window as the live bot, same predict_match()
and match_probs() as main.py), then scores the predictions against what happened
and against the market's own prices.

Data: football-data.co.uk season CSVs (free, no key). Run from the same folder as main.py:

    python backtest.py
    python backtest.py --leagues E0 E1 E2 E3 EC --days 365
    python backtest.py --seasons 2425 2526 2627 --edge 0.05

Outputs: backtest_summary.csv, backtest_calibration.csv, backtest_predictions.csv

Read it like this:
  * brier_model vs brier_market (1X2): if the model is not lower than the market, it has no edge
    over the price you are betting at.
  * the 'raw' variant bets the pure model; 'blended' mirrors the live bot (model blended with
    the market). Only trust a variant whose ROI is positive over hundreds of bets.
"""
from __future__ import annotations

import argparse
import math
from io import StringIO
from typing import Dict, List, Optional

import pandas as pd
import requests

import main as bot

COUK_URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
DEFAULT_LEAGUES = ["E0", "E1", "E2", "E3", "EC"]


# ----------------------------------------------------------------- data
def season_codes(n: int) -> List[str]:
    cur = bot._couk_season_code()
    out, a = [], int(cur[:2])
    for k in range(n):
        s = a - k
        out.append(f"{s % 100:02d}{(s + 1) % 100:02d}")
    return list(reversed(out))


def _first_col(df: pd.DataFrame, names: List[str]) -> Optional[str]:
    for n in names:
        if n in df.columns:
            return n
    return None


def parse_couk_csv(text: str, league: str) -> pd.DataFrame:
    raw = pd.read_csv(StringIO(text), on_bad_lines="skip")
    raw.columns = [str(c).strip() for c in raw.columns]
    need = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    if any(c not in raw.columns for c in need):
        return pd.DataFrame()
    raw = raw.dropna(subset=need).copy()
    oh = _first_col(raw, ["AvgH", "B365H"])
    od = _first_col(raw, ["AvgD", "B365D"])
    oa = _first_col(raw, ["AvgA", "B365A"])
    oo = _first_col(raw, ["Avg>2.5", "B365>2.5"])
    ou = _first_col(raw, ["Avg<2.5", "B365<2.5"])
    rows = []
    for _, r in raw.iterrows():
        iso = bot._couk_to_utc_iso(r["Date"], r.get("Time"))
        if not iso:
            continue
        try:
            hg, ag = int(float(r["FTHG"])), int(float(r["FTAG"]))
        except (TypeError, ValueError):
            continue

        def odd(col):
            try:
                v = float(r[col]) if col else float("nan")
                return v if v > 1.0 else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        rows.append({"league": league, "utcDate": iso,
                     "home": str(r["HomeTeam"]).strip(), "away": str(r["AwayTeam"]).strip(),
                     "hg": hg, "ag": ag,
                     "odds_h": odd(oh), "odds_d": odd(od), "odds_a": odd(oa),
                     "odds_o25": odd(oo), "odds_u25": odd(ou)})
    return pd.DataFrame(rows)


def load_data(leagues: List[str], seasons: List[str]) -> pd.DataFrame:
    frames = []
    for lg in leagues:
        for s in seasons:
            url = COUK_URL.format(season=s, code=lg)
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                try:
                    text = r.content.decode("utf-8-sig")
                except UnicodeDecodeError:
                    text = r.content.decode("ISO-8859-1")
                df = parse_couk_csv(text, lg)
                print(f"  loaded {lg} {s}: {len(df)} matches", flush=True)
                frames.append(df)
            except Exception as e:
                print(f"  skip {lg} {s}: {e}", flush=True)
    if not frames:
        raise SystemExit("No data loaded - check your internet connection / league codes.")
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------- scoring helpers
def devig3(h: float, d: float, a: float):
    if not (h > 1 and d > 1 and a > 1):
        return None
    ih, idr, ia = 1 / h, 1 / d, 1 / a
    s = ih + idr + ia
    return ih / s, idr / s, ia / s


def devig2(a: float, b: float):
    if not (a > 1 and b > 1):
        return None
    ia, ib = 1 / a, 1 / b
    return ia / (ia + ib)


def _isnan(x) -> bool:
    return x != x


# ----------------------------------------------------------------- the backtest
def predict_rows(df: pd.DataFrame, days: int, history_days: int, min_matches: int) -> pd.DataFrame:
    """Walk forward day by day; return one row per test match with model probabilities."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["utcDate"], utc=True).dt.tz_localize(None).dt.normalize()
    d = d.sort_values("date").reset_index(drop=True)
    end = d["date"].max()
    start = end - pd.Timedelta(days=days)
    test_days = sorted(d.loc[d["date"] >= start, "date"].unique())
    out = []
    for i, day in enumerate(test_days):
        window = d[(d["date"] < day) & (d["date"] >= day - pd.Timedelta(days=history_days))]
        if len(window) < min_matches:
            continue
        lb = bot.compute_league_baselines(window)
        ti = bot.compute_team_indices(window, lb)
        for _, m in d[d["date"] == day].iterrows():
            lh, la, conf, _bh, _ba = bot.predict_match(lb, ti, window, m["league"], m["home"], m["away"])
            p = bot.match_probs(lh, la)
            row = {"date": day.date().isoformat(), "league": m["league"], "home": m["home"], "away": m["away"],
                   "hg": m["hg"], "ag": m["ag"], "lh": lh, "la": la, "confidence": conf,
                   "p_home": p["p_home"], "p_draw": p["p_draw"], "p_away": p["p_away"],
                   "p_over_2_5": p["p_over_2_5"], "p_btts_yes": p["p_btts_yes"],
                   "odds_h": m["odds_h"], "odds_d": m["odds_d"], "odds_a": m["odds_a"],
                   "odds_o25": m["odds_o25"], "odds_u25": m["odds_u25"]}
            out.append(row)
        if (i + 1) % 25 == 0:
            print(f"  ...{i + 1}/{len(test_days)} match days", flush=True)
    return pd.DataFrame(out)


def score_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    """Add outcomes, Brier / log-loss for model and market."""
    p = pred.copy()
    p["y_home"] = (p["hg"] > p["ag"]).astype(int)
    p["y_draw"] = (p["hg"] == p["ag"]).astype(int)
    p["y_away"] = (p["hg"] < p["ag"]).astype(int)
    p["y_over25"] = ((p["hg"] + p["ag"]) > 2).astype(int)
    p["y_btts"] = ((p["hg"] > 0) & (p["ag"] > 0)).astype(int)

    def brier3(ph, pd_, pa, r):
        return (ph - r["y_home"]) ** 2 + (pd_ - r["y_draw"]) ** 2 + (pa - r["y_away"]) ** 2

    def ll3(ph, pd_, pa, r):
        pr = ph if r["y_home"] else (pd_ if r["y_draw"] else pa)
        return -math.log(max(pr, 1e-9))

    b_m, l_m, b_k, l_k, o_b, o_k, bt_b = [], [], [], [], [], [], []
    m_h, m_d, m_a = [], [], []
    for _, r in p.iterrows():
        b_m.append(brier3(r["p_home"], r["p_draw"], r["p_away"], r))
        l_m.append(ll3(r["p_home"], r["p_draw"], r["p_away"], r))
        mk = devig3(r["odds_h"], r["odds_d"], r["odds_a"]) if not (_isnan(r["odds_h"]) or _isnan(r["odds_d"]) or _isnan(r["odds_a"])) else None
        if mk:
            m_h.append(mk[0]); m_d.append(mk[1]); m_a.append(mk[2])
            b_k.append(brier3(*mk, r)); l_k.append(ll3(*mk, r))
        else:
            m_h.append(float("nan")); m_d.append(float("nan")); m_a.append(float("nan"))
            b_k.append(float("nan")); l_k.append(float("nan"))
        o_b.append((r["p_over_2_5"] - r["y_over25"]) ** 2)
        mo = devig2(r["odds_o25"], r["odds_u25"]) if not (_isnan(r["odds_o25"]) or _isnan(r["odds_u25"])) else None
        o_k.append((mo - r["y_over25"]) ** 2 if mo is not None else float("nan"))
        bt_b.append((r["p_btts_yes"] - r["y_btts"]) ** 2)
    p["brier_model"], p["logloss_model"] = b_m, l_m
    p["brier_market"], p["logloss_market"] = b_k, l_k
    p["mkt_home"], p["mkt_draw"], p["mkt_away"] = m_h, m_d, m_a
    p["brier_o25_model"], p["brier_o25_market"], p["brier_btts_model"] = o_b, o_k, bt_b
    return p


def simulate_bets(p: pd.DataFrame, variant: str, edge: float) -> pd.DataFrame:
    """One flat 1-unit bet per match on the best edge >= `edge` (1X2 and Over/Under 2.5).

    variant 'raw' bets pure model probabilities; 'blended' mirrors the live bot, which
    blends 1X2 with the market (MARKET_BLEND_ALPHA) and goals markets (MARKET_BLEND_ALPHA_GOALS).
    """
    rows = []
    for _, r in p.iterrows():
        cands = []
        mh, md, ma = r["mkt_home"], r["mkt_draw"], r["mkt_away"]
        ph, pdr, pa = r["p_home"], r["p_draw"], r["p_away"]
        po = r["p_over_2_5"]
        if variant == "blended" and not _isnan(mh):
            ph = bot.blend(ph, mh, bot.MARKET_BLEND_ALPHA)
            pdr = bot.blend(pdr, md, bot.MARKET_BLEND_ALPHA)
            pa = bot.blend(pa, ma, bot.MARKET_BLEND_ALPHA)
        mo = devig2(r["odds_o25"], r["odds_u25"]) if not (_isnan(r["odds_o25"]) or _isnan(r["odds_u25"])) else None
        if variant == "blended" and mo is not None:
            po = bot.blend(po, mo, bot.MARKET_BLEND_ALPHA_GOALS)
        options = [("HOME WIN", ph, r["odds_h"], r["y_home"]),
                   ("DRAW", pdr, r["odds_d"], r["y_draw"]),
                   ("AWAY WIN", pa, r["odds_a"], r["y_away"]),
                   ("OVER 2.5", po, r["odds_o25"], r["y_over25"]),
                   ("UNDER 2.5", 1 - po, r["odds_u25"], 1 - r["y_over25"])]
        for bet, prob, odds, won in options:
            if _isnan(odds) or odds < bot.MIN_DECIMAL_ODDS or odds > bot.MAX_DECIMAL_ODDS:
                continue
            e = prob - 1.0 / odds
            if e >= edge:
                cands.append((e, bet, prob, odds, won))
        if cands:
            e, bet, prob, odds, won = max(cands)
            rows.append({"variant": variant, "league": r["league"], "date": r["date"], "home": r["home"],
                         "away": r["away"], "bet": bet, "prob": prob, "odds": odds, "edge": e,
                         "won": int(won), "profit": (odds - 1.0) if won else -1.0})
    return pd.DataFrame(rows)


def summarise(scored: pd.DataFrame, bets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("ALL", scored)] + [(lg, g) for lg, g in scored.groupby("league")]
    for name, g in groups:
        base = {"league": name, "matches": len(g),
                "brier_model": round(g["brier_model"].mean(), 4),
                "brier_market": round(g["brier_market"].mean(), 4) if g["brier_market"].notna().any() else "",
                "logloss_model": round(g["logloss_model"].mean(), 4),
                "logloss_market": round(g["logloss_market"].mean(), 4) if g["logloss_market"].notna().any() else "",
                "o25_brier_model": round(g["brier_o25_model"].mean(), 4),
                "o25_brier_market": round(g["brier_o25_market"].mean(), 4) if g["brier_o25_market"].notna().any() else "",
                "btts_brier_model": round(g["brier_btts_model"].mean(), 4)}
        # fair comparison: only matches where the market price exists
        both = g.dropna(subset=["brier_market"])
        base["model_beats_market_1x2"] = (
            "yes" if len(both) and both["brier_model"].mean() < both["brier_market"].mean() else ("no" if len(both) else "")
        )
        for variant in sorted(bets["variant"].unique()) if not bets.empty else []:
            b = bets[(bets["variant"] == variant) & ((bets["league"] == name) if name != "ALL" else True)]
            n = len(b)
            row = dict(base)
            row.update({"variant": variant, "bets": n,
                        "hit_rate": f"{b['won'].mean() * 100:.0f}%" if n else "",
                        "roi_per_bet": round(b["profit"].mean(), 3) if n else "",
                        "profit_units": round(b["profit"].sum(), 1) if n else "",
                        "avg_odds": round(b["odds"].mean(), 2) if n else "",
                        "avg_edge": f"{b['edge'].mean() * 100:.1f}%" if n else "",
                        "note": "LOW SAMPLE (<100 bets)" if n < 100 else ""})
            rows.append(row)
        if bets.empty:
            rows.append(base)
    return pd.DataFrame(rows)


def calibration_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Every 1X2 probability the model produced, binned, vs how often it happened."""
    recs = []
    for _, r in scored.iterrows():
        recs.append((r["p_home"], r["y_home"]))
        recs.append((r["p_draw"], r["y_draw"]))
        recs.append((r["p_away"], r["y_away"]))
    c = pd.DataFrame(recs, columns=["p", "y"])
    edges = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]
    c["band"] = pd.cut(c["p"], edges, right=False)
    t = c.groupby("band", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()
    t["gap_pts"] = ((t["actual"] - t["predicted"]) * 100).round(1)
    t["predicted"] = (t["predicted"] * 100).round(1)
    t["actual"] = (t["actual"] * 100).round(1)
    t["band"] = t["band"].astype(str)
    return t


def run(df: pd.DataFrame, days: int, history_days: int, min_matches: int, edge: float):
    pred = predict_rows(df, days, history_days, min_matches)
    if pred.empty:
        raise SystemExit("No test matches - not enough history. Add more seasons with --seasons.")
    scored = score_predictions(pred)
    bets = pd.concat([simulate_bets(scored, "raw", edge), simulate_bets(scored, "blended", edge)], ignore_index=True)
    return scored, bets, summarise(scored, bets), calibration_table(scored)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leagues", nargs="+", default=DEFAULT_LEAGUES,
                    help="football-data.co.uk division codes (E0 Premier, E1 Championship, E2 League One, E3 League Two, EC National League)")
    ap.add_argument("--seasons", nargs="+", default=None, help="e.g. 2425 2526 2627 (default: last 3)")
    ap.add_argument("--days", type=int, default=365, help="length of the test window in days")
    ap.add_argument("--edge", type=float, default=bot.MIN_EDGE, help="minimum edge to place a bet")
    ap.add_argument("--min-matches", type=int, default=150, help="min matches of history before predicting a day")
    args = ap.parse_args()

    seasons = args.seasons or season_codes(3)
    print(f"Backtest: leagues={args.leagues} seasons={seasons} days={args.days} edge={args.edge}")
    df = load_data(args.leagues, seasons)
    scored, bets, summary, calib = run(df, args.days, bot.HISTORY_DAYS, args.min_matches, args.edge)

    scored.to_csv("backtest_predictions.csv", index=False)
    summary.to_csv("backtest_summary.csv", index=False)
    calib.to_csv("backtest_calibration.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n=== SUMMARY ===")
        print(summary.to_string(index=False))
        print("\n=== 1X2 CALIBRATION (all model probabilities) ===")
        print(calib.to_string(index=False))
    print("\nWrote backtest_summary.csv, backtest_calibration.csv, backtest_predictions.csv")


if __name__ == "__main__":
    main()
