#!/usr/bin/env python3
"""dsr-lite: Sharpe and deflated Sharpe ratio of a returns CSV. MIT licence. Python 3.9+, numpy only.

    python dsr_lite.py returns.csv --selected OP            # every other column counts as another trial
    python dsr_lite.py returns.csv --trials 20              # one series, you tried 20 ideas
    options: --periods-per-year 12   --sr-var V (variance of the trials' per-period Sharpes; default as below)

Formula: Bailey, D. H. and Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting for Selection Bias,
Backtest Overfitting and Non-Normality", Journal of Portfolio Management 40(5): 94-107. With per-period Sharpe SR,
T periods, skew g3, Pearson kurtosis g4 (population moments):
    SR0 = sqrt(V) * ((1-gamma) * Z(1-1/N) + gamma * Z(1-1/(N*e)))      expected best SR of N zero-skill trials
    DSR = Z_cdf((SR - SR0) * sqrt(T-1) / sqrt(1 - g3*SR + (g4-1)/4 * SR^2))
V is the sample variance of the trials' Sharpes when you pass several columns. With one column and --trials N it is
1/(T-1), the sampling variance of one Sharpe under zero skill: a lenient hurdle. Pass --sr-var if you know better.
It does not know how many ideas you tried but did not keep: count them honestly. DSR >= 0.95 is the usual bar.

Input rules (exit 2 on any breach): numeric cells only, no NaN/inf, at least 30 rows, no constant series. If the first
column is named date/time/period/month/day/year it is the index (dates or integers): it must be strictly increasing and not in the future, so a
shuffled or look-ahead-stamped file is refused. Returns are used in file order: never sort or shift them to fit.
This is a calculator, not a verdict: it checks one number, not whether your process was clean.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import sys
from statistics import NormalDist

import numpy as np

MIN_ROWS = 30
GAMMA = 0.5772156649015329  # Euler-Mascheroni
DATE_NAMES = {"date", "time", "datetime", "period", "month", "day", "year"}
Z = NormalDist()


class InputError(ValueError):
    pass


def parse_stamp(s: str) -> dt.datetime:
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y%m%d", "%Y%m"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            pass
    try:
        v = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        raise InputError(f"unreadable date {s!r}") from None
    return v.replace(tzinfo=None) if v.tzinfo is None else v.astimezone(dt.timezone.utc).replace(tzinfo=None)


def load(path: str, now: dt.datetime | None = None) -> tuple[list[str], np.ndarray]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r]
    if len(rows) < 2:
        raise InputError("no data rows")
    head, body = [h.strip() for h in rows[0]], rows[1:]
    if any(len(r) != len(head) for r in body):
        raise InputError("ragged rows")
    if head[0].lower() in DATE_NAMES:
        now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        cells = [r[0].strip() for r in body]
        if all(c.isascii() and c.isdigit() for c in cells):  # integer index: a counter, a year, or YYYYMM / YYYYMMDD
            stamps = [int(c) for c in cells]
            last = cells[-1]
            if len(last) == 4 and stamps[-1] > now.year or len(last) in (6, 8) and parse_stamp(last) > now:
                raise InputError("a row is dated in the future (look-ahead)")
        else:
            stamps = [parse_stamp(c) for c in cells]
            if stamps[-1] > now:
                raise InputError("a row is dated in the future (look-ahead)")
        if any(b <= a for a, b in zip(stamps, stamps[1:])):
            raise InputError("dates are not strictly increasing (unsorted or duplicated rows)")
        head, body = head[1:], [r[1:] for r in body]
    if not head or len(set(head)) != len(head):
        raise InputError("need at least one column, with distinct names")
    try:
        x = np.array([[float(c) for c in r] for r in body], dtype=float)
    except ValueError:
        raise InputError("non-numeric cell") from None
    if not np.isfinite(x).all():
        raise InputError("NaN or infinite value")
    return head, x


def moments(r: np.ndarray) -> tuple[float, float, float]:
    """Per-period Sharpe (sample sd, ddof=1), skew and Pearson kurtosis (population moments)."""
    sd = r.std(ddof=1)
    if len(r) < MIN_ROWS:
        raise InputError(f"need at least {MIN_ROWS} periods, got {len(r)}")
    if sd == 0:
        raise InputError("constant series: Sharpe undefined")
    m, s = r.mean(), r.std()
    return float(m / sd), float(((r - m) ** 3).mean() / s**3), float(((r - m) ** 4).mean() / s**4)


def expected_max_z(n: int) -> float:
    if n < 2:
        return 0.0
    return (1 - GAMMA) * Z.inv_cdf(1 - 1 / n) + GAMMA * Z.inv_cdf(1 - 1 / (n * math.e))


def deflated_sharpe(r: np.ndarray, n_trials: int, sr_var: float | None = None) -> dict:
    sr, g3, g4 = moments(r)
    t = len(r)
    if n_trials < 1:
        raise InputError("trials must be >= 1")
    v = 1 / (t - 1) if sr_var is None else sr_var
    if v < 0:
        raise InputError("sr-var must be >= 0")
    sr0 = math.sqrt(v) * expected_max_z(n_trials)
    den = 1 - g3 * sr + (g4 - 1) / 4 * sr * sr
    if den <= 0:
        raise InputError("variance of the Sharpe estimate is not positive")
    dsr = Z.cdf((sr - sr0) * math.sqrt(t - 1) / math.sqrt(den))
    return {"sharpe": sr, "skew": g3, "kurtosis": g4, "periods": t, "trials": n_trials, "hurdle": sr0, "dsr": dsr,
            "psr": Z.cdf(sr * math.sqrt(t - 1) / math.sqrt(den))}


def reading(d: dict, ppy: float) -> str:
    ann = d["sharpe"] * math.sqrt(ppy)
    if d["dsr"] >= 0.95:
        return (f"Sharpe {ann:.2f}/yr still looks real after counting {d['trials']} trial(s) "
                f"(DSR {d['dsr']:.3f} >= 0.95). It tests luck from selection, not costs or your process.")
    return (f"Sharpe {ann:.2f}/yr is not distinguishable from the best of {d['trials']} zero-skill trial(s) "
            f"(DSR {d['dsr']:.3f} < 0.95): treat it as luck until forward data says otherwise.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sharpe and deflated Sharpe ratio of a returns CSV.")
    ap.add_argument("csv")
    ap.add_argument("--selected", help="column to judge; all other columns count as trials")
    ap.add_argument("--trials", type=int, help="number of trials tried (single-column file)")
    ap.add_argument("--periods-per-year", type=float, default=252.0)
    ap.add_argument("--sr-var", type=float, help="variance of the trials' per-period Sharpes")
    a = ap.parse_args(argv)
    try:
        head, x = load(a.csv)
        if a.periods_per_year <= 0:
            raise InputError("periods-per-year must be > 0")
        if a.selected and a.selected not in head:
            raise InputError(f"no column {a.selected!r}")
        sel = head.index(a.selected) if a.selected else 0
        if len(head) > 1 and not a.selected:
            raise InputError("several columns: say which one with --selected")
        n, v = (a.trials, a.sr_var) if len(head) == 1 else (len(head), a.sr_var)
        if len(head) == 1 and n is None:
            raise InputError("one column: say how many trials you tried with --trials")
        if len(head) > 1 and a.trials is not None and a.trials < len(head):
            raise InputError("--trials is below the number of columns")
        if len(head) > 1:
            if a.trials:
                n = a.trials
            if v is None:
                v = float(np.var([moments(x[:, j])[0] for j in range(len(head))], ddof=1))
        d = deflated_sharpe(x[:, sel], n, v)
    except (InputError, OSError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(f"series        : {head[sel]} ({d['periods']} periods, {d['trials']} trial(s))")
    print(f"Sharpe        : {d['sharpe']:.4f} per period, {d['sharpe'] * math.sqrt(a.periods_per_year):.2f} annualised")
    print(f"skew / kurt   : {d['skew']:.2f} / {d['kurtosis']:.2f} (Pearson, normal = 3)")
    print(f"PSR vs 0      : {d['psr']:.3f}")
    print(f"luck hurdle   : {d['hurdle']:.4f} per period (expected best of {d['trials']} zero-skill trials)")
    print(f"deflated SR   : {d['dsr']:.3f}  [{'PASS' if d['dsr'] >= 0.95 else 'FAIL'}, needs >= 0.95]")
    print(reading(d, a.periods_per_year))
    return 0 if d["dsr"] >= 0.95 else 1


if __name__ == "__main__":
    sys.exit(main())
