import math
import pathlib
import random
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dsr_lite as d  # noqa: E402

EXAMPLE = ROOT / "examples" / "mom12m_1964_1989.csv"


def cdf(x):  # independent of statistics.NormalDist: erf
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def inv(p):  # independent inverse: bisection on the erf cdf
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return lo


def reference(r, n, v):
    """Plain-loop DSR straight from the paper's formulas (no numpy, no statistics)."""
    t = len(r)
    m = sum(r) / t
    sd1 = math.sqrt(sum((x - m) ** 2 for x in r) / (t - 1))
    sd0 = math.sqrt(sum((x - m) ** 2 for x in r) / t)
    g3 = sum((x - m) ** 3 for x in r) / t / sd0**3
    g4 = sum((x - m) ** 4 for x in r) / t / sd0**4
    sr = m / sd1
    g = 0.5772156649015329
    sr0 = 0.0 if n < 2 else math.sqrt(v) * ((1 - g) * inv(1 - 1 / n) + g * inv(1 - 1 / (n * math.e)))
    return cdf((sr - sr0) * math.sqrt(t - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))


def series(seed=3, n=120, mu=0.1):
    rng = random.Random(seed)
    return [rng.gauss(mu, 1) * (1 + 0.3 * rng.random()) for _ in range(n)]


def write(tmp_path, header, rows):
    p = tmp_path / "x.csv"
    p.write_text("\n".join([",".join(header)] + [",".join(map(str, r)) for r in rows]) + "\n")
    return str(p)


@pytest.mark.parametrize("trials", [1, 5, 50, 1000])
def test_known_answer_matches_independent_computation(trials):
    r = series()
    got = d.deflated_sharpe(np.array(r), trials)["dsr"]
    assert got == pytest.approx(reference(r, trials, 1 / (len(r) - 1)), abs=1e-9)


def test_worked_example_matches_the_published_overfit_kit_output():
    head, x = d.load(str(EXAMPLE))
    sel = head.index("OP")
    v = float(np.var([d.moments(x[:, j])[0] for j in range(len(head))], ddof=1))
    out = d.deflated_sharpe(x[:, sel], len(head), v)
    assert (round(out["sharpe"], 4), round(out["hurdle"], 4), round(out["dsr"], 3)) == (0.2414, 0.1629, 0.874)
    assert out["dsr"] == pytest.approx(reference(list(x[:, sel]), len(head), v), abs=1e-9)


def test_cli_example_exit_code_and_output(capsys):
    assert d.main([str(EXAMPLE), "--selected", "OP", "--periods-per-year", "12"]) == 1
    assert "deflated SR   : 0.874" in capsys.readouterr().out


def test_more_trials_never_help():
    r = np.array(series())
    vals = [d.deflated_sharpe(r, n)["dsr"] for n in (1, 2, 10, 100)]
    assert vals == sorted(vals, reverse=True)


@pytest.mark.parametrize("cell", ["nan", "inf", "-inf", "abc"])
def test_nan_inf_and_text_are_refused(tmp_path, cell, capsys):
    rows = [[v] for v in series()]
    rows[40] = [cell]
    assert d.main([write(tmp_path, ["r"], rows), "--trials", "3"]) == 2
    assert "REFUSED" in capsys.readouterr().err


def test_look_ahead_dates_are_refused(tmp_path):
    base = [(f"2020-01-{i + 1:02d}", v) for i, v in enumerate(series(n=31))]
    path = write(tmp_path, ["date", "r"], base)
    assert d.main([path, "--trials", "2"]) in (0, 1)  # a clean file is accepted
    shuffled = base[:10] + [base[12], base[11]] + base[13:]
    assert d.main([write(tmp_path, ["date", "r"], shuffled), "--trials", "2"]) == 2  # out of order
    assert d.main([write(tmp_path, ["date", "r"], base + [base[-1]]), "--trials", "2"]) == 2  # duplicate day
    future = base[:-1] + [("2999-01-01", base[-1][1])]
    assert d.main([write(tmp_path, ["date", "r"], future), "--trials", "2"]) == 2  # dated in the future


def test_short_constant_and_missing_trials_are_refused(tmp_path):
    assert d.main([write(tmp_path, ["r"], [[0.1]] * 40), "--trials", "2"]) == 2
    assert d.main([write(tmp_path, ["r"], [[v] for v in series(n=10)]), "--trials", "2"]) == 2
    assert d.main([write(tmp_path, ["r"], [[v] for v in series()])]) == 2
    assert d.main([write(tmp_path, ["a", "b"], [[v, v] for v in series()])]) == 2  # which column?


def test_unknown_selected_column_is_refused_not_a_traceback(tmp_path, capsys):
    path = write(tmp_path, ["a", "b"], [[v, v * 2] for v in series()])
    assert d.main([path, "--selected", "NOPE"]) == 2
    assert "NOPE" in capsys.readouterr().err


def test_integer_period_and_day_indexes_are_accepted_when_increasing(tmp_path):
    for name in ("period", "day"):
        head, x = d.load(write(tmp_path, [name, "r"], [(i + 1, v) for i, v in enumerate(series())]))
        assert head == ["r"] and x.shape == (120, 1)
    bad = [(i + 1, v) for i, v in enumerate(series())]
    bad[50] = (3, bad[50][1])
    with pytest.raises(d.InputError):
        d.load(write(tmp_path, ["period", "r"], bad))


def test_year_column_is_an_index_not_a_trial(tmp_path):
    rows = [(1900 + i, v) for i, v in enumerate(series())]
    head, x = d.load(write(tmp_path, ["year", "r"], rows))
    assert head == ["r"] and x.shape == (120, 1)
    with pytest.raises(d.InputError):  # years out of order, and a year in the future
        d.load(write(tmp_path, ["year", "r"], rows[:5] + rows[6:7] + rows[5:6] + rows[7:]))
    with pytest.raises(d.InputError):
        d.load(write(tmp_path, ["year", "r"], [(2900 + i, v) for i, v in enumerate(series())]))


def test_non_positive_sharpe_variance_is_refused_not_scored_zero(monkeypatch):
    # With sample moments den >= 0 always (kurtosis >= skew^2 + 1), so the branch is only reachable with moments
    # that no sample can give; force them to pin that the guard refuses instead of returning DSR 0.0.
    monkeypatch.setattr(d, "moments", lambda r: (1.0, 3.0, 2.0))
    with pytest.raises(d.InputError, match="variance of the Sharpe estimate is not positive"):
        d.deflated_sharpe(np.arange(40.0), 3)
