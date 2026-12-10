"""Does the gauntlet actually work? Controls with answers known in advance.

This is the test suite that decides whether anything in RESEARCH_LOG.md counts.
Six signal families have been run through this harness and all six were killed.
There are two explanations for that, and they are not equally good news:

  (a) the signals were genuinely worthless, or
  (b) the harness kills everything, including real edges.

A validator that has only ever returned FAIL cannot tell you which. So it is
pointed here at signals whose verdict is not in doubt:

  * a COIN FLIP, which must be killed                       (negative control)
  * a signal that PEEKS at future bars, which must survive  (positive control)
  * ALWAYS LONG in a rising market, which must be killed although it makes
    money, because the side-matched baseline is also long and also makes money
                                                            (specificity control)

The third is the one worth reading. It is the whole argument for why "it was
profitable over the backtest" is not evidence: in a market that rose, random
entries rose too. If this test ever starts passing a buy-and-hold proxy, every
positive result the project has ever produced is void.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import gauntlet

HORIZON = 12
TP = 0.010
SL = 0.006
BARS = 1200


def synth(seed: int, drift: float = 0.0, sigma: float = 0.004,
          bars: int = BARS) -> pd.DataFrame:
    """A geometric random walk with OHLC, deterministic for a given seed.

    `drift` is the per-bar expected log return, which is how the specificity
    control manufactures a bull market without any predictable structure in it.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(drift, sigma, bars)
    close = 25_000.0 * np.exp(np.cumsum(steps))
    # Intrabar range, independent of the step, so highs and lows carry no
    # information about direction that a signal could accidentally exploit.
    span = np.abs(rng.normal(0.0, sigma * 0.6, bars))
    high = close * (1 + span)
    low = close * (1 - span)
    idx = pd.date_range("2024-01-01", periods=bars, freq="h")
    return pd.DataFrame({"Close": close, "High": high, "Low": low,
                         "Open": close, "Volume": 1.0}, index=idx)


def coin_flip(df, seed: int = 11):
    """Signals with no relationship to the data at all."""
    rng = np.random.default_rng(seed)
    draw = rng.random(len(df))
    return draw < 0.15, (draw >= 0.15) & (draw < 0.30)


def look_ahead(df):
    """Cheats: reads the close HORIZON bars ahead. Must pass, or the harness
    is incapable of recognising an edge and every FAIL it has produced is
    uninterpretable."""
    c = df["Close"].to_numpy(dtype=float)
    fut = np.full(len(c), np.nan)
    fut[: len(c) - HORIZON] = c[HORIZON:]
    up = fut > c * (1 + TP)
    dn = fut < c * (1 - TP)
    return np.nan_to_num(up, nan=0).astype(bool), np.nan_to_num(dn, nan=0).astype(bool)


def always_long(df):
    """Long on every bar. In a rising market this makes money and still has to
    be killed, because the baseline is long just as often."""
    n = len(df)
    return np.ones(n, dtype=bool), np.zeros(n, dtype=bool)


def _run(df, name, sig):
    return gauntlet.run(df, name, symbol="SYNTH", horizon=HORIZON,
                        tp_pct=TP, sl_pct=SL, signals=sig)


# ---------------------------------------------------------------------------


def test_negative_control_coin_flip_is_killed():
    """A signal with zero information must not survive the gauntlet."""
    df = synth(seed=1)
    v = _run(df, "coin_flip", coin_flip(df))
    assert not v.passed, f"gauntlet PASSED a coin flip:\n{v.report()}"
    # It must die on the baseline comparison specifically -- dying only on
    # sample size or cost stress would mean the baseline test never engaged.
    names = {g.name for g in v.gates if g.blocking and not g.passed}
    assert "beats_random" in names or "bonferroni" in names, \
        f"coin flip died, but not on the random baseline: {names}\n{v.report()}"


def test_positive_control_lookahead_survives():
    """A signal that can see the future must clear every blocking gate.

    This is the test that gives the project's negative results meaning. If it
    fails, the harness rejects real edges and nothing else here can be trusted.
    """
    df = synth(seed=2)
    v = _run(df, "look_ahead", look_ahead(df))
    failed = [g.name for g in v.gates if g.blocking and not g.passed]
    assert v.passed, (
        "the gauntlet KILLED a signal with perfect foresight, so it cannot "
        f"detect a real edge. Failed: {failed}\n{v.report()}")
    assert v.stats["mean_net_pct"] > 0


def test_specificity_control_buy_and_hold_in_a_bull_market_is_killed():
    """Always-long in a rising market: profitable, and still not an edge.

    The point of a side-matched random baseline is that it absorbs drift. If
    this ever passes, every positive result the project has produced is void,
    because it would mean the harness scores exposure as skill.
    """
    df = synth(seed=3, drift=0.0004)          # ~+0.04%/bar, a clear uptrend
    v = _run(df, "always_long", always_long(df))
    assert v.stats["mean_net_pct"] > 0, (
        "the setup is wrong, not the harness: always-long did not even make "
        "money here, so this says nothing about drift")
    assert not v.passed, (
        "the gauntlet scored plain long exposure in an uptrend as an edge:\n"
        f"{v.report()}")


def test_cost_model_matches_the_simulator():
    """The break-even gate must use the cost the simulator actually charges.

    An independently estimated cost would silently compare the strategy
    against a toll it never paid.
    """
    from app import charges, signal_eval
    price, qty = 25_000.0, signal_eval.NOTIONAL / 25_000.0
    settled = charges.settle(price, price, qty, segment="futures",
                             apply_tax=False)
    expected = (settled.charges / signal_eval.NOTIONAL * 100.0
                + 2.0 * signal_eval.SLIP_BPS / 10_000.0 * 100.0)
    assert gauntlet.round_trip_cost_pct(price) == pytest.approx(expected)


def test_break_even_formula_is_the_tp_rate_bar():
    """p* = (SL + cost) / (TP + SL), compared against TP rate.

    Pinned because comparing it against HIT rate instead is the method error
    that made GOLD look feasible at a 42% hit rate while it lost money.
    """
    # Symmetric bands, no cost: a coin flip is exactly break-even.
    assert gauntlet.break_even_tp_rate(0.01, 0.01, 0.0) == pytest.approx(0.5)
    # Cost only ever raises the bar.
    assert gauntlet.break_even_tp_rate(0.01, 0.01, 0.1) > 0.5
    # The desk's live geometry: TP 1.0 / SL 0.6 needs well under half.
    assert 0.35 < gauntlet.break_even_tp_rate(0.010, 0.006, 0.05) < 0.45


def test_injected_signals_must_match_the_frame():
    """A length mismatch is a silent misalignment, so it must raise."""
    from app import signal_eval
    df = synth(seed=4, bars=400)
    with pytest.raises(ValueError, match="must be 400 bars"):
        signal_eval.event_study(df, "x", signals=(np.ones(10, bool),
                                                  np.zeros(10, bool)))


def test_gauntlet_refuses_a_short_sample():
    """Too few signals must stop the run, not produce a confident verdict."""
    df = synth(seed=5, bars=300)
    n = len(df)
    sparse = np.zeros(n, dtype=bool)
    sparse[::100] = True                       # 3 signals
    v = _run(df, "sparse", (sparse, np.zeros(n, dtype=bool)))
    assert not v.passed
    assert v.gates[0].name == "sample_size" and not v.gates[0].passed


def test_cost_stress_gate_is_not_inert():
    """Raising slippage must actually change the measured return.

    Regression: `_outcome_table` binds SLIP_BPS as a DEFAULT ARGUMENT at import
    time, so the gauntlet's attempt to stress costs by reassigning the module
    global did nothing and the gate reported the unstressed figure for both 1x
    and 2x. It looked like a passing gate. The controls exposed it only because
    the two numbers printed identically, which is why the slippage now travels
    as an explicit argument.
    """
    from app import signal_eval
    df = synth(seed=2)
    sig = look_ahead(df)
    runs = [signal_eval.event_study(df, "look_ahead", horizon=HORIZON, tp_pct=TP,
                                    sl_pct=SL, n_random=25, signals=sig,
                                    slip_bps=b).mean_net_pct
            for b in (1.0, 2.0, 20.0)]
    assert runs[0] > runs[1] > runs[2], (
        f"cost stress is inert -- returns did not fall with slippage: {runs}")
