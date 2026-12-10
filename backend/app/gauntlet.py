"""The gauntlet — every falsification test a candidate strategy must survive.

Why this module is the point of the project
-------------------------------------------
Argona's measured result is a LOSS: 36 closed paper trades, 30.6% win rate,
-Rs 67,731 on a Rs 5,00,000 book. Six signal families have been tested and all
six are dead. That is not the failure of the project, it is the output of it.

Finding a strategy that looks profitable is easy and worth nothing: with enough
parameter settings, instruments and date ranges, noise produces a beautiful
equity curve on demand. The hard and valuable part is a procedure that reliably
KILLS such a curve, including one you want to believe in. This module is that
procedure, written down once so every candidate gets the same exam.

Three rules it exists to enforce
--------------------------------
1. **Every bar is declared before the data is seen.** The thresholds are module
   constants below. A gate is never relaxed to let a favourite through; the way
   to disagree with a bar is to change the constant in a commit, with a reason,
   where the change is visible.

2. **The baseline is side-matched random entry, not zero.** Any TP/SL scheme has
   a built-in win rate, and a tight TP with a wide SL wins most of its trades
   while losing money. Beating zero proves nothing; beating darts thrown with
   the same long/short mix proves the TIMING carried information. This also
   nets out drift, which is why "it made money in a bull market" never counts.

3. **The validator itself is tested on known answers.** A harness that has never
   been shown a signal whose verdict is known in advance is not evidence. See
   `tests/test_gauntlet_controls.py`: a coin flip must FAIL, and a signal that
   peeks at the next bar must PASS. Without the positive control, "everything
   fails" is indistinguishable from "the harness is broken" — which is the
   failure mode that would quietly invalidate every result in RESEARCH_LOG.md.

Usage
-----
    python -m app.gauntlet NIFTY momentum
    python -m app.gauntlet SPY scalp_momentum --period 2y --interval 1h --json
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, field

import numpy as np

from . import charges, signal_eval

# ---------------------------------------------------------------------------
# PRE-DECLARED BARS. Changing one of these changes what counts as evidence,
# so each has a reason attached and a commit to blame.
# ---------------------------------------------------------------------------

MIN_SIGNALS = 30
"""Below this, the randomization test has no resolution: with 10 signals the
5th percentile of the random baseline is set by a handful of draws."""

ALPHA = 0.05
"""Significance bar for the side-matched randomization test."""

N_CONFIGS_TESTED = 9
"""How many parameter settings this project has tried per family, used for the
Bonferroni correction (ALPHA / N_CONFIGS_TESTED). This is the honest number
from RESEARCH_LOG.md, not 1 -- testing nine settings and reporting the best
p-value as if one was tested is the most common way a dead strategy survives.
Raise it when more settings are tried; never lower it to clear a gate."""

COST_STRESS = 2.0
"""The edge must survive this multiple of the slippage assumption. A result
that dies at 2bp/side was never an edge, it was a cost estimate."""

RANDOM_DRAWS = 1000
"""Draws in the randomization baseline. 1000 puts the resolution of the
p-value at 0.001, comfortably below ALPHA / N_CONFIGS_TESTED."""


@dataclass
class Gate:
    """One test, its pre-declared bar, and what the data did against it."""
    name: str
    rule: str                 # the bar, in words, as declared above
    observed: str             # what the data gave
    passed: bool
    blocking: bool = True     # a failed blocking gate kills the candidate
    detail: str = ""

    def line(self) -> str:
        mark = "PASS" if self.passed else ("FAIL" if self.blocking else "warn")
        return f"  [{mark}] {self.name:<18} {self.observed:<28} {self.rule}"


@dataclass
class Verdict:
    symbol: str
    strategy: str
    bars: int
    horizon: int
    tp_pct: float
    sl_pct: float
    cost_pct: float
    gates: list[Gate] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def killed_by(self) -> str | None:
        for g in self.gates:
            if g.blocking and not g.passed:
                return g.name
        return None

    @property
    def passed(self) -> bool:
        return self.killed_by is None

    def report(self) -> str:
        head = (f"GAUNTLET  {self.strategy} on {self.symbol}  "
                f"({self.bars} bars, hold {self.horizon}, "
                f"TP {self.tp_pct * 100:.2f}% / SL {self.sl_pct * 100:.2f}%, "
                f"round-trip cost {self.cost_pct:.3f}%)")
        body = "\n".join(g.line() for g in self.gates)
        if self.passed:
            tail = ("VERDICT: SURVIVED every gate. This is not 'profitable' -- it is "
                    "'not yet falsified'. Next step is forward testing on unseen "
                    "data, because every gate above ran on the window supplied.")
        else:
            tail = (f"VERDICT: DEAD -- killed by `{self.killed_by}`. "
                    "Remaining gates are still shown; a candidate can fail several.")
        return f"{head}\n{body}\n{tail}"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        d["killed_by"] = self.killed_by
        return d


def round_trip_cost_pct(price: float = 25_000.0,
                        slip_bps: float = signal_eval.SLIP_BPS) -> float:
    """Round-trip cost as a % of notional, measured the same way the harness
    charges it -- not estimated independently.

    An independent estimate here would be its own bug: the gate would be
    comparing the strategy against a cost the simulator never applied. So this
    settles a FLAT trade through the same `charges.settle` call that
    `signal_eval._outcome_table` uses, and adds the two-sided slippage.
    """
    qty = signal_eval.NOTIONAL / price
    pnl = charges.settle(price, price, qty, segment="futures", apply_tax=False)
    charge_pct = pnl.charges / signal_eval.NOTIONAL * 100.0
    slip_pct = 2.0 * (slip_bps / 10_000.0) * 100.0
    return charge_pct + slip_pct


def break_even_tp_rate(tp_pct: float, sl_pct: float, cost_pct: float) -> float:
    """Fraction of trades that must reach TP for the scheme to break even.

        p* = (SL + cost) / (TP + SL)

    Compare this against **TP rate**, never against hit rate. Hit rate counts
    trades that timed out a few basis points green, so a scheme can show a 42%
    hit rate against a 41% bar and still lose money -- which is exactly what
    GOLD did on 2026-11-18 and why this function exists with this docstring.

    Two-outcome algebra, so it is an approximation whenever time-stops are a
    meaningful share of exits. It is reported as a DIAGNOSTIC gate for that
    reason; the blocking tests are the net return and the random baseline.
    """
    tp, sl, c = tp_pct * 100.0, sl_pct * 100.0, cost_pct
    return (sl + c) / (tp + sl)


def _half(df, first: bool):
    n = len(df)
    return df.iloc[: n // 2] if first else df.iloc[n // 2:]


def run(df, strategy: str, symbol: str = "?",
        horizon: int = 12, tp_pct: float = 0.010, sl_pct: float = 0.006,
        signals: tuple[np.ndarray, np.ndarray] | None = None,
        seed: int = 7) -> Verdict:
    """Put one candidate through every gate and return the verdict.

    `signals` injects a (long, short) boolean pair instead of a catalog lookup,
    which is how the controls in tests/test_gauntlet_controls.py are run.
    """
    cost = round_trip_cost_pct()
    v = Verdict(symbol=symbol, strategy=strategy, bars=len(df), horizon=horizon,
                tp_pct=tp_pct, sl_pct=sl_pct, cost_pct=round(cost, 4))

    def study(d, inv=False, slip=signal_eval.SLIP_BPS, sig=signals):
        # Injected signals are positional per bar, so a sliced frame needs the
        # matching slice of the signal array -- passing the full-length array
        # to a half-length frame is the kind of silent misalignment that would
        # make the split-half gate meaningless.
        if sig is not None and len(d) != len(df):
            off = 0 if d.index[0] == df.index[0] else len(df) - len(d)
            sig = (sig[0][off: off + len(d)], sig[1][off: off + len(d)])
        # Passed as an argument, never by reassigning signal_eval.SLIP_BPS:
        # _outcome_table binds that global as a default argument at import, so
        # monkeypatching it made this gate report the unstressed number.
        return signal_eval.event_study(
            d, strategy, horizon=horizon, tp_pct=tp_pct, sl_pct=sl_pct,
            n_random=RANDOM_DRAWS, seed=seed, invert=inv, signals=sig,
            slip_bps=slip)

    es = study(df)
    v.stats = es.as_dict()

    # ---- Gate 1: enough signals to measure anything --------------------
    v.gates.append(Gate(
        name="sample_size",
        rule=f"n_signals >= {MIN_SIGNALS}",
        observed=f"{es.n_signals} signals ({es.n_long}L/{es.n_short}S)",
        passed=es.n_signals >= MIN_SIGNALS))
    if es.n_signals < MIN_SIGNALS:
        v.gates.append(Gate("remaining_gates", "skipped", "no sample", False,
                            detail="nothing below can be measured on this sample"))
        return v

    # ---- Gate 2: positive after costs ----------------------------------
    v.gates.append(Gate(
        name="net_positive",
        rule="mean net > 0 after India F&O costs",
        observed=f"{es.mean_net_pct:+.4f}% per signal",
        passed=es.mean_net_pct > 0))

    # ---- Gate 3: beats side-matched random entry -----------------------
    v.gates.append(Gate(
        name="beats_random",
        rule=f"p <= {ALPHA}",
        observed=f"p = {es.p_value:.4f}  (random {es.random_mean_pct:+.4f}%)",
        passed=es.p_value <= ALPHA and es.mean_net_pct > 0))

    # ---- Gate 4: survives the multiple-comparisons correction ----------
    bonf = ALPHA / N_CONFIGS_TESTED
    v.gates.append(Gate(
        name="bonferroni",
        rule=f"p <= {bonf:.4f}  ({ALPHA}/{N_CONFIGS_TESTED} configs tried)",
        observed=f"p = {es.p_value:.4f}",
        passed=es.p_value <= bonf and es.mean_net_pct > 0))

    # ---- Gate 5: the inverse must NOT also beat random -----------------
    # If both the signal and its mirror image beat the baseline, the result is
    # being produced by the TP/SL geometry rather than by the signal, and the
    # "edge" would survive having its information destroyed.
    inv = study(df, inv=True)
    both_win = (es.p_value <= ALPHA and inv.p_value <= ALPHA
                and es.mean_net_pct > 0 and inv.mean_net_pct > 0)
    v.gates.append(Gate(
        name="inverse_fails",
        rule="inverted signal must not also beat random",
        observed=f"inverse p = {inv.p_value:.4f}, {inv.mean_net_pct:+.4f}%",
        passed=not both_win,
        detail=("both directions beat the baseline -- the exit geometry is "
                "generating this, not the signal" if both_win else "")))

    # ---- Gate 6: holds in both halves of the window --------------------
    # LIMITATION, stated because it bit this project: this splits whatever
    # window was supplied. It detects a result driven by one lucky month
    # inside the sample; it CANNOT detect a sample that is one lucky regime.
    # Only out-of-sample data answers that, which is what Gate 8 points at.
    a, b = study(_half(df, True)), study(_half(df, False))
    halves_ok = a.mean_net_pct > 0 and b.mean_net_pct > 0
    v.gates.append(Gate(
        name="split_half",
        rule="both halves of the window positive",
        observed=f"{a.mean_net_pct:+.4f}% / {b.mean_net_pct:+.4f}%",
        passed=halves_ok,
        detail="splits the SUPPLIED window; cannot detect a lucky regime"))

    # ---- Gate 6b: the RECENT half must stand on its own ----------------
    # split_half above tests the SIGN in each half, and a decaying effect
    # passes it comfortably. On 2026-12-10 that is exactly how MIDCPNIFTY
    # momentum and donchian cleared a 200-cell Bonferroni: both were carried
    # by the first 12 months (p = 0.0001 and 0.0000) and neither was
    # significant in the second (p = 0.093 and 0.267), yet both halves were
    # positive so the gate passed.
    #
    # An effect that has decayed to noise in the most recent year is not
    # deployable whatever it did earlier, because the next bar is adjacent to
    # the RECENT half, not the old one. Halving the sample costs power, so
    # this bar is genuinely harder than the full-sample one -- that is the
    # intended trade: a real, persistent edge with a usable sample clears it,
    # and a decaying one does not.
    v.gates.append(Gate(
        name="recent_half",
        rule=f"most recent half beats random on its own, p <= {ALPHA}",
        observed=f"p = {b.p_value:.4f}, {b.mean_net_pct:+.4f}%",
        passed=b.p_value <= ALPHA and b.mean_net_pct > 0,
        detail="halved sample, so halved power -- deliberately strict"))

    # ---- Gate 7: survives doubled costs --------------------------------
    stressed = study(df, slip=signal_eval.SLIP_BPS * COST_STRESS)
    v.gates.append(Gate(
        name=f"cost_x{COST_STRESS:g}",
        rule=f"still positive at {COST_STRESS:g}x slippage",
        observed=f"{stressed.mean_net_pct:+.4f}% per signal",
        passed=stressed.mean_net_pct > 0))

    # ---- Gate 8 (diagnostic): distance from feasibility ----------------
    need = break_even_tp_rate(tp_pct, sl_pct, cost)
    v.gates.append(Gate(
        name="break_even_gap",
        rule=f"TP rate >= {need * 100:.2f}% required by the TP/SL/cost geometry",
        observed=f"TP rate {es.tp_rate:.2f}%  (hit rate {es.hit_rate:.2f}%)",
        passed=es.tp_rate >= need * 100,
        blocking=False,
        detail="two-outcome approximation; TIME exits make it indicative only"))

    return v


def run_symbol(symbol: str, strategy: str, period: str = "2y",
               interval: str = "1h", **kw) -> Verdict:
    """Fetch history and run the gauntlet. Raises if history is unavailable."""
    from . import backtest
    df = backtest.fetch_history(symbol, period, interval, min_bars=200)
    if df is None or len(df) < 200:
        raise RuntimeError(
            f"no usable history for {symbol} ({period}/{interval}) -- "
            "the gauntlet refuses to report a verdict on a short sample")
    return run(df, strategy, symbol=symbol, **kw)


def _main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m app.gauntlet",
        description="Run one strategy through every falsification gate.")
    ap.add_argument("symbol", nargs="?")
    ap.add_argument("strategy", nargs="?")
    ap.add_argument("--sweep", action="store_true",
                    help="run the whole catalog across every venue and write RESULTS.md")
    ap.add_argument("--out", default="../RESULTS.md")
    ap.add_argument("--render", action="store_true",
                    help="rebuild the markdown from the saved RESULTS.json, no fetching")
    ap.add_argument("--period", default="2y")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--tp", type=float, default=1.0, help="take-profit %%")
    ap.add_argument("--sl", type=float, default=0.6, help="stop-loss %%")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.render:
        with open(a.out.rsplit(".", 1)[0] + ".json", encoding="utf-8") as fh:
            saved = json.load(fh)
        md = results_markdown(saved["rows"], saved["period"], saved["interval"],
                              saved["horizon"], saved["tp_pct"], saved["sl_pct"])
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"re-rendered {a.out} from saved rows")
        return 0

    if a.sweep:
        def tick(venue, sym, strat, outcome):
            print(f"  {venue:<13} {sym:<11} {strat:<16} {outcome}", flush=True)
        print(f"sweep: {len(CATALOG)} strategies x "
              f"{sum(len(v) for v in VENUES.values())} symbols\n", flush=True)
        rows = sweep(period=a.period, interval=a.interval, horizon=a.horizon,
                     tp_pct=a.tp / 100.0, sl_pct=a.sl / 100.0, progress=tick)
        md = results_markdown(rows, a.period, a.interval, a.horizon,
                              a.tp / 100.0, a.sl / 100.0)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(md)
        # Sidecar, so the markdown can be regenerated without hitting the data
        # source again -- re-fetching 25 symbols to reword a caveat is how you
        # get rate-limited into a half-empty table.
        with open(a.out.rsplit(".", 1)[0] + ".json", "w", encoding="utf-8") as fh:
            json.dump({"period": a.period, "interval": a.interval,
                       "horizon": a.horizon, "tp_pct": a.tp / 100.0,
                       "sl_pct": a.sl / 100.0, "rows": rows}, fh, indent=1)
        ok = [r for r in rows if not r.get("error")]
        print(f"\nwrote {a.out}: {sum(1 for r in ok if r['passed'])} of "
              f"{len(ok)} pairs survived")
        return 0

    if not a.symbol or not a.strategy:
        ap.error("give SYMBOL and STRATEGY, or use --sweep")

    v = run_symbol(a.symbol, a.strategy, period=a.period, interval=a.interval,
                   horizon=a.horizon, tp_pct=a.tp / 100.0, sl_pct=a.sl / 100.0)
    print(json.dumps(v.as_dict(), indent=2) if a.json else v.report())
    # Exit 1 when the candidate is dead, so CI can gate on it.
    return 0 if v.passed else 1



# ---------------------------------------------------------------------------
# Sweep: the whole catalog across every venue, in one reproducible table.
# ---------------------------------------------------------------------------

CATALOG = ["momentum", "scalp_momentum", "ema_crossover", "donchian",
           "supertrend", "rsi", "candlestick", "ut_score"]

VENUES: dict[str, list[str]] = {
    "India (NSE)":  ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"],
    "US":           ["SPY", "QQQ", "AAPL", "NVDA", "TSLA"],
    "Europe":       ["DAX", "FTSE", "CAC"],
    "Asia":         ["NIKKEI", "HSI", "KOSPI", "ASX", "STI"],
    "Commodities":  ["GOLD", "CRUDE", "SILVER"],
    "Crypto":       ["BTC", "ETH", "SOL", "XRP", "DOGE"],
}


def sweep(period: str = "2y", interval: str = "1h",
          venues: dict[str, list[str]] | None = None,
          strategies: list[str] | None = None,
          horizon: int = 12, tp_pct: float = 0.010, sl_pct: float = 0.006,
          progress=None) -> list[dict]:
    """Run every (symbol, strategy) pair and return one row each.

    History is fetched once per symbol, because the fetch is the expensive
    part -- the gauntlet itself is about a second. Symbols whose history
    cannot be fetched are returned as rows with an `error`, never dropped:
    a sweep that silently skips what it could not load reports a cleaner
    result than it earned.
    """
    from . import backtest
    venues = venues or VENUES
    strategies = strategies or CATALOG
    rows: list[dict] = []

    for venue, symbols in venues.items():
        for sym in symbols:
            try:
                df = backtest.fetch_history(sym, period, interval, min_bars=200)
            except Exception as e:                       # noqa: BLE001
                df, err = None, f"{type(e).__name__}: {e}"
            else:
                err = None if (df is not None and len(df) >= 200) else "insufficient history"
            if err:
                rows.append({"venue": venue, "symbol": sym, "strategy": "-",
                             "error": err})
                if progress:
                    progress(venue, sym, "-", err)
                continue

            for strat in strategies:
                try:
                    v = run(df, strat, symbol=sym, horizon=horizon,
                            tp_pct=tp_pct, sl_pct=sl_pct)
                    rows.append({
                        "venue": venue, "symbol": sym, "strategy": strat,
                        "bars": v.bars,
                        "signals": v.stats.get("n_signals", 0),
                        "net_pct": v.stats.get("mean_net_pct", 0.0),
                        "p_value": v.stats.get("p_value", 1.0),
                        "tp_rate": v.stats.get("tp_rate", 0.0),
                        "passed": v.passed,
                        "killed_by": v.killed_by,
                        "error": None})
                except Exception as e:                   # noqa: BLE001
                    rows.append({"venue": venue, "symbol": sym,
                                 "strategy": strat,
                                 "error": f"{type(e).__name__}: {e}"})
                if progress:
                    r = rows[-1]
                    progress(venue, sym, strat,
                             r.get("error") or
                             ("SURVIVED" if r.get("passed") else f"dead: {r.get('killed_by')}"))
    return rows


def results_markdown(rows: list[dict], period: str, interval: str,
                     horizon: int, tp_pct: float, sl_pct: float) -> str:
    """Render a sweep as RESULTS.md, including what the sweep costs itself."""
    import datetime as _dt
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True,
                             timeout=10).stdout.strip() or "unknown"
    except Exception:                                    # noqa: BLE001
        sha = "unknown"

    ok = [r for r in rows if not r.get("error")]
    bad = [r for r in rows if r.get("error")]
    survived = [r for r in ok if r["passed"]]
    n = len(ok)
    # A sweep of n independent tests at ALPHA is expected to throw up
    # ALPHA * n apparent winners from noise alone. Stating that number next
    # to the survivor count is the difference between a results table and a
    # data-mining exercise presented as one.
    expected_false = ALPHA * n
    sweep_bonf = ALPHA / max(n, 1)

    out = [
        "# Results",
        "",
        "Generated by `python -m app.gauntlet --sweep`. Regenerate it rather",
        "than editing it; every number below comes from that one command.",
        "",
        f"- commit `{sha}`",
        f"- generated {_dt.datetime.now(_dt.timezone.utc):%Y-%m-%d %H:%M} UTC",
        f"- {period} of {interval} bars, hold {horizon} bars, "
        f"TP {tp_pct * 100:.2f}% / SL {sl_pct * 100:.2f}%",
        f"- round-trip cost {round_trip_cost_pct():.3f}% of notional "
        "(India F&O rate card + 1bp/side slippage)",
        "- data: yfinance, delayed; **paper only, no order was ever placed**",
        "",
        "## Summary",
        "",
        f"**{len(survived)} of {n} (symbol, strategy) pairs survived the gauntlet.**",
        "",
    ]

    if n:
        out += [
            "The honest reading of that number has to account for the sweep",
            "itself. Running {n} tests at alpha = {a} is expected to produce".format(n=n, a=ALPHA),
            f"**~{expected_false:.1f} apparent winners from noise alone**, so a",
            "survivor count at or below that is not evidence of anything. A",
            f"result that is meant to survive this sweep needs p <= {sweep_bonf:.5f}",
            f"({ALPHA}/{n}), not the per-family {ALPHA}/{N_CONFIGS_TESTED} = "
            f"{ALPHA / N_CONFIGS_TESTED:.4f} used inside a single run.",
            "",
        ]
        best = sorted(ok, key=lambda r: r["p_value"])[:5]
        out += ["Lowest p-values in the sweep, for reference:", "",
                "| Symbol | Strategy | Net/signal | p | Clears sweep-wide bar? |",
                "|---|---|---:|---:|---|"]
        for r in best:
            out.append(f"| {r['symbol']} | `{r['strategy']}` | {r['net_pct']:+.4f}% "
                       f"| {r['p_value']:.4f} | "
                       f"{'yes' if r['p_value'] <= sweep_bonf else 'no'} |")
        out.append("")

    for venue in {r["venue"] for r in rows}:
        vr = [r for r in rows if r["venue"] == venue]
        out += [f"## {venue}", "",
                "| Symbol | Strategy | Signals | Net/signal | p | TP rate | Verdict |",
                "|---|---|---:|---:|---:|---:|---|"]
        for r in vr:
            if r.get("error"):
                out.append(f"| {r['symbol']} | {r['strategy']} | — | — | — | — | "
                           f"not run — {r['error']} |")
                continue
            verdict = "**SURVIVED**" if r["passed"] else f"dead — `{r['killed_by']}`"
            out.append(
                f"| {r['symbol']} | `{r['strategy']}` | {r['signals']} | "
                f"{r['net_pct']:+.4f}% | {r['p_value']:.4f} | {r['tp_rate']:.2f}% | "
                f"{verdict} |")
        out.append("")

    if bad:
        out += [f"{len(bad)} cell(s) could not be run and are listed above as "
                "`not run`. They are kept in the table so the denominator "
                "stays honest.", ""]

    out += [
        "## What this sweep cannot tell you",
        "",
        "Stated here because each of these would otherwise let a reader take",
        "the table for more than it is.",
        "",
        f"1. **The p-value cannot resolve below {1 / (RANDOM_DRAWS + 1):.5f}** "
        f"({RANDOM_DRAWS} randomization draws), which is *above* the sweep-wide",
        f"   bar of {sweep_bonf:.5f}. No cell in this table can clear that bar even in",
        "   principle. Candidates have to be re-run with far more draws before",
        "   their p-value means anything at this scale.",
        "",
        "2. **The cost model is the India F&O rate card, applied to every venue.**",
        "   It is correct for NSE instruments and wrong everywhere else. A KOSPI",
        "   or ASX cell is measured against a toll it would never actually pay,",
        "   so survivors outside India are not comparable to survivors inside it.",
        "",
        "3. **The Bonferroni correction assumes 200 independent tests.** Eight",
        "   strategies on one symbol share the same bars and are strongly",
        f"   correlated, so the true bar sits somewhere between {ALPHA}/8 and",
        f"   {ALPHA}/200. The honest reading is that it is not known precisely.",
        "",
        "4. **This window is the entire sample.** The data source caps hourly",
        "   history at 730 days, so there is no earlier hourly data to hold out.",
        "   Every gate here is in-sample; none of them is a forward test.",
        "",
        "5. **Several symbols are indices, not directly tradeable instruments.**",
        "   Where no liquid future exists at this granularity, a result is not",
        "   reachable even if it were real.",
        "",
    ]
    return "\n".join(out)

if __name__ == "__main__":
    raise SystemExit(_main())
