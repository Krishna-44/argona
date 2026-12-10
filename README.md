# Argona

A paper-trading research desk for Indian F&O and world markets, built to answer
one question honestly: **does this strategy actually have an edge?**

So far, across 38+ strategies, 6 venues and 23 instruments, the answer has been
**no** — every time. This repository is the harness that produced that answer
and the log that records it.

> **Paper only.** Argona never sends an order to a broker. There is no
> order-placing code path, and the MCP server deliberately exposes no order
> tool. Market data in, simulated fills out.

---

## Why a negative result is the point

Most retail trading projects start from a strategy and look for evidence that
it works. That ordering is what loses money: with enough parameters, enough
instruments and enough date ranges, something always looks profitable.

Argona is built the other way round. A signal has to survive a gauntlet before
it is allowed to trade:

| Test | What it catches |
|---|---|
| **Side-matched random baseline** | A strategy that is just long a rising market. The baseline draws random entries with the *same long/short mix*, so beating "random" means beating the drift too. |
| **Permutation p-value** | Effects that are the right sign but inside the noise. |
| **Split-half replication** | Fits to one half of history. Run on the first half, tested unchanged on the second. |
| **Bonferroni correction** | The multiple-comparisons trap. Search 48 geometries, find 5 positive, and that is what noise looks like — not a discovery. |
| **Buy-and-hold comparison** | Strategies that underperform doing nothing. |
| **Exact geometry map** | Whether the *exit structure alone* is profitable before any signal is applied. |
| **Break-even arithmetic** | `p = (SL + cost) / (TP + SL)`. A geometry that needs a 68% win rate is rejected before it burns a backtest. |

Nothing is armed on a backtest alone, and no test is loosened to let a
candidate through.

### What that produced

```
Geometry map, crypto, 1h bars, every bar, both sides, no signal:
  BTC   0 of 48 (TP/SL, horizon) cells profitable
  ETH   0 of 48
  range -0.033% to -0.085% per trade

The execution structure costs ~0.05% per round trip whatever the geometry.
A signal must find MORE than that before it breaks even. None has.
```

```
Momentum scalp (TP 1.0% / SL 0.6%), 11 instruments, 6 months of 1h bars:
  break-even win rate  40.6%
  best observed TP rate 35.5% (SOL)    worst 19.5% (GOLD)
  0 of 11 pass, uncorrected
  5 of 11 significantly WORSE than a random entry
```

---

## Is the harness itself trustworthy?

This is the question that decides whether anything above counts. A validator
that has only ever returned FAIL is indistinguishable from one that is simply
broken, so the gauntlet is pointed at three signals whose verdict is known
*before* the run. They are ordinary tests —
[`backend/tests/test_gauntlet_controls.py`](backend/tests/test_gauntlet_controls.py),
run on every commit.

| Control | Must | Measured |
|---|---|---|
| **Coin flip** — signals drawn from a PRNG, no relation to price | die | dead, `p = 0.81`, −0.0997% per signal |
| **Peek** — reads the close 12 bars ahead | **survive** | survived all 8 gates, `p = 0.0010`, +0.5046% per signal |
| **Always long**, in a synthetic bull market | die *although profitable* | dead, `p = 0.4895` — it earned **+0.1404%** per signal while the side-matched baseline earned **+0.1406%** |

The third row is the whole argument. Plain long exposure in a market that rose
is profitable, replicates in both halves of the sample, and survives doubled
costs — and it is still not an edge, because darts thrown with the same
long/short mix did fractionally better. Any harness that passes that row is
scoring **exposure as skill**, and every positive result it has ever produced
would be void. That is the failure mode this project is built to avoid, and it
is checked mechanically rather than asserted.

The controls have already earned their keep: they caught a bug *in the gauntlet
itself*. The cost-stress gate tried to double slippage by reassigning a module
global, but `_outcome_table` binds it as a **default argument** at import time,
so the gate silently re-reported the unstressed number and looked like it was
passing. The only visible symptom was that 1x and 2x cost printed identical
figures for the controls. It now travels as an explicit argument, with
`test_cost_stress_gate_is_not_inert` pinning it.

---

## One command

```bash
cd backend && ./.venv/bin/python -m app.gauntlet NIFTY momentum
```

```
GAUNTLET  momentum on NIFTY  (3447 bars, hold 12, TP 1.00% / SL 0.60%, round-trip cost 0.056%)
  [PASS] sample_size        1940 signals (955L/985S)     n_signals >= 30
  [FAIL] net_positive       -0.0155% per signal          mean net > 0 after India F&O costs
  [FAIL] beats_random       p = 0.3497  (random -0.0218%) p <= 0.05
  [FAIL] bonferroni         p = 0.3497                   p <= 0.0056  (0.05/9 configs tried)
  [PASS] inverse_fails      inverse p = 0.7692, -0.0337% inverted signal must not also beat random
  [FAIL] split_half         -0.0051% / -0.0249%          both halves of the window positive
  [FAIL] cost_x2            -0.0349% per signal          still positive at 2x slippage
  [warn] break_even_gap     TP rate 24.95%  (hit rate 43.56%) TP rate >= 41.00% required
VERDICT: DEAD -- killed by `net_positive`.
```

Every threshold is a module constant in
[`backend/app/gauntlet.py`](backend/app/gauntlet.py), declared before any data
is loaded. The process exits `1` on a dead candidate, so CI can gate on it.

That `break_even_gap` line is a worked example of the error it exists to
prevent. Hit rate is **43.56%**, comfortably above the 41.00% the geometry
requires — and the strategy still loses money, because the number that has to
clear the bar is the **TP rate** of 24.95%. Hit rate counts trades that timed
out a few basis points green. Comparing the wrong one made GOLD look feasible
for a day in November.

### The catalog, same command each

NSE Nifty, 2 years of hourly bars, TP 1.0% / SL 0.6%, 12-bar hold:

| Strategy | Signals | Net / signal | p | TP rate | Verdict |
|---|---:|---:|---:|---:|---|
| `momentum` | 1940 | −0.0155% | 0.349 | 24.95% | dead — `net_positive` |
| `scalp_momentum` | 1918 | **+0.0094%** | **0.020** | 27.37% | dead — `bonferroni` |
| `ema_crossover` | 141 | +0.0106% | 0.287 | 26.95% | dead — `beats_random` |
| `donchian` | 512 | −0.0220% | 0.467 | 25.39% | dead — `net_positive` |
| `supertrend` | 60 | +0.0386% | 0.253 | 26.67% | dead — `beats_random` |
| `rsi` | 1266 | −0.0643% | 0.991 | 19.67% | dead — `net_positive` |
| `candlestick` | 1492 | −0.0036% | 0.149 | 25.13% | dead — `net_positive` |

`scalp_momentum` is the one to read. It is positive, and `p = 0.020` clears the
conventional 0.05 — so reported on its own it is "significant at the 5% level".
It dies on the correction for having tried nine parameter settings
(`0.05 / 9 = 0.0056`). This is not a hypothetical: `scalp_momentum` is the
strategy the live paper desk was actually trading, and the ledger below agrees
with the correction rather than with the uncorrected p-value.

### The live ledger agrees

```
36 closed paper trades      11 wins      30.6% win rate
realised net   -Rs 67,731   on a Rs 5,00,000 book   (-13.5%)
```

No strategy on the desk has cleared its break-even win rate. The ledger is kept
because a harness that reports a different answer from live execution is wrong
somewhere, and so far it has not been.

### Four bugs only live money found

Backtests ran clean on all four; every one needed real clock time to appear.

| Bug | Why a backtest could not see it |
|---|---|
| NSE session gate treated `15:30:00–15:30:59` as open | the gate takes `datetime.now()`; replayed bars never ask |
| Volatility agent permanently silent | it read a `realised_vol` key the feature builder never emitted — a dict lookup that defaulted instead of raising |
| Per-strategy concurrency cap not enforced | needed overlapping live signals; the sequential backtest only ever holds one position |
| Pair legs could be stopped out individually | leaves a naked directional bet — the one thing a pair exists to prevent |

The pair fix was confirmed on 2026-12-10: ids 36 and 37 both exited together on
the time stop, net −Rs 20,049 for the pair.

Full working notes, including the mistakes and the corrections, are in
[`RESEARCH_LOG.md`](RESEARCH_LOG.md).

---

## What it runs on

| Venue | Instruments | IST hours |
|---|---|---|
| Asia | Nikkei, Hang Seng, KOSPI, ASX 200, Straits Times | 04:30 – 14:30 |
| India (NSE) | Nifty, Bank Nifty, Fin Nifty | 09:15 – 15:30 |
| Europe | DAX, FTSE, CAC | 13:30 – 22:00 |
| US | SPY, QQQ, NVDA, TSLA | 20:00 – 02:30 |
| Commodities | Gold, Crude, Silver (Globex) | ~23h |
| Crypto | BTC, ETH, SOL, XRP, DOGE | 24/7 |

Every venue keeps its own exchange timezone, its own session gate and its own
lunch break. All prices are converted to INR on the way in, each currency pair
checked against a plausibility band — a bad FX print silently rescales a whole
venue otherwise.

Settlement runs the real **India F&O charge model** (STT, brokerage, exchange
txn, GST, SEBI, stamp) plus 30% tax on cumulative net gains, so losses offset
gains rather than each winner being taxed in isolation. The ledger shows
net-of-tax, never gross.

---

## Architecture

```
FastAPI :4110  ──  engine loop (~18s)  ──  SQLite
    │                   │
    │                   ├── strategy registry (pluggable)
    │                   ├── 7-agent committee (gatekeepers can veto;
    │                   │   predictors vote but carry zero weight until
    │                   │   20 scored votes each)
    │                   ├── online model + sparse autoencoder
    │                   └── two-leg pair book (z-score)
    │
Next.js :3110  ──  dashboard, 1s KPI push over WebSocket
launchd        ──  supervisor with HTTP health checks, survives reboot
```

**The agent committee splits responsibilities deliberately.** Gatekeepers
(cost, risk, validation) can veto a trade outright. Predictors (trend, pattern,
momentum, volatility) only vote, and their weight is `max(0, hit_rate − 0.5) ×
2 × min(1, n/100)` — which is zero until they have been scored on real
outcomes. An agent cannot influence a trade on the strength of its own opinion.

**A local LLM (Ollama, loopback only) can propose strategies but cannot
decide.** It emits parameter sets as grammar-constrained JSON; break-even
arithmetic is computed in Python, not by the model; every proposal returns
marked `UNTESTED`. On its first nine proposals, zero passed. It also misread
`0.08%` as `8%` and called a 6th-percentile ATR tape "higher than usual
volatility" — which is exactly why it is kept out of the execution path.

---

## Run

```bash
cd backend && python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 4110 --app-dir .
```

```bash
cd web && npm install && npm run dev        # http://localhost:3110
```

Optional, for the proposal generator:

```bash
ollama pull phi3
```

Copy `.env.example` to `.env` for broker market-data credentials. They are
optional — Argona runs on free data without them, and the credentials are for
**reading quotes only**.

Config via env: `ARGONA_INITIAL`, `ARGONA_RISK_PCT`, `ARGONA_CYCLE_SEC`,
`ARGONA_TAX_RATE`, `ARGONA_MAX_OPEN`, `ARGONA_LLM`.

---

## Honest limits

- **No edge has been found.** If you are looking for a profitable strategy to
  run, this repository does not contain one. It contains the apparatus that
  keeps proving there isn't one yet.
- Free data is delayed (US ~15 min). This is research, not low-latency
  execution.
- A handful of live paper trades proves nothing in either direction. The live
  ledger is for testing the execution path, not for evaluating a strategy.
- `index_hold` is **not a strategy**. It is long equity indices and captures
  market beta (~+0.03%/day), and it exists only because every timing signal
  measured here has negative expectancy while churn costs ~0.05% per round
  trip. It is labelled that way in the code. Beta runs both ways: held
  overnight on 2026-11-16 it lost Rs 2,514 as DAX, FTSE and SPY all fell
  together.
- The active strategy is set at runtime and persists in the database, so
  whatever is running is whatever was last selected — the code has no
  meaningful "default" beyond the fallback used when the key is absent.

## Licence

MIT.
