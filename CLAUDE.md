# Argona F&O

Paper options scalper. Momentum signal -> open ATM option at ask -> TP +15% / SL -10% ->
apply India charges + 30% tax -> net. FastAPI backend + Next.js web. Python 3.11, SQLite.

## Hard rules
- **PAPER-ONLY.** Never place, route, or wire a real broker order. No live-trading path, no
  broker credentials, no order-placement endpoint — not even behind a flag or env var.
- Scalping is not guaranteed profit. Any edge reported in the UI or docs must come from
  measured results, never from assertion.
- The `argona` MCP server is research-only (charts, backtests, option chain, walk-forward).
  It cannot place orders. Keep it that way.
- Pivoted 2026-11-13 from a Polymarket-committee design. Leftover Polymarket references are
  dead; don't build on them.

## Run
Use launch.json via the preview tooling, not raw Bash:
- `argona-api` — uvicorn `app.main:app`, port **4110**
- `argona-web` — Next.js, port **3110**

A single launchd agent, `com.argona.supervisor`, HTTP-health-checks both and restarts them.
Check it before concluding a service is down. (The 5 old `com.aifos.*` + `com.juno.assistant`
agents were retired 2026-11-21 to ~/Library/LaunchAgents.disabled — don't revive them.)

## Verify  <- run this before reporting anything done
    cd backend && ./.venv/bin/python -m pytest     # 40 tests
    cd web && npx tsc --noEmit
    curl -fsS http://127.0.0.1:4110/health         # engine liveness, not just web liveness

`backend/tests/` covers the India charge/tax model, Black-Scholes pricing + greeks, the NSE
strike/lot conventions, and an API smoke pass. Config in `backend/pytest.ini`.

Two tests are deliberate tripwires, not coverage filler:
- `test_no_live_order_route_exists` fails the moment a real order path appears. That is the
  PAPER-ONLY rule made executable. Do not delete it to make a feature pass.
- `test_health_returns_503_once_the_engine_stalls` pins the regression `/health` exists for:
  a hung cycle thread used to report healthy, so the supervisor never restarted it.

## Layout
- `backend/app` — FastAPI; venv at `backend/.venv`; deps in `backend/requirements.txt` (yfinance)
- `backend/mcp_server.py` — the research MCP server
- `web` — dashboard, incl. the "where to trade / not" signal panel
- Markets: US equities via yfinance (SPY/QQQ/AAPL/NVDA/TSLA, market hours only);
  crypto via Deribit (BTC/ETH, 24/7)
- A real model + SAE learn which setups to take

## Autonomy contract

**Do without asking:** read anything here; run the Verify block; edit under `backend/app/` and `web/`; add or fix tests.

**Always ask first:**
- Anything that could become a real order path: broker credentials, order endpoints, live-trading flags. The answer is no, but ask rather than assume a workaround.
- Editing or disabling the `com.argona.supervisor` launchd agent.
- Resetting `state` / the SQLite ledger — it is the measured track record.
