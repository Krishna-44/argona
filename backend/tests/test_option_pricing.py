"""Black-Scholes pricing, greeks, and the NSE contract conventions."""
from __future__ import annotations

import math

import pytest

from app import option_pricing as op

S, K, T, SIG = 22500.0, 22500.0, 7 / 365, 0.15      # ATM NIFTY, one week out


# --- pricing -------------------------------------------------------------------

def test_atm_call_and_put_are_both_priced_positive():
    assert op.bs(S, K, T, SIG, "call").price > 0
    assert op.bs(S, K, T, SIG, "put").price > 0


def test_put_call_parity_holds():
    c = op.bs(S, K, T, SIG, "call").price
    p = op.bs(S, K, T, SIG, "put").price
    assert c - p == pytest.approx(S - K * math.exp(-op.RISK_FREE * T), rel=1e-6)


def test_ce_and_pe_aliases_match_call_and_put():
    assert op.bs(S, K, T, SIG, "ce").price == pytest.approx(op.bs(S, K, T, SIG, "call").price)
    assert op.bs(S, K, T, SIG, "pe").price == pytest.approx(op.bs(S, K, T, SIG, "put").price)


def test_a_higher_strike_call_is_cheaper():
    assert op.bs(S, K + 200, T, SIG, "call").price < op.bs(S, K, T, SIG, "call").price


def test_more_time_and_more_vol_both_cost_more():
    base = op.bs(S, K, T, SIG, "call").price
    assert op.bs(S, K, T * 4, SIG, "call").price > base
    assert op.bs(S, K, T, SIG * 2, "call").price > base


# --- greeks --------------------------------------------------------------------

def test_call_delta_sits_in_the_unit_interval():
    assert 0.0 < op.bs(S, K, T, SIG, "call").delta < 1.0


def test_put_delta_is_negative():
    assert -1.0 < op.bs(S, K, T, SIG, "put").delta < 0.0


def test_gamma_and_vega_are_positive_for_a_long_option():
    g = op.bs(S, K, T, SIG, "call")
    assert g.gamma > 0 and g.vega > 0


def test_theta_is_negative_and_quoted_per_day():
    g = op.bs(S, K, T, SIG, "call")
    assert g.theta < 0
    assert abs(g.theta) < g.price          # a day of decay is a fraction of premium


def test_deep_itm_call_tracks_the_underlying():
    assert op.bs(30000.0, 22500.0, T, SIG, "call").delta == pytest.approx(1.0, abs=1e-3)


# --- degenerate inputs collapse to intrinsic -----------------------------------

def test_at_expiry_price_is_intrinsic_value():
    assert op.bs(23000.0, 22500.0, 0.0, SIG, "call").price == pytest.approx(500.0)
    assert op.bs(22000.0, 22500.0, 0.0, SIG, "put").price == pytest.approx(500.0)
    assert op.bs(22000.0, 22500.0, 0.0, SIG, "call").price == pytest.approx(0.0)


def test_zero_vol_price_is_intrinsic_value():
    assert op.bs(23000.0, 22500.0, T, 0.0, "call").price == pytest.approx(500.0)


def test_price_is_never_negative():
    assert op.bs(1.0, 99999.0, T, SIG, "call").price >= 0.0


# --- NSE conventions -----------------------------------------------------------

def test_snap_strike_rounds_to_the_exchange_step():
    assert op.snap_strike(22537.0, "NIFTY") == 22550.0
    assert op.snap_strike(22524.0, "NIFTY") == 22500.0
    assert op.snap_strike(48260.0, "BANKNIFTY") == 48300.0


def test_snap_strike_offset_moves_in_whole_steps():
    atm = op.snap_strike(22537.0, "NIFTY")
    step = op.STRIKE_STEP["NIFTY"]
    assert op.snap_strike(22537.0, "NIFTY", 2) == atm + 2 * step
    assert op.snap_strike(22537.0, "NIFTY", -1) == atm - step


def test_lot_sizes_are_the_nse_contract_sizes():
    assert op.lot_size("NIFTY") == 65
    assert op.lot_size("BANKNIFTY") == 30
    assert op.lot_size("nifty") == 65
    assert op.lot_size("NOT_AN_INDEX") == 1      # safe fallback, never zero


# --- implied vol proxy ---------------------------------------------------------

def test_iv_estimate_prices_above_realized_vol():
    assert op.iv_estimate(0.12, 30) > 0.12


def test_iv_estimate_adds_premium_as_expiry_nears():
    assert op.iv_estimate(0.12, 1) > op.iv_estimate(0.12, 5) > op.iv_estimate(0.12, 30)


def test_iv_estimate_is_capped_and_floored():
    assert op.iv_estimate(5.0, 1) <= 2.5
    assert op.iv_estimate(0.0, 30) > 0.0
