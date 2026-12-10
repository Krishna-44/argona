"""India F&O charge + tax model — the layer that turns a gross move into net.

These tests assert the *structure* of the rate card (which leg applies to which
side, how GST compounds, how tax treats losses) against the module's own
constants, so they stay correct when rates are re-dialled via env vars. One
test pins the default rates themselves and skips if the env overrides them.
"""
from __future__ import annotations

import os

import pytest

from app import charges

ENTRY, EXIT, QTY = 100.0, 110.0, 65.0          # one NIFTY lot, +10 premium move
BUY_TURN = ENTRY * QTY
SELL_TURN = EXIT * QTY

_ENV_KEYS = ("ARGONA_BROKERAGE", "ARGONA_STT", "ARGONA_EXCH_TXN", "ARGONA_SEBI",
             "ARGONA_STAMP", "ARGONA_GST", "ARGONA_TAX_RATE")


def _breakdown(segment: str = "options"):
    return charges.round_trip_charges(ENTRY, EXIT, QTY, segment)


# --- which leg hits which side -------------------------------------------------

def test_brokerage_is_flat_and_charged_on_both_orders():
    assert _breakdown().brokerage == pytest.approx(charges.BROKERAGE_PER_ORDER * 2)


def test_stt_applies_to_the_sell_side_only():
    assert _breakdown().stt == pytest.approx(charges.STT_SELL * SELL_TURN)
    assert charges.round_trip_charges(ENTRY, 0.0, QTY).stt == pytest.approx(0.0)


def test_stamp_duty_applies_to_the_buy_side_only():
    assert _breakdown().stamp == pytest.approx(charges.STAMP_BUY * BUY_TURN)
    assert charges.round_trip_charges(0.0, EXIT, QTY).stamp == pytest.approx(0.0)


def test_exchange_and_sebi_apply_to_both_sides():
    b = _breakdown()
    both = BUY_TURN + SELL_TURN
    assert b.exchange == pytest.approx(charges.EXCH_TXN * both)
    assert b.sebi == pytest.approx(charges.SEBI * both)


def test_gst_compounds_on_brokerage_exchange_and_sebi_only():
    b = _breakdown()
    assert b.gst == pytest.approx(charges.GST * (b.brokerage + b.exchange + b.sebi))
    assert b.gst < charges.GST * b.total       # i.e. not levied on STT or stamp


def test_total_is_the_sum_of_its_parts():
    b = _breakdown()
    assert b.total == pytest.approx(
        b.brokerage + b.stt + b.exchange + b.sebi + b.stamp + b.gst)


def test_futures_segment_uses_the_futures_rate_card():
    opt, fut = _breakdown("options"), _breakdown("futures")
    assert fut.stt == pytest.approx(charges.FUT_STT_SELL * SELL_TURN)
    assert fut.stt < opt.stt
    assert fut.total < opt.total


def test_negative_premiums_cannot_create_negative_turnover():
    b = charges.round_trip_charges(-50.0, -10.0, QTY)
    assert b.stt >= 0.0 and b.stamp >= 0.0 and b.total >= 0.0


# --- tax -----------------------------------------------------------------------

def test_losses_are_never_taxed():
    assert charges.tax_on_gain(-1000.0) == 0.0
    assert charges.tax_on_portfolio(-1000.0) == 0.0


def test_gains_are_taxed_at_the_configured_rate():
    assert charges.tax_on_gain(1000.0) == pytest.approx(charges.TAX_RATE * 1000.0)
    assert charges.tax_on_portfolio(1000.0) == pytest.approx(charges.TAX_RATE * 1000.0)


def test_per_trade_tax_overstates_drag_versus_portfolio_tax():
    """charges.py warns about this in prose; this locks the warning in.

    A winner and an equal-and-opposite loser net to a loss once charges are
    paid, so the correct portfolio treatment owes nothing — but the per-trade
    form still bills the winner. Any reporting path that aggregates trades
    must use tax_on_portfolio.
    """
    win = charges.settle(100.0, 120.0, QTY)
    loss = charges.settle(120.0, 100.0, QTY)
    net_pre_tax = (win.gross - win.charges) + (loss.gross - loss.charges)
    assert win.tax + loss.tax > 0
    assert net_pre_tax < 0
    assert charges.tax_on_portfolio(net_pre_tax) == 0.0


# --- settlement ----------------------------------------------------------------

def test_settle_nets_gross_minus_charges_minus_tax():
    p = charges.settle(ENTRY, EXIT, QTY)
    assert p.gross == pytest.approx((EXIT - ENTRY) * QTY)
    assert p.net == pytest.approx(p.gross - p.charges - p.tax)
    assert p.net < p.gross


def test_settle_without_tax_returns_pre_tax_figures():
    p = charges.settle(ENTRY, EXIT, QTY, apply_tax=False)
    assert p.tax == 0.0
    assert p.net == pytest.approx(p.gross - p.charges)


def test_a_losing_round_trip_still_pays_charges():
    p = charges.settle(110.0, 100.0, QTY)
    assert p.gross < 0 and p.charges > 0 and p.tax == 0.0
    assert p.net == pytest.approx(p.gross - p.charges)
    assert p.net < p.gross        # charges deepen the loss


def test_a_tiny_winner_can_net_negative_after_charges():
    """The scalper's real hurdle: +0.10 of premium does not clear flat brokerage."""
    p = charges.settle(100.0, 100.10, QTY)
    assert p.gross > 0
    assert p.net < 0


# --- config --------------------------------------------------------------------

@pytest.mark.skipif(any(k in os.environ for k in _ENV_KEYS),
                    reason="rate card overridden via ARGONA_* env vars")
def test_default_rate_card_matches_the_nse_options_card():
    assert charges.BROKERAGE_PER_ORDER == 20.0
    assert charges.GST == 0.18
    assert charges.TAX_RATE == 0.30
    assert charges.STT_SELL == 0.001
    assert charges.STAMP_BUY == 0.00003


def test_config_reports_rates_as_percentages_in_inr():
    c = charges.config()
    assert c["brokerage_per_order"] == charges.BROKERAGE_PER_ORDER
    assert c["tax_rate_pct"] == pytest.approx(charges.TAX_RATE * 100)
    assert "INR" in c["regime"]
