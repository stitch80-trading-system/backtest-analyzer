"""
Stop-strategy selection at load time.

The engine emits all three initial stop prices on every signal bar
(ew_sl_atr_price / ew_sl_swing_price / ew_sl_ribbon_price) alongside the
ew_sl_price that live trading reads. Before this change load_signals read
sl_price and nothing else, so the three could not be compared without three
engine runs. They are post-processable from one dataset.

The loaded dict keeps the key 'sl_price' regardless of which column was read,
so run_single_position and run_multi_position need no change at all.
"""
import pathlib
import pytest

from ema_wave.analyze import load_signals

HEADER = 'open_time,signal,signal_type,close,sl_strategy,sl_pct,sl_price,sl_atr_price,sl_swing_price,sl_ribbon_price\n'
# sl_price and sl_atr_price are deliberately DIFFERENT (95.0 vs 96.0): if they
# were equal, test_defaults_to_sl_price below could not tell "correctly
# defaulted to sl_price" apart from "accidentally read sl_atr_price instead"
# -- both would read 95.0 either way. See that test's own docstring.
ROW = '2024-01-01 00:00:00+00,BUY,EMA21_CONFLUENCE,100.0,ATR_OFFSET,5.0,95.0,96.0,92.5,97.25\n'


@pytest.fixture
def signals_csv(tmp_path):
    p = tmp_path / 'signals.csv'
    p.write_text(HEADER + ROW)
    return str(p)


def test_defaults_to_sl_price(signals_csv):
    """Must read 95.0 (sl_price), not 96.0 (sl_atr_price) -- the fixture ROW
    keeps the two deliberately distinct so this assertion actually
    distinguishes "defaulted to sl_price" from "defaulted to sl_atr_price"
    instead of passing either way."""
    rows = load_signals(signals_csv)
    assert rows[0]['sl_price'] == 95.0


@pytest.mark.parametrize('column,expected', [
    ('sl_price', 95.0),
    ('sl_atr_price', 96.0),
    ('sl_swing_price', 92.5),
    ('sl_ribbon_price', 97.25),
])
def test_each_stop_column_is_selectable(signals_csv, column, expected):
    rows = load_signals(signals_csv, stop_column=column)
    assert rows[0]['sl_price'] == expected, \
        f'{column} should land under the sl_price key so downstream code is unchanged'


def test_unknown_column_is_refused(signals_csv):
    """
    A typo must not silently fall back to sl_price -- that would produce a sweep
    where three 'different' stop strategies are the same numbers.
    """
    with pytest.raises(ValueError, match='sl_nonsense'):
        load_signals(signals_csv, stop_column='sl_nonsense')


def test_missing_column_in_file_is_refused(tmp_path):
    """An export lacking the column must fail loudly, not yield None stops."""
    p = tmp_path / 'old.csv'
    p.write_text('open_time,signal,signal_type,close,sl_strategy,sl_pct,sl_price\n' + ROW.rsplit(',', 3)[0] + '\n')
    with pytest.raises(ValueError, match='sl_swing_price'):
        load_signals(str(p), stop_column='sl_swing_price')
