from datetime import datetime, timedelta

from jarvis.clock import IST, FixedClock, SystemClock


def test_fixed_clock_defaults_to_ist_and_advances():
    c = FixedClock(datetime(2026, 11, 15, 10, 0))
    assert c.now().utcoffset() == timedelta(hours=5, minutes=30)
    c.advance(days=1, hours=2)
    assert c.now() == datetime(2026, 11, 16, 12, 0, tzinfo=IST)


def test_system_clock_is_ist():
    assert SystemClock().now().utcoffset() == timedelta(hours=5, minutes=30)
