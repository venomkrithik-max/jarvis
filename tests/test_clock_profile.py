import json
from datetime import datetime, timedelta

import pytest

from jarvis.clock import IST, FixedClock, SystemClock
from jarvis.profile import ProfileError, load_profile, with_derived


def test_fixed_clock_defaults_to_ist_and_advances():
    c = FixedClock(datetime(2026, 11, 15, 10, 0))
    assert c.now().utcoffset() == timedelta(hours=5, minutes=30)
    c.advance(days=1, hours=2)
    assert c.now() == datetime(2026, 11, 16, 12, 0, tzinfo=IST)


def test_system_clock_is_ist():
    assert SystemClock().now().utcoffset() == timedelta(hours=5, minutes=30)


def test_missing_profile_is_none(tmp_path):
    assert load_profile(tmp_path / "profile.json") is None


def test_profile_keeps_only_known_fields(tmp_path):
    p = tmp_path / "profile.json"
    p.write_text(json.dumps({"semester": 7, "cgpa": 8, "aadhaar": "1234", "name": "X"}))
    assert load_profile(p) == {"semester": 7, "cgpa": 8}


@pytest.mark.parametrize(
    "bad",
    [
        {"semester": "seventh"},
        {"semester": 11},
        {"cgpa": 10.5},
        {"annual_family_income": -1},
        {"semester": True},
        ["not", "an", "object"],
    ],
)
def test_invalid_profile_raises(tmp_path, bad):
    p = tmp_path / "profile.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ProfileError):
        load_profile(p)


def test_malformed_json_raises(tmp_path):
    p = tmp_path / "profile.json"
    p.write_text("{oops")
    with pytest.raises(ProfileError):
        load_profile(p)


@pytest.mark.parametrize(("sem", "year"), [(1, 1), (2, 1), (3, 2), (7, 4), (8, 4)])
def test_year_is_derived_from_semester(sem, year):
    assert with_derived({"semester": sem})["year"] == year
