"""Directional line crossing and prevention of duplicate counts."""

import pytest

from src.shared.scene import CountingLine
from src.vision.line_counter import LineCounter

# Horizontal line from x=100 to x=300 at y=100. Inside is below the line.
LINE = CountingLine("gate", (100, 100), (300, 100), (200, 200))


def feed(counter, points, track_id=1, start=0):
    events = []
    for i, point in enumerate(points, start):
        events += counter.update(track_id, point, i, i / 10)
    return events


def path(*ys, x=200):
    return [(x, y) for y in ys]


@pytest.fixture
def counter():
    return LineCounter([LINE], margin_pixels=10, confirm_frames=2)


def test_entry_and_exit(counter):
    entry = feed(counter, path(60, 80, 105, 120, 140))
    assert [(e.event_type, e.line_id, e.track_id) for e in entry] == [("entry", "gate", 1)]
    leaving = feed(counter, path(120, 95, 80, 60), start=5)
    assert [e.event_type for e in leaving] == ["exit"]
    assert (counter.total_entries, counter.total_exits) == (1, 1)


def test_event_time_is_the_crossing_not_the_confirmation(counter):
    event = feed(counter, path(60, 80, 105, 120, 140))[0]
    assert event.frame_index == 2
    assert event.timestamp_seconds == pytest.approx(0.2)


def test_direction_follows_the_inside_point():
    flipped = CountingLine("gate", (100, 100), (300, 100), (200, 0))
    events = feed(LineCounter([flipped], 10, 2), path(60, 80, 120, 140))
    assert [e.event_type for e in events] == ["exit"]


def test_direction_does_not_depend_on_drawing_order():
    reverse = CountingLine("gate", (300, 100), (100, 100), (200, 200))
    events = feed(LineCounter([reverse], 10, 2), path(60, 80, 120, 140))
    assert [e.event_type for e in events] == ["entry"]


def test_jitter_around_the_line_is_not_counted(counter):
    assert feed(counter, path(80, 98, 102, 97, 103, 99, 104, 96, 105)) == []


def test_stopping_on_the_line_counts_once(counter):
    points = path(60, 90, *[99, 101] * 20, 100, 103, 115, 130, 150)
    assert [e.event_type for e in feed(counter, points)] == ["entry"]


def test_half_crossing_then_reversing_is_not_counted(counter):
    assert feed(counter, path(60, 90, 105, 108, 95, 70, 50)) == []


def test_staying_inside_is_counted_once(counter):
    assert len(feed(counter, path(60, 120, 140, *[150] * 50))) == 1


def test_repeated_entries_are_counted(counter):
    one_loop = (60, 80, 120, 140, 160, 120, 80, 60)
    events = feed(counter, path(*one_loop, *one_loop, *one_loop))
    assert [e.event_type for e in events] == ["entry", "exit"] * 3
    assert len({e.event_id for e in events}) == 6


def test_passing_beside_the_segment_is_ignored(counter):
    assert feed(counter, path(60, 80, 120, 140, x=350)) == []


def test_side_is_updated_after_passing_beside_the_segment(counter):
    feed(counter, path(60, 80, 120, 140, x=350))  # in, around the end of the line
    assert [e.event_type for e in feed(counter, path(140, 120, 80, 60))] == ["exit"]


def test_first_appearance_inside_is_not_an_entry(counter):
    assert feed(counter, path(150, 150, 151, 150)) == []


def test_vehicles_in_opposite_directions(counter):
    events = []
    for i, y in enumerate((60, 80, 120, 140)):
        events += counter.update(1, (150, y), i, i)
        events += counter.update(2, (250, 200 - y), i, i)
    assert {(e.track_id, e.event_type) for e in events} == {(1, "entry"), (2, "exit")}


def test_crossing_during_a_gap_in_tracking(counter):
    assert [e.event_type for e in feed(counter, path(50, 160, 165))] == ["entry"]


def test_reset(counter):
    feed(counter, path(60, 80, 120, 140))
    counter.reset()
    assert (counter.total_entries, counter.total_exits) == (0, 0)
    assert feed(counter, path(140, 140)) == []


def test_invalid_lines():
    with pytest.raises(ValueError, match="different"):
        CountingLine("a", (1, 1), (1, 1), (5, 5))
    with pytest.raises(ValueError, match="inside point"):
        CountingLine("a", (0, 0), (10, 0), (5, 0))
