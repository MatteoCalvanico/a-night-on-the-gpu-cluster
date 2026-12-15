"""Grafici: per ora si controlla solo che vengano salvati."""

import pytest

pytest.importorskip("matplotlib")

from plots.gantt import plot_schedule  # noqa: E402


def test_gantt_is_saved(tiny_night, tmp_path):
    path = tmp_path / "gantt.png"
    plot_schedule(tiny_night, {0: (0, 0), 1: (1, 0), 2: (1, 2)}, str(path), title="prova")
    assert path.exists() and path.stat().st_size > 0


def test_gantt_with_failure_is_saved(tiny_night, tmp_path):
    path = tmp_path / "gantt_guasto.png"
    plot_schedule(tiny_night, {0: (0, 0), 1: (1, 0), 2: (1, 2)}, str(path), failed_node=0, failure_slot=2)
    assert path.exists()
