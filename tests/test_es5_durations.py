"""Es. 5 - Storico, rete neurale e simulazione con le durate vere."""

from dataclasses import replace

import numpy as np
import pytest

from cluster.model import Job, Night, Node
from durations.history import (COLUMNS, FEATURES, GPU_TYPES, generate_history, minutes_to_slots,
                               sample_features, true_minutes)
from durations.simulate import overrunning_jobs, with_predicted_durations


@pytest.mark.parametrize("minutes, slots", [(1, 1), (30, 1), (31, 2), (60, 2), (95, 4), (0, 1)])
def test_minutes_to_slots(minutes, slots):
    assert minutes_to_slots(minutes) == slots


# --- interfaccia condivisa con il generatore delle notti ------------------------------

def test_sample_features():
    features = sample_features(np.random.default_rng(0))
    assert set(features) == set(FEATURES)
    assert features["gpu_type"] in GPU_TYPES
    assert all(features[k] > 0 for k in ("params_m", "dataset_gb", "epochs"))


def test_true_minutes_is_positive_and_reproducible():
    features = sample_features(np.random.default_rng(0))
    a = true_minutes(features, np.random.default_rng(1))
    b = true_minutes(features, np.random.default_rng(1))
    assert a > 0 and a == b


# --- storico ----------------------------------------------------------------------

def test_history_shape():
    df = generate_history(n=200, seed=0)
    assert list(df.columns) == COLUMNS
    assert len(df) == 200


def test_history_is_reproducible():
    assert generate_history(n=50, seed=1).equals(generate_history(n=50, seed=1))


def test_history_values_make_sense():
    df = generate_history(n=500, seed=2)
    assert (df["duration_min"] > 0).all()
    assert (df[["params_m", "dataset_gb", "epochs"]] > 0).all().all()
    assert set(df["gpu_type"]) <= set(GPU_TYPES)


# --- rete -------------------------------------------------------------------------

def test_network_output_shape():
    torch = pytest.importorskip("torch")
    from durations.network import DurationNet

    model = DurationNet(n_features=len(FEATURES))
    out = model(torch.randn(10, len(FEATURES)))
    assert out.shape == (10,)


# --- simulazione ------------------------------------------------------------------

def _night_with_true_durations(true_durations: dict[int, int]) -> Night:
    jobs = [
        Job(0, duration=2, mem_gb=16, gpu_type=80, deadline=24),
        Job(1, duration=2, mem_gb=16, gpu_type=80, deadline=24),
        Job(2, duration=1, mem_gb=16, gpu_type=80, deadline=3),
    ]
    jobs = [replace(j, true_duration=true_durations.get(j.id, j.duration)) for j in jobs]
    return Night([Node(0, 80)], jobs, description="simulazione")


PLAN = {2: (0, 0), 0: (0, 1), 1: (0, 3)}      # 2: [0,1)  0: [1,3)  1: [3,5)


def test_no_overrun_when_predictions_are_exact():
    assert overrunning_jobs(_night_with_true_durations({}), PLAN) == []


def test_a_longer_job_breaks_the_plan():
    night = _night_with_true_durations({0: 3})        # il job 0 finisce a 4, ma il job 1 parte a 3
    assert 0 in overrunning_jobs(night, PLAN)


def test_predicted_durations_and_margin():
    night = Night([Node(0, 80)], [Job(0, duration=1, mem_gb=16, gpu_type=80, deadline=24, true_duration=2)])
    exact = with_predicted_durations(night, {0: 50.0})
    assert exact.job(0).duration == 2 and exact.job(0).true_duration == 2
    padded = with_predicted_durations(night, {0: 50.0}, margin=0.5)   # 75 minuti
    assert padded.job(0).duration == 3
