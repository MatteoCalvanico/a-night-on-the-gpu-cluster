"""Es. 1 - Il CSP della notte e il generatore."""

import pytest

from cluster.csp import build_csp
from cluster.generator import IMPOSSIBLE_KINDS, SMALL_NODES, generate_night, small_night


# --- il CSP ---------------------------------------------------------------------

def test_variables_are_the_jobs(tiny_night):
    csp = build_csp(tiny_night)
    assert sorted(csp.variables) == [0, 1, 2]


def test_domains_contain_every_placement_inside_the_night(tiny_night):
    csp = build_csp(tiny_night)
    for job in tiny_night.jobs:
        expected = {(n.id, s) for n in tiny_night.nodes for s in range(tiny_night.n_slots - job.duration + 1)}
        assert set(csp.domains[job.id]) == expected


def test_unary_constraints_are_not_pruned_from_the_domains(tiny_night):
    # il job 0 da 40 GB sul nodo da 24 GB viola un vincolo unario, ma resta nel dominio:
    # toglierlo è il lavoro della node consistency (es. 3)
    csp = build_csp(tiny_night)
    assert (1, 0) in csp.domains[0]


def test_neighbors_are_symmetric(tiny_night):
    csp = build_csp(tiny_night)
    for a in csp.variables:
        for b in csp.neighbors[a]:
            assert a in csp.neighbors[b]


def test_jobs_that_can_share_a_node_are_neighbors(busy_night):
    csp = build_csp(busy_night)
    for a in busy_night.jobs:
        for b in busy_night.jobs:
            shared = a.gpu_type == b.gpu_type and any(n.gpu_mem_gb == a.gpu_type for n in busy_night.nodes)
            if a.id != b.id and (shared or b.id in a.depends_on):
                assert b.id in csp.neighbors[a.id]


@pytest.mark.parametrize("a, b, compatible", [
    ((0, 0), (0, 1), False),   # stesso nodo, si sovrappongono
    ((0, 0), (0, 2), True),    # stesso nodo, uno dopo l'altro
    ((0, 0), (1, 0), True),    # nodi diversi, stesso orario
])
def test_no_overlap_on_the_same_node(tiny_night, a, b, compatible):
    csp = build_csp(tiny_night)
    assert csp.constraints(0, a, 1, b) is compatible
    assert csp.constraints(1, b, 0, a) is compatible


@pytest.mark.parametrize("start_2, compatible", [(1, False), (2, True), (5, True)])
def test_dependencies(tiny_night, start_2, compatible):
    # il job 2 dipende dal job 0, che parte allo slot 0 e dura 2 slot
    csp = build_csp(tiny_night)
    assert csp.constraints(0, (0, 0), 2, (1, start_2)) is compatible
    assert csp.constraints(2, (1, start_2), 0, (0, 0)) is compatible


def test_unary_constraints(tiny_night):
    csp = build_csp(tiny_night)
    assert csp.unary_ok(0, (0, 0))
    assert not csp.unary_ok(0, (1, 0))          # 40 GB sul nodo da 24
    assert not csp.unary_ok(1, (0, 0))          # vuole una GPU da 24, il nodo 0 è da 80
    assert csp.unary_ok(1, (1, 3))              # finisce a 4, deadline 4
    assert not csp.unary_ok(1, (1, 4))          # finisce a 5, deadline 4


def test_every_check_is_counted(tiny_night):
    csp = build_csp(tiny_night)
    before = csp.nchecks
    csp.unary_ok(0, (0, 0))
    csp.constraints(0, (0, 0), 1, (1, 0))
    assert csp.nchecks == before + 2


def test_search_sees_the_unary_constraints(tiny_night):
    csp = build_csp(tiny_night)
    assert csp.nconflicts(0, (1, 0), {}) > 0
    assert csp.nconflicts(0, (0, 0), {}) == 0


# --- il generatore ----------------------------------------------------------------

def test_same_seed_same_night():
    assert generate_night(seed=7).jobs == generate_night(seed=7).jobs
    assert generate_night(seed=1).jobs != generate_night(seed=2).jobs


def test_sizes():
    night = generate_night()
    assert len(night.jobs) == 30
    assert sorted(n.gpu_mem_gb for n in night.nodes) == [24, 24, 80, 80]
    small = small_night()
    assert len(small.jobs) == 8 and len(small.nodes) == 2


def test_jobs_are_well_formed():
    night = generate_night(seed=3)
    ids = [j.id for j in night.jobs]
    assert ids == list(range(len(ids)))
    for job in night.jobs:
        assert 1 <= job.duration <= night.n_slots
        assert job.duration <= job.deadline <= night.n_slots
        assert job.gpu_type in (80, 24) and job.mem_gb <= job.gpu_type
        assert all(d in ids and d != job.id for d in job.depends_on)


def test_nights_for_the_neural_network():
    # es. 5: caratteristiche e durata vera vengono dalle funzioni dello storico
    from durations.history import FEATURES

    night = generate_night(n_jobs=10, seed=4, with_features=True)
    for job in night.jobs:
        assert set(job.features) == set(FEATURES)
        assert job.gpu_type == job.features["gpu_type"]
        assert job.true_duration is not None and job.true_duration >= 1
        assert job.duration == job.true_duration


def test_no_dependency_cycles():
    night = generate_night(seed=5)
    state = {}

    def visit(job_id):
        if state.get(job_id) == "in corso":
            raise AssertionError(f"ciclo di dipendenze che passa dal job {job_id}")
        if state.get(job_id) != "fatto":
            state[job_id] = "in corso"
            for dep in night.job(job_id).depends_on:
                visit(dep)
            state[job_id] = "fatto"

    for job in night.jobs:
        visit(job.id)


@pytest.mark.parametrize("kind", IMPOSSIBLE_KINDS)
def test_impossible_nights_can_be_built(kind):
    night = generate_night(n_jobs=8, nodes=SMALL_NODES, impossible=kind)
    assert len(night.jobs) == 8
