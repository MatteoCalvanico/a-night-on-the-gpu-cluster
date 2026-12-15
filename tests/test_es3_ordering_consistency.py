"""Es. 3 - Euristiche, node consistency e AC-3."""

import pytest
from aima import csp as aima

from cluster.csp import build_csp
from cluster.search.consistency import ac3, node_consistency, removed_values
from cluster.search.inference import forward_checking
from cluster.search.ordering import (first_fail_dynamic, first_fail_static, most_constrained_dynamic,
                                     most_constrained_static)
from cluster.search.runner import run

# --- node consistency e AC-3 ------------------------------------------------------


def test_node_consistency_keeps_only_values_that_satisfy_unary_constraints(tiny_night):
    csp = build_csp(tiny_night)
    assert node_consistency(csp)
    assert removed_values(csp) > 0
    for var in csp.variables:
        assert all(csp.unary_ok(var, val) for val in csp.curr_domains[var])


def test_node_consistency_spots_the_memory_night(impossible_memory):
    assert not node_consistency(build_csp(impossible_memory))


def test_node_consistency_alone_misses_the_deadline_night(impossible_deadline):
    assert node_consistency(build_csp(impossible_deadline))


def test_ac3_spots_the_deadline_night(impossible_deadline):
    csp = build_csp(impossible_deadline)
    assert node_consistency(csp)
    assert not ac3(csp)


def test_ac3_misses_the_capacity_night_but_search_does_not(impossible_capacity):
    csp = build_csp(impossible_capacity)
    assert node_consistency(csp) and ac3(csp)
    assert not run(impossible_capacity, "ricerca", inference=forward_checking).solved


@pytest.mark.parametrize("fixture", ["tiny_night", "busy_night"])
def test_ac3_reaches_the_same_domains_as_aima(fixture, request):
    # la chiusura arc consistent è unica: qualsiasi ordine degli archi porta agli stessi domini
    night = request.getfixturevalue(fixture)
    ours, theirs = build_csp(night), build_csp(night)
    node_consistency(ours)
    node_consistency(theirs)
    assert ac3(ours)
    assert aima.AC3(theirs)[0]
    for var in ours.variables:
        assert set(ours.curr_domains[var]) == set(theirs.curr_domains[var])


def test_preprocessing_still_finds_valid_solutions(busy_night):
    result = run(busy_night, "NC + AC-3 + FC", preprocess=[node_consistency, ac3], inference=forward_checking)
    assert result.solved


# --- euristiche -------------------------------------------------------------------

def test_first_fail_dynamic_picks_the_smallest_current_domain(busy_night):
    csp = build_csp(busy_night)
    csp.support_pruning()
    csp.curr_domains[4] = csp.curr_domains[4][:2]
    assert first_fail_dynamic({}, csp) == 4


def test_first_fail_static_does_not_change_its_mind(busy_night):
    csp = build_csp(busy_night)
    select = first_fail_static(csp)
    first = select({}, csp)
    csp.support_pruning()
    other = next(v for v in csp.variables if v != first)
    csp.curr_domains[other] = csp.curr_domains[other][:1]      # ora sarebbe "other" il più piccolo
    assert select({}, csp) == first
    assert select({first: csp.domains[first][0]}, csp) != first


def _constraints_per_job(csp, night, assigned=()):
    """Vincoli con i job non assegnati: un vicino conta 1, una dipendenza conta 1 in più."""
    def count(v):
        others = [u for u in csp.neighbors[v] if u not in assigned]
        deps = [u for u in others if u in night.job(v).depends_on or v in night.job(u).depends_on]
        return len(others) + len(deps)
    return {v: count(v) for v in csp.variables if v not in assigned}


def test_most_constrained_picks_a_job_with_the_most_constraints(busy_night):
    # Decisione nel README: i vicini contano 1, le dipendenze contano 1 in più
    csp = build_csp(busy_night)
    counts = _constraints_per_job(csp, busy_night)
    best = {v for v, c in counts.items() if c == max(counts.values())}
    assert most_constrained_dynamic({}, csp) in best
    assert most_constrained_static(csp)({}, csp) in best


SELECTORS = [
    ("first-fail dinamico", dict(select=first_fail_dynamic)),
    ("first-fail statico", dict(make_select=first_fail_static)),
    ("most-constrained dinamico", dict(select=most_constrained_dynamic)),
    ("most-constrained statico", dict(make_select=most_constrained_static)),
]


@pytest.mark.parametrize("name, options", SELECTORS)
def test_every_heuristic_finds_valid_solutions(name, options, busy_night, impossible_capacity):
    assert run(busy_night, name, inference=forward_checking, **options).solved
    assert not run(impossible_capacity, name, inference=forward_checking, **options).solved
