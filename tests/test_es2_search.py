"""Es. 2 - Dalla forza bruta alla propagazione."""

import pytest
from aima import csp as aima

from cluster.search.generate_and_test import generate_and_test
from cluster.search.inference import forward_checking, full_look_ahead, partial_look_ahead
from cluster.search.runner import run

# Dal più debole al più forte: con lo stesso ordine di variabili e valori, ognuno
# visita al massimo i nodi del precedente.
METHODS = [
    ("backtracking", aima.no_inference),
    ("forward checking", forward_checking),
    ("look ahead parziale", partial_look_ahead),
    ("look ahead completo", full_look_ahead),
]
IMPOSSIBLE = ["impossible_memory", "impossible_deadline", "impossible_capacity"]


def test_generate_and_test_finds_a_solution(tiny_night):
    result = run(tiny_night, "generate and test", solver=generate_and_test)
    assert result.solved           # run() verifica la soluzione con il checker


def test_generate_and_test_on_an_impossible_night(impossible_memory):
    assert not run(impossible_memory, "generate and test", solver=generate_and_test).solved


@pytest.mark.parametrize("name, inference", METHODS)
@pytest.mark.parametrize("fixture", ["tiny_night", "busy_night"])
def test_solves_the_feasible_nights(name, inference, fixture, request):
    assert run(request.getfixturevalue(fixture), name, inference=inference).solved


@pytest.mark.parametrize("name, inference", METHODS)
@pytest.mark.parametrize("fixture", IMPOSSIBLE)
def test_recognises_the_impossible_nights(name, inference, fixture, request):
    assert not run(request.getfixturevalue(fixture), name, inference=inference).solved


def test_all_methods_find_the_same_first_solution(busy_night):
    # con ordine fisso di variabili e valori, la propagazione taglia solo rami
    # senza soluzione: la prima soluzione trovata deve essere la stessa
    solutions = [run(busy_night, name, inference=inf).assignment for name, inf in METHODS]
    assert all(s == solutions[0] for s in solutions)


def test_propagation_never_visits_more_nodes(busy_night):
    nodes = [run(busy_night, name, inference=inf).nodes for name, inf in METHODS]
    assert nodes == sorted(nodes, reverse=True), dict(zip([m for m, _ in METHODS], nodes))


def test_forward_checking_agrees_with_aima(busy_night):
    ours = run(busy_night, "nostro", inference=forward_checking)
    theirs = run(busy_night, "AIMA", inference=aima.forward_checking)
    assert ours.assignment == theirs.assignment
    assert ours.nodes <= theirs.nodes
