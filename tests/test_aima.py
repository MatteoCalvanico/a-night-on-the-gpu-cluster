"""La copia di AIMA funziona e conta il lavoro. Utile anche per verificare l'es. 6 a mano."""

from aima.csp import (AC3, MapColoringCSP, NQueensCSP, backtracking_search, forward_checking, mrv,
                      parse_neighbors)

from cluster.search.runner import sorted_domain_values


def test_eight_queens_with_forward_checking_and_first_fail():
    csp = NQueensCSP(8)
    solution = backtracking_search(csp, select_unassigned_variable=mrv, inference=forward_checking)
    assert solution is not None and len(solution) == 8
    columns = sorted(solution)
    assert all(abs(solution[a] - solution[b]) != abs(a - b) and solution[a] != solution[b]
               for i, a in enumerate(columns) for b in columns[i + 1:])
    assert csp.nassigns > 0 and csp.nchecks > 0


def test_map_colouring_four_regions_three_colours():
    # come nell'es. 6: 4 regioni, 3 colori (cambiate i confini con quelli del vostro esercizio)
    neighbors = parse_neighbors("A: B C D; B: C; C: D")
    csp = MapColoringCSP(list("RGB"), neighbors)
    consistent, checks = AC3(csp)
    assert consistent and checks > 0
    assert backtracking_search(csp, inference=forward_checking) is not None


def test_sorted_domain_values_is_stable():
    csp = NQueensCSP(4)
    csp.support_pruning()
    csp.curr_domains[0] = [3, 1, 2, 0]
    assert sorted_domain_values(0, {}, csp) == [0, 1, 2, 3]
