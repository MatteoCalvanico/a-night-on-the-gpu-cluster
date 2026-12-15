"""Il checker: arbitro indipendente di tutte le soluzioni."""

from cluster.checker import is_valid, makespan, violations


def test_valid_solution(tiny_night):
    assert is_valid(tiny_night, {0: (0, 0), 1: (1, 0), 2: (1, 2)})


def test_missing_job(tiny_night):
    assert any("senza assegnamento" in p for p in violations(tiny_night, {0: (0, 0), 1: (1, 0)}))


def test_memory(tiny_night):
    assert any("GB" in p for p in violations(tiny_night, {0: (1, 0), 1: (0, 0), 2: (0, 2)}))


def test_deadline(tiny_night):
    assert any("deadline" in p for p in violations(tiny_night, {0: (0, 0), 1: (1, 4), 2: (1, 5)}))


def test_outside_the_night(tiny_night):
    assert any("fuori" in p for p in violations(tiny_night, {0: (0, 23), 1: (1, 0), 2: (1, 2)}))


def test_overlap(tiny_night):
    assert any("sovrappongono" in p for p in violations(tiny_night, {0: (0, 0), 1: (0, 1), 2: (1, 2)}))


def test_dependency(tiny_night):
    assert any("prima che finisca" in p for p in violations(tiny_night, {0: (0, 0), 1: (1, 0), 2: (1, 1)}))


def test_gpu_type(tiny_night):
    # il job 1 vuole una GPU da 24 GB: sul nodo da 80 non può andare
    assert any("vuole una GPU" in p for p in violations(tiny_night, {0: (0, 0), 1: (0, 2), 2: (1, 2)}))


def test_back_to_back_is_allowed(tiny_night):
    # il job 2 parte quando finiscono il job 0 (dipendenza) e il job 1 (stesso nodo): va bene
    assert is_valid(tiny_night, {0: (0, 0), 1: (1, 1), 2: (1, 2)})


def test_makespan(tiny_night):
    assert makespan(tiny_night, {0: (0, 0), 1: (1, 0), 2: (1, 2)}) == 5
