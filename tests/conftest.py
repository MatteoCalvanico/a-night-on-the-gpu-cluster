"""Configurazione dei test e notti costruite a mano.

Un test che incontra NotImplementedError viene segnato come SALTATO, non fallito:
`main` resta verde finché un esercizio non è implementato, e i suoi test partono
da soli appena lo è.
"""

from __future__ import annotations

import pytest

from cluster.model import Job, Night, Node

N80, N24 = 80, 24


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           f"da implementare: {call.excinfo.value}")


# --- notti piccole costruite a mano, con soluzione nota -------------------------
# Job(id, duration, mem_gb, gpu_type, deadline, depends_on): vedi cluster/model.py


@pytest.fixture
def tiny_night() -> Night:
    """3 job su 2 nodi. Il job 2 dipende dal job 0. Makespan ottimo: 5."""
    return Night(
        nodes=[Node(0, N80), Node(1, N24)],
        jobs=[
            Job(0, duration=2, mem_gb=40, gpu_type=80, deadline=24),
            Job(1, duration=1, mem_gb=16, gpu_type=24, deadline=4),
            Job(2, duration=3, mem_gb=16, gpu_type=24, deadline=24, depends_on=(0,)),
        ],
        description="tiny",
    )


@pytest.fixture
def busy_night() -> Night:
    """6 job su 2 nodi in una notte corta (8 slot, 4 ore): c'è soluzione, ma va cercata.

    Con l'ordine di default e un'implementazione di prova, il backtracking visita 145 nodi,
    il forward checking 89, il look ahead 85: si vede che la propagazione serve.
    """
    return Night(
        nodes=[Node(0, N80), Node(1, N24)],
        jobs=[
            Job(0, duration=1, mem_gb=24, gpu_type=80, deadline=5),
            Job(1, duration=2, mem_gb=40, gpu_type=80, deadline=7),
            Job(2, duration=1, mem_gb=40, gpu_type=80, deadline=6),
            Job(3, duration=1, mem_gb=16, gpu_type=24, deadline=3),
            Job(4, duration=3, mem_gb=16, gpu_type=24, deadline=5, depends_on=(1,)),
            Job(5, duration=2, mem_gb=16, gpu_type=80, deadline=5),
        ],
        n_slots=8,
        description="busy",
    )


@pytest.fixture
def failure_night() -> Night:
    """Notte risolvibile anche se il nodo 0 (80 GB) si guasta: c'è un secondo nodo da 80 GB."""
    return Night(
        nodes=[Node(0, N80), Node(1, N80), Node(2, N24)],
        jobs=[
            Job(0, duration=2, mem_gb=40, gpu_type=80, deadline=24),
            Job(1, duration=1, mem_gb=16, gpu_type=24, deadline=4),
            Job(2, duration=3, mem_gb=16, gpu_type=24, deadline=24, depends_on=(0,)),
            Job(3, duration=4, mem_gb=40, gpu_type=80, deadline=24),
        ],
        description="failure",
    )


# --- notti impossibili, una per livello di propagazione che le scopre ------------

@pytest.fixture
def impossible_memory() -> Night:
    """Un job chiede 96 GB: lo scopre già la node consistency."""
    return Night(
        nodes=[Node(0, N80), Node(1, N24)],
        jobs=[
            Job(0, duration=1, mem_gb=16, gpu_type=24, deadline=24),
            Job(1, duration=2, mem_gb=96, gpu_type=80, deadline=24),
        ],
        description="impossibile: memoria",
    )


@pytest.fixture
def impossible_deadline() -> Night:
    """Il job 1 parte dopo il job 0 (4 slot) e deve finire entro 6: 4 + 3 > 6.

    La node consistency non basta (presi da soli, i due job vanno bene); AC-3 sì.
    """
    return Night(
        nodes=[Node(0, N80), Node(1, N24)],
        jobs=[
            Job(0, duration=4, mem_gb=16, gpu_type=24, deadline=24),
            Job(1, duration=3, mem_gb=16, gpu_type=24, deadline=6, depends_on=(0,)),
        ],
        description="impossibile: deadline",
    )


@pytest.fixture
def impossible_capacity() -> Night:
    """Tre job da 80 GB devono girare tutti nelle prime 2 ore, ma i nodi da 80 GB sono due.

    Ogni COPPIA di job si sistema, quindi AC-3 non se ne accorge: serve la ricerca.
    """
    return Night(
        nodes=[Node(0, N80), Node(1, N80), Node(2, N24), Node(3, N24)],
        jobs=[Job(i, duration=4, mem_gb=80, gpu_type=80, deadline=4) for i in range(3)],
        description="impossibile: capacità",
    )
