"""Esecuzione e misura di un metodo di ricerca su una notte.

Tutti gli esperimenti passano da run(), così nodi visitati, controlli e tempo
sono misurati allo stesso modo per ogni combinazione di metodo ed euristica.

- nodi visitati  = csp.nassigns (assegnamenti fatti durante la ricerca)
- controlli      = csp.nchecks  (vincoli binari valutati da AIMA + vincoli unari
                   contati da NightCSP.unary_ok), comprese le pre-elaborazioni
                   come node consistency e AC-3
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from aima.csp import backtracking_search, first_unassigned_variable, no_inference

from ..checker import violations
from ..csp import NightCSP, build_csp
from ..model import Assignment, Night

Selector = Callable[[dict, NightCSP], int]
Preprocess = Callable[[NightCSP], bool]


def sorted_domain_values(var, assignment, csp):
    """Valori in ordine fisso (nodo, inizio).

    È l'ordine di default perché AIMA, quando annulla una potatura (restore),
    rimette i valori in fondo al dominio: senza ordinarli, l'ordine dei valori
    cambierebbe durante la ricerca e i confronti tra metodi sarebbero falsati.
    """
    return sorted(csp.choices(var))


@dataclass
class Result:
    method: str
    night: str
    solved: bool
    nodes: int
    checks: int
    seconds: float
    assignment: Optional[Assignment]


def run(
    night: Night,
    method: str,
    *,
    select: Selector = first_unassigned_variable,
    make_select: Optional[Callable[[NightCSP], Selector]] = None,
    order=sorted_domain_values,
    inference=no_inference,
    preprocess: Iterable[Preprocess] = (),
    solver: Optional[Callable[[NightCSP], Optional[Assignment]]] = None,
) -> Result:
    """Costruisce il CSP della notte, lo risolve e misura il lavoro fatto.

    select       euristica dinamica, firma AIMA: select(assignment, csp) -> variabile
    make_select  per le euristiche statiche: make_select(csp) restituisce un select
    order        ordine dei valori, firma AIMA: order(var, assignment, csp) -> valori
    inference    propagazione, firma AIMA: inference(csp, var, value, assignment, removals) -> bool
    preprocess   passi prima della ricerca (node consistency, AC-3): False = notte impossibile
    solver       risolutore alternativo a backtracking_search (per generate and test)
    """
    csp = build_csp(night)
    # backtracking_search di AIMA ricontrolla la soluzione con goal_test, e quei
    # controlli finirebbero nel conteggio. La verifica la fa il checker, qui sotto.
    csp.goal_test = lambda state: True

    t0 = time.perf_counter()
    assignment: Optional[Assignment] = None
    if all(step(csp) for step in preprocess):
        if solver is not None:
            assignment = solver(csp)
        else:
            selector = make_select(csp) if make_select is not None else select
            assignment = backtracking_search(csp, selector, order, inference)
    seconds = time.perf_counter() - t0

    if assignment is not None:
        problems = violations(night, assignment)
        if problems:
            raise AssertionError(f"{method}: soluzione non valida: {problems[:3]}")
    return Result(method, night.description, assignment is not None,
                  csp.nassigns, csp.nchecks, seconds, assignment)
