"""Es. 3 - Euristiche di scelta della variabile.

Versioni dinamiche: firma `select_unassigned_variable` di AIMA, ricalcolano la
scelta a ogni passo:
    select(assignment, csp) -> variabile

Versioni statiche: calcolano un ordine una volta sola, prima della ricerca, e
restituiscono un select che segue quell'ordine (in runner.run vanno passate
come make_select):
    make_select(csp) -> select

aima.csp.mrv è un first-fail dinamico già pronto: utile come confronto.
"""

from __future__ import annotations

from ..csp import NightCSP


def first_fail_dynamic(assignment: dict, csp: NightCSP):
    """Prima la variabile non assegnata con il dominio attuale più piccolo."""
    raise NotImplementedError("es. 3: first-fail dinamico")


def first_fail_static(csp: NightCSP):
    """Ordine fisso dal dominio più piccolo, calcolato prima della ricerca."""
    raise NotImplementedError("es. 3: first-fail statico")


def most_constrained_dynamic(assignment: dict, csp: NightCSP):
    """Prima la variabile non assegnata coinvolta in più vincoli con le variabili non assegnate."""
    raise NotImplementedError("es. 3: most-constrained dinamico")


def most_constrained_static(csp: NightCSP):
    """Ordine fisso per numero di vincoli, calcolato prima della ricerca."""
    raise NotImplementedError("es. 3: most-constrained statico")
