"""Es. 2 - Propagazione durante la ricerca.

Ogni funzione ha la firma `inference` di AIMA e si passa a backtracking_search
(o a runner.run) come parametro:

    inference(csp, var, value, assignment, removals) -> bool

- lavora su csp.curr_domains (chiamate csp.support_pruning() all'inizio);
- toglie i valori con csp.prune(variabile, valore, removals), così AIMA li
  ripristina quando torna indietro;
- valuta i vincoli con csp.constraints, così sono contati in csp.nchecks;
- restituisce False appena il dominio di una variabile resta vuoto.

Il backtracking semplice è backtracking_search con aima.csp.no_inference.
aima.csp.forward_checking e aima.csp.mac sono utili come confronto per
verificare le vostre versioni.
"""

from __future__ import annotations

from ..csp import NightCSP


def forward_checking(csp: NightCSP, var, value, assignment, removals) -> bool:
    """Toglie dai domini delle variabili future i valori incompatibili con var=value."""
    raise NotImplementedError("es. 2: forward checking")


def partial_look_ahead(csp: NightCSP, var, value, assignment, removals) -> bool:
    """Forward checking, più i controlli tra variabili future in una sola direzione."""
    raise NotImplementedError("es. 2: look ahead parziale")


def full_look_ahead(csp: NightCSP, var, value, assignment, removals) -> bool:
    """Forward checking, più i controlli tra variabili future in entrambe le direzioni."""
    raise NotImplementedError("es. 2: look ahead completo")
