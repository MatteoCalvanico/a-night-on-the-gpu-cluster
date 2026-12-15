"""Es. 3 - Consistenza prima della ricerca.

Entrambe le funzioni si passano a runner.run in `preprocess`:
    step(csp) -> bool      False se un dominio resta vuoto (notte impossibile)

Lavorano su csp.curr_domains (csp.support_pruning() all'inizio) e contano i
controlli: csp.unary_ok per i vincoli unari, csp.constraints per quelli binari.
aima.csp.AC3 è la versione di riferimento per verificare la vostra.
"""

from __future__ import annotations

from ..csp import NightCSP


def node_consistency(csp: NightCSP) -> bool:
    """Toglie da ogni dominio i valori che violano i vincoli unari."""
    raise NotImplementedError("es. 3: node consistency")


def ac3(csp: NightCSP) -> bool:
    """Rende la rete arc consistent con l'algoritmo AC-3."""
    raise NotImplementedError("es. 3: AC-3")


def removed_values(csp: NightCSP) -> int:
    """Quanti valori sono stati tolti dai domini rispetto ai domini iniziali."""
    if csp.curr_domains is None:
        return 0
    return sum(len(csp.domains[v]) - len(csp.curr_domains[v]) for v in csp.variables)
