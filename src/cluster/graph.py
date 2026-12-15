"""Es. 1 - Disegno del grafo dei vincoli della notte piccola (8 job, 2 nodi)."""

from __future__ import annotations

from .csp import NightCSP


def draw_constraint_graph(csp: NightCSP, path: str) -> None:
    """Salva in `path` il grafo dei vincoli: un nodo per job, un arco per vincolo binario.

    Idea: distinguere con stili diversi gli archi di sola non sovrapposizione
    da quelli che includono una dipendenza.
    """
    raise NotImplementedError("es. 1: grafo dei vincoli")
