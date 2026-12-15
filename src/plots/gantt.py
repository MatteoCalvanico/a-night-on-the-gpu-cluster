"""Es. 4 - Lo scheduling della notte come diagramma di Gantt."""

from __future__ import annotations

from typing import Optional

from cluster.model import Assignment, Night


def plot_schedule(
    night: Night,
    assignment: Assignment,
    path: str,
    title: str = "",
    failed_node: Optional[int] = None,
    failure_slot: Optional[int] = None,
) -> None:
    """Una riga per nodo, asse orizzontale dalle 20:00 alle 08:00, un job = una barra.

    Con failed_node e failure_slot va evidenziato il guasto, per il confronto
    prima/dopo richiesto dalla traccia.
    """
    raise NotImplementedError("es. 4: diagramma di Gantt")
