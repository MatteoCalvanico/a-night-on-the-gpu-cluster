"""Es. 2 - Generate and test."""

from __future__ import annotations

from typing import Optional

from ..csp import NightCSP
from ..model import Assignment


def generate_and_test(csp: NightCSP, max_nodes: Optional[int] = None) -> Optional[Assignment]:
    """Genera assegnamenti completi uno dopo l'altro e controlla i vincoli solo alla fine.

    Da fare:
    - usare csp.assign, così csp.nassigns conta il lavoro come negli altri metodi;
    - controllare i vincoli con csp.nconflicts / csp.constraints, così vengono contati;
    - con `max_nodes` fermarsi prima: già sulla notte piccola le combinazioni sono
      troppe, e nella relazione va detto fin dove arriva.
    """
    raise NotImplementedError("es. 2: generate and test")
