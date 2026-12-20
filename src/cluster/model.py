"""Dati del problema: nodi, job e notte.

È il formato comune a tutto il progetto: se va cambiato, si decide insieme.

Convenzioni sul tempo:
- la notte va dalle 20:00 alle 08:00, divisa in N_SLOTS slot da 30 minuti (slot 0 = 20:00);
- un job che parte allo slot s e dura d slot occupa gli slot s .. s+d-1 e finisce all'istante s+d;
- la deadline è l'istante entro cui il job deve essere finito.

Tipo di GPU: ogni job dichiara il tipo di GPU che vuole (80 o 24, i GB del nodo) e può
girare solo sui nodi di quel tipo. Lo stesso numero è la caratteristica "gpu_type"
dello storico dell'es. 5 (vedi le decisioni nel README).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

N_SLOTS = 24
SLOT_MINUTES = 30
START_HOUR = 20

Value = tuple[int, int]          # (id_nodo, slot_di_inizio)
Assignment = dict[int, Value]    # id_job -> (id_nodo, slot_di_inizio)


@dataclass(frozen=True)
class Node:
    id: int
    gpu_mem_gb: int # Rappresenta tipo e memoria della GPU


@dataclass(frozen=True)
class Job:
    id: int
    duration: int                       # in slot: la durata usata per pianificare
    mem_gb: int                         # memoria GPU richiesta
    gpu_type: int                       # tipo di GPU richiesto: 80 o 24 (mem_gb <= gpu_type)
    deadline: int                       # istante entro cui deve finire (0..N_SLOTS)
    depends_on: tuple[int, ...] = ()    # job che devono finire prima che questo parta
    features: Optional[dict] = None     # es. 5: caratteristiche usate dalla rete
    true_duration: Optional[int] = None # es. 5: durata reale, in slot


@dataclass
class Night:
    nodes: list[Node]
    jobs: list[Job]
    n_slots: int = N_SLOTS
    description: str = ""
    _by_id: dict[int, Job] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._by_id = {j.id: j for j in self.jobs}

    def job(self, job_id: int) -> Job:
        return self._by_id[job_id]

    def node(self, node_id: int) -> Node:
        return next(n for n in self.nodes if n.id == node_id)


def slot_to_time(slot: int) -> str:
    """Orario leggibile di uno slot, per esempio 3 -> '21:30'."""
    minutes = START_HOUR * 60 + slot * SLOT_MINUTES
    return f"{(minutes // 60) % 24:02d}:{minutes % 60:02d}"
