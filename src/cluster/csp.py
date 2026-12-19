"""Es. 1 - La notte come CSP, sulla classe CSP di AIMA.

AIMA descrive un CSP con quattro cose:
    variables    lista delle variabili
    domains      dict {variabile: [valori possibili]}
    neighbors    dict {variabile: [variabili legate da un vincolo binario]}
    constraints  funzione f(A, a, B, b) -> True se A=a e B=b sono compatibili

e conta in automatico assegnamenti (csp.nassigns) e controlli (csp.nchecks):
sono i numeri delle tabelle degli es. 2 e 3.

AIMA gestisce solo vincoli binari. I vincoli unari (tipo di GPU, memoria, deadline) qui stanno
in NightCSP.unary_ok: nconflicts li considera durante la ricerca, e la node
consistency (es. 3) li userà per sfoltire i domini prima di cercare.
"""

from __future__ import annotations

from typing import Callable

from aima.csp import CSP

from .model import Night, Value

Constraint = Callable[[int, Value, int, Value], bool]


class NightCSP(CSP):
    """CSP di AIMA che conosce anche la notte da cui nasce."""

    def __init__(self, night: Night, variables, domains, neighbors, constraints: Constraint):
        super().__init__(variables, domains, neighbors, constraints)
        self.night = night

    def unary_ok(self, var: int, val: Value) -> bool:
        """Controlla i vincoli unari del job. 
        
        Il job è rappresentato da `var` (suo id), `val` è il nodo (tupla id e inizio/start)"""
        
        self.nchecks += 1 # Aumento del numero di controlli
        
        node = self.night.node(val[0])
        node_start = val[1]
        
        job = self.night.job(var)
        job_ending = node_start + job.duration
        
        # Il controllo fallisce se il job:
        # - non ha abbastanza memoria, 
        # - ha una GPU diversa 
        # - una deadline inferiore al tempo di esecuzione 
        if(job.gpu_type != node.gpu_mem_gb or job.mem_gb > node.gpu_mem_gb or job.deadline < job_ending): return False
        return True

    def nconflicts(self, var, val, assignment) -> int:
        """Come in AIMA, più 1 se `val` viola un vincolo unario di `var`.

        Serve perché backtracking_search di AIMA accetta un valore solo se
        nconflicts == 0, e da solo non saprebbe nulla dei vincoli unari.
        """
        conflicts = super().nconflicts(var, val, assignment)
        return conflicts + (0 if self.unary_ok(var, val) else 1)


def binary_constraint(night: Night) -> Constraint:
    """Vincolo binario tra due job, nel formato f(A, a, B, b) di AIMA.

    Da fare: due job non si sovrappongono sullo stesso nodo e un job parte solo
    dopo la fine dei job da cui dipende.
    """
    raise NotImplementedError("es. 1: vincoli binari")


def build_csp(night: Night) -> NightCSP:
    """Costruisce il CSP della notte.

    Da decidere e fare:
    - variabili: gli id dei job;
    - domini: le coppie (nodo, slot di inizio). Includono anche i valori che
      violano i vincoli unari: toglierli è il compito della node consistency (es. 3);
    - vicini: quali coppie di job sono legate da un vincolo binario. Lo decide A
      (vedi README); i test chiedono solo che siano vicini i job che possono
      finire sullo stesso nodo e quelli legati da una dipendenza;
    - vincoli: binary_constraint(night).
    """
    raise NotImplementedError("es. 1: costruzione del CSP")
