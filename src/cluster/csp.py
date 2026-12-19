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
    """Vincolo binario tra due job.
    Si ritorna una funzione "closure" `f(A, a, B, b)` per rispettare i vincoli di AIMA"""
    
    def constraint (A: int, a: Value, B: int, b:Value) -> bool:
        node_a = night.node(a[0])
        node_a_start = a[1]
        node_b = night.node(b[0])
        node_b_start = b[1]
        
        job_a = night.job(A)
        job_b = night.job(B)
        
        a_end = job_a.duration + node_a_start
        b_end = job_b.duration + node_b_start
        
        # Controllo dipendenze:
        # - se A dipende da B allora A non può iniziare prima della fine di B
        # - se B dipende da A allora B non può iniziare prima della fine di A
        if((B in job_a.depends_on and node_a_start < b_end) or (A in job_b.depends_on and node_b_start < a_end)):
            return False
        
        # Controllo sovrapposizioni:
        # Nel caso i due job (A,B) siano sullo stesso nodo si sovrappongono quando uno parte prima che uno finisca
        if(node_a == node_b):
            if(node_a_start < b_end and node_b_start < a_end):
                return False
                
        return True
    return constraint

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
