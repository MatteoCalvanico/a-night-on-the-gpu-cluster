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

def _build_neighbors(night: Night) -> dict[int, list[int]]:
    """Costruisce il dizionario dei vicini nel grafo dei vincoli: {id_job: [id_vicini]}.

    I vincoli che definiscono la vicinanza sono:
    - un job non è mai vicino di sé stesso;
    - due job diversi sono vicini se hanno lo stesso gpu_type (e nel cluster esiste almeno un nodo di quel tipo) oppure se uno dipende dall'altro;
    - il dizionario deve essere simmetrico (B in neighbors[A] <=> A in neighbors[B]).
    """
    
    available_gpus = {n.gpu_mem_gb for n in night.nodes}
    neighbors: dict[int, list[int]] = {j.id: [] for j in night.jobs}

    for a in night.jobs:
        for b in night.jobs:
            if a.id == b.id:
                continue
            same_gpu = a.gpu_type == b.gpu_type and a.gpu_type in available_gpus
            dependent = b.id in a.depends_on or a.id in b.depends_on
            if same_gpu or dependent:
                neighbors[a.id].append(b.id)

    return neighbors


def build_csp(night: Night) -> NightCSP:
    """Costruisce il CSP della notte, con:
    - variabili: gli id dei job;
    - domini: le coppie (nodo, slot di inizio), includendo i valori che violano i vincoli unari: toglierli è il compito della node consistency (es. 3);
    - vicini: quali coppie di job sono legate da un vincolo binario;
    - vincoli: binary_constraint(night).
    """
    
    variables = []
    domains = dict()
    neighbors = _build_neighbors(night)

    for j in night.jobs:
        variables.append(j.id) # Aggiunta variabili
        domains[j.id] = []
        for n in night.nodes:
            for start in range(night.n_slots - j.duration + 1):
                domains[j.id].append((n.id, start)) # Aggiunta domini (per ogni nodo dentro il job mettiamo i possibili start)

    return NightCSP(night, variables, domains, neighbors, binary_constraint(night))
