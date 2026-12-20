"""Es. 1 - Generatore delle notti.

Da decidere insieme: distribuzioni di durate, memoria, deadline e dipendenze, e
come costruire le notti impossibili. Con lo stesso seed deve uscire sempre la
stessa notte, così gli esperimenti sono ripetibili.
"""

from __future__ import annotations

from typing import Optional

from .model import N_SLOTS, Night, Node, Job

from durations.history import minutes_to_slots, sample_features, true_minutes

import numpy as np

import math

DEFAULT_NODES = [Node(0, 80), Node(1, 80), Node(2, 24), Node(3, 24)]
SMALL_NODES = [Node(0, 80), Node(1, 24)]

# Tipi di notte impossibile: uno per ogni livello di propagazione che la scopre:
#   "memoria"   un job chiede più memoria di qualsiasi nodo   -> node consistency
#   "deadline"  un job dipendente non può finire in tempo     -> AC-3
#   "capacita"  più job da 80 GB nello stesso intervallo che nodi da 80 GB
#               (ogni coppia si sistema, il gruppo no)        -> solo la ricerca
IMPOSSIBLE_KINDS = ("memoria", "deadline", "capacita")


def generate_night(
    n_jobs: int = 30,
    nodes: Optional[list[Node]] = None,
    seed: int = 0,
    impossible: Optional[str] = None,
    with_features: bool = False,
    n_slots: int = N_SLOTS,
    max_duration: int = 4,
    dep_prob: float = 0.25,
    tight_deadline_prob: float = 0.5,
) -> Night:
    """Genera una notte casuale; con `impossible` una senza soluzione.

    with_features=False (es. 1-4): durate scelte direttamente in slot (1..max_duration).
    with_features=True  (es. 5): le caratteristiche e la durata vera vengono da
        durations.history.sample_features e true_minutes (le scrive B), così i job
        della notte somigliano a quelli su cui è addestrata la rete:
            features      = sample_features(rng)
            gpu_type      = features["gpu_type"]
            true_duration = minutes_to_slots(true_minutes(features, rng))
            duration      = true_duration (l'es. 5 la sostituirà con quella prevista)
        Eventuali job con true_duration > n_slots vengono scartati e riestratti.

    Parametri di difficoltà (con valori di default):
    - max_duration:        durata massima in slot per with_features=False (default 4)
    - dep_prob:            probabilità che un job dipenda da uno precedente (default 0.25)
    - tight_deadline_prob: quota di job con deadline prima di fine notte (default 0.5)
    """
    
    if nodes is None: nodes = list(DEFAULT_NODES)
    if impossible is not None and impossible not in IMPOSSIBLE_KINDS: raise ValueError(f"Tipo di notte impossibile non valido: {impossible}")
    
    rng = np.random.default_rng(seed) # Usata per ottenere valori randomici ma basati sullo stesso seed
    available_gpus = [n.gpu_mem_gb for n in nodes]
    jobs = []
    min_end = {} # Salva per ogni job il primo istante di completamento. Necessario per le dipendenze
    
    for job_id in range(n_jobs):
        # Job type
        if(with_features): # Popoliamo le feature utilizzate dalla rete neurale (es: 5)
            while(True):
                features = sample_features(rng)
                true_duration = minutes_to_slots(true_minutes(features, rng))
                if(true_duration <= n_slots): break # Semplice controllo per evitare job più lunghi della notte
            
            gpu_type = features["gpu_type"] # Prendiamo il tipo di GPU generato
            duration = true_duration
            mem_gb = max(1, min(gpu_type, math.ceil(features["params_m"] * 16 / 1000))) # i ~16 byte/parametro di Adam, garantito tra 1 e gpu_type.
            
        else: # Non popoliamo le feature utili alla sola rete neurale (es: 1 - 4)
            gpu_type = int(rng.choice(available_gpus))
            duration = int(rng.integers(1, min(max_duration, n_slots) + 1))
            mem_gb = int(rng.integers(max(1, gpu_type // 3), gpu_type + 1)) # N.B: mem_gb <= gpu_type
            features, true_duration = None, None
            
        # Dipendenze
        depends_on = ()
        earliest_start = 0

        if(job_id > 0 and rng.random() < dep_prob):  # Circa `dep_prob` dei job ha una dipendenza
            candidates = []
            for prev_job in range(job_id):  # Per ogni job precedente
                if(min_end[prev_job] + duration <= n_slots):  # Solo padri che lasciano spazio entro fine notte
                    candidates.append(prev_job)
            if(candidates):
                parent = int(rng.choice(candidates))
                depends_on = (parent,)
                earliest_start = min_end[parent]

        min_end[job_id] = earliest_start + duration

        # Deadline
        if(min_end[job_id] < n_slots and rng.random() < tight_deadline_prob): # Deadline anticipata
            low = min(max(min_end[job_id], n_slots // 2), n_slots - 1)
            deadline = int(rng.integers(low, n_slots))
        else:
            deadline = n_slots

        # Costruzione
        jobs.append(Job(job_id, duration, mem_gb, gpu_type, deadline, depends_on, features, true_duration))

    # Per evitare problemi con le dipendenze renderemo gli ultimi job impossibili
    match(impossible):
        case "memoria": # X la 'Node Consistency'
            max_gpu = max(n.gpu_mem_gb for n in nodes)
            jobs[-1] = Job(n_jobs -1 , 1, max_gpu + 16, max_gpu, n_slots)
        case "capacita": # X la ricerca, salta Node e AC-3
            gpu = max(n.gpu_mem_gb for n in nodes)
            k = sum(1 for n in nodes if n.gpu_mem_gb == gpu) # Numero di nodi da 'gpu'
            if k >= 2:
                count = k + 1
                dur = min(4, n_slots)
                dl = dur
            else:
                count = 3
                dur = min(2, max(1, n_slots // 2))
                dl = 2 * dur
            for i in range(n_jobs - count, n_jobs):
                jobs[i] = Job(i, dur, gpu, gpu, dl)
        case "deadline": # X la 'AC-3'
            gpu = nodes[0].gpu_mem_gb
            mem = min(16, gpu)
            job_a, job_b = n_jobs - 2, n_jobs - 1
            dur_a = min(4, max(1, n_slots // 2))
            dur_b = min(3, max(1, n_slots - dur_a))
            dl_b = dur_a + dur_b - 1
            jobs[-2] = Job(job_a, dur_a, mem, gpu, n_slots)
            jobs[-1] = Job(job_b, dur_b, mem, gpu, dl_b, depends_on=(job_a,))
        case None:
            pass

    description = (
        f"impossibile: {impossible}" if impossible is not None
        else f"notte {n_jobs} job (seed={seed})"
    )
    return Night(nodes=nodes, jobs=jobs, n_slots=n_slots, description=description)


def small_night(seed: int = 0) -> Night:
    """La notte piccola degli es. 1 e 2: 8 job su 2 nodi."""
    return generate_night(n_jobs=8, nodes=SMALL_NODES, seed=seed)
