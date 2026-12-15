"""Es. 1 - Generatore delle notti.

Da decidere insieme: distribuzioni di durate, memoria, deadline e dipendenze, e
come costruire le notti impossibili. Con lo stesso seed deve uscire sempre la
stessa notte, così gli esperimenti sono ripetibili.
"""

from __future__ import annotations

from typing import Optional

from .model import N_SLOTS, Night, Node

DEFAULT_NODES = [Node(0, 80), Node(1, 80), Node(2, 24), Node(3, 24)]
SMALL_NODES = [Node(0, 80), Node(1, 24)]

# Tipi di notte impossibile: uno per ogni livello di propagazione che la scopre
# (proposta, per rispondere alla domanda dell'es. 3):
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
) -> Night:
    """Genera una notte casuale; con `impossible` una notte costruita senza soluzione.

    Ogni job ha un tipo di GPU (80 o 24) e mem_gb <= gpu_type.

    with_features=False (es. 1-4): durate scelte direttamente in slot.
    with_features=True  (es. 5): le caratteristiche e la durata vera vengono da
        durations.history.sample_features e true_minutes (le scrive B), così i job
        della notte somigliano a quelli su cui è addestrata la rete:
            features      = sample_features(rng)
            gpu_type      = features["gpu_type"]
            true_duration = minutes_to_slots(true_minutes(features, rng))
            duration      = true_duration (l'es. 5 la sostituirà con quella prevista)

    Aggiungete i parametri che servono a regolare la difficoltà.
    """
    raise NotImplementedError("es. 1: generatore delle notti")


def small_night(seed: int = 0) -> Night:
    """La notte piccola degli es. 1 e 2: 8 job su 2 nodi."""
    return generate_night(n_jobs=8, nodes=SMALL_NODES, seed=seed)
