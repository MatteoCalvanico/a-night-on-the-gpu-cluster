"""Es. 4 - Ottimizzazione e ripianificazione."""

from __future__ import annotations

from typing import Optional

from ..model import Assignment, Night


def minimize_makespan(night: Night, **search_options) -> Optional[Assignment]:
    """Soluzione in cui l'ultimo job finisce il prima possibile.

    Metodo visto a lezione: trovata una soluzione con makespan M, si aggiunge il
    vincolo "tutti i job finiscono prima di M" e si cerca di nuovo, finché non
    ci sono più soluzioni. L'ultima trovata è ottima.
    """
    raise NotImplementedError("es. 4: ottimizzazione")


def reschedule_after_failure(
    night: Night, assignment: Assignment, failed_node: int, failure_slot: int, **search_options
) -> Optional[Assignment]:
    """Nuovo piano dopo il guasto di `failed_node` allo slot `failure_slot`.

    Restano dove sono i job già finiti prima del guasto e quelli già partiti sugli
    altri nodi; quelli non ancora partiti vanno ripianificati senza usare il nodo
    guasto da `failure_slot` in poi.
    Da decidere: cosa succede al job che stava girando sul nodo guasto.
    """
    raise NotImplementedError("es. 4: ripianificazione dopo il guasto")
