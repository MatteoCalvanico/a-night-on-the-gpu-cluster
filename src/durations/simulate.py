"""Es. 5 - Il piano costruito sulle durate previste, alla prova delle durate vere."""

from __future__ import annotations

from cluster.model import Assignment, Night


def with_predicted_durations(night: Night, predicted_minutes: dict[int, float], margin: float = 0.0) -> Night:
    """Copia della notte in cui Job.duration è la durata prevista più il margine (0.2 = +20%).

    La durata reale resta in Job.true_duration.
    """
    raise NotImplementedError("es. 5: notte con le durate previste")


def overrunning_jobs(night: Night, assignment: Assignment) -> list[int]:
    """Id dei job che, con la durata reale, rompono il piano.

    Da decidere cosa conta come "rompere": sforare la deadline, sovrapporsi al job
    successivo sullo stesso nodo, ritardare un job che dipende da questo.
    """
    raise NotImplementedError("es. 5: simulazione con le durate vere")
