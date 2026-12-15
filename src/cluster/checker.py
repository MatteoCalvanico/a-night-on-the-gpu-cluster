"""Verifica indipendente delle soluzioni.

Non usa il CSP, così non altera i conteggi dei controlli e fa da arbitro neutrale:
ogni soluzione prodotta da un risolutore viene ricontrollata qui.
"""

from __future__ import annotations

from .model import Assignment, Night


def violations(night: Night, assignment: Assignment) -> list[str]:
    """Elenco dei vincoli violati: vuoto se la soluzione è valida."""
    problems: list[str] = []
    mem = {n.id: n.gpu_mem_gb for n in night.nodes}

    missing = [j.id for j in night.jobs if j.id not in assignment]
    if missing:
        problems.append(f"job senza assegnamento: {missing}")

    for job in night.jobs:
        if job.id not in assignment:
            continue
        node_id, start = assignment[job.id]
        end = start + job.duration
        if node_id not in mem:
            problems.append(f"job {job.id}: il nodo {node_id} non esiste")
            continue
        if start < 0 or end > night.n_slots:
            problems.append(f"job {job.id}: fuori dalla notte")
        if mem[node_id] < job.mem_gb:
            problems.append(f"job {job.id}: servono {job.mem_gb} GB, il nodo {node_id} ne ha {mem[node_id]}")
        if mem[node_id] != job.gpu_type:
            problems.append(f"job {job.id}: vuole una GPU da {job.gpu_type} GB, il nodo {node_id} è da {mem[node_id]}")
        if end > job.deadline:
            problems.append(f"job {job.id}: finisce a {end}, deadline {job.deadline}")
        for dep in job.depends_on:
            if dep in assignment and start < assignment[dep][1] + night.job(dep).duration:
                problems.append(f"job {job.id}: parte prima che finisca il job {dep}")

    placed = [j for j in night.jobs if j.id in assignment]
    for i, a in enumerate(placed):
        for b in placed[i + 1:]:
            (na, sa), (nb, sb) = assignment[a.id], assignment[b.id]
            if na == nb and sa < sb + b.duration and sb < sa + a.duration:
                problems.append(f"job {a.id} e {b.id} si sovrappongono sul nodo {na}")
    return problems


def is_valid(night: Night, assignment: Assignment) -> bool:
    return not violations(night, assignment)


def makespan(night: Night, assignment: Assignment) -> int:
    """Istante in cui finisce l'ultimo job (es. 4)."""
    return max(start + night.job(job_id).duration for job_id, (_, start) in assignment.items())
