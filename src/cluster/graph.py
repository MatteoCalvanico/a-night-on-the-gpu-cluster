"""Es. 1 - Disegno del grafo dei vincoli della notte piccola (8 job, 2 nodi)."""

from __future__ import annotations

import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .csp import NightCSP

COLOR_80 = "#1a73e8"
COLOR_24 = "#e37400"
COLOR_OVERLAP = "#9aa0a6"
COLOR_DEP = "#d93025"


def draw_constraint_graph(csp: NightCSP, path: str) -> None:
    """Salva in `path` il grafo dei vincoli: un nodo per job, un arco per vincolo binario.

    I nodi sono disposti su un cerchio raggruppati per tipo di GPU (80 GB vs 24 GB)
    per evidenziare i due sottografi di non sovrapposizione e gli eventuali archi di
    dipendenza che li collegano.
    """
    night = csp.night
    # Ordina prima i job da 80 GB e poi quelli da 24 GB, così i due gruppi
    # occupano due archi contigui del cerchio.
    ordered = sorted(night.jobs, key=lambda j: (-j.gpu_type, j.id))
    n = len(ordered)

    pos: dict[int, tuple[float, float]] = {}
    if n == 1:
        pos[ordered[0].id] = (0.0, 0.0)
    else:
        start_angle = math.pi / 2 + math.pi / n
        for k, job in enumerate(ordered):
            angle = start_angle + 2 * math.pi * k / n
            pos[job.id] = (math.cos(angle), math.sin(angle))

    fig = Figure(figsize=(7.2, 6.2))
    ax = fig.add_subplot(111)

    available_gpus = {node.gpu_mem_gb for node in night.nodes}
    n_edges = 0
    n_deps = 0

    # Archi: ogni coppia (a, b) con a < b è disegnata una volta sola
    for a in csp.variables:
        for b in csp.neighbors[a]:
            if a >= b:
                continue
            n_edges += 1
            job_a = night.job(a)
            job_b = night.job(b)
            xa, ya = pos[a]
            xb, yb = pos[b]

            same_gpu = job_a.gpu_type == job_b.gpu_type and job_a.gpu_type in available_gpus
            a_dep_b = b in job_a.depends_on
            b_dep_a = a in job_b.depends_on

            if same_gpu:
                ax.plot(
                    [xa, xb],
                    [ya, yb],
                    color=COLOR_OVERLAP,
                    linewidth=1.3,
                    alpha=0.85,
                    zorder=1,
                )

            # Freccia dal padre al figlio; leggermente curva se coesiste l'arco grigio
            rad = 0.16 if same_gpu else 0.0
            dep_pairs = []
            if b_dep_a:
                dep_pairs.append((a, b))
            if a_dep_b:
                dep_pairs.append((b, a))
            for src, dst in dep_pairs:
                n_deps += 1
                ax.annotate(
                    "",
                    xy=pos[dst],
                    xytext=pos[src],
                    arrowprops={
                        "arrowstyle": "-|>,head_length=0.6,head_width=0.35",
                        "color": COLOR_DEP,
                        "lw": 2.2,
                        "shrinkA": 23,
                        "shrinkB": 23,
                        "connectionstyle": f"arc3,rad={rad}",
                    },
                    zorder=2,
                )

    # Nodi: colore per tipo di GPU, etichetta con ID e durata in slot
    for job in ordered:
        x, y = pos[job.id]
        color = COLOR_80 if job.gpu_type == 80 else COLOR_24
        ax.scatter(
            [x],
            [y],
            s=1550,
            color=color,
            edgecolors="white",
            linewidths=2.0,
            zorder=3,
        )
        ax.text(
            x,
            y,
            f"J{job.id}\nd={job.duration}",
            color="white",
            fontsize=9.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=4,
        )

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_80, markersize=10, label="Job GPU 80 GB"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_24, markersize=10, label="Job GPU 24 GB"),
        Line2D([0], [0], color=COLOR_OVERLAP, lw=1.6, label="Non sovrapposizione (stessa GPU)"),
        Line2D([0], [0], color=COLOR_DEP, lw=2.2, label="Dipendenza (padre → figlio)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=False,
        fontsize=9,
    )

    subtitle = f"{n} job · {n_edges} archi ({n_deps} dipendenze)"
    title = f"Grafo dei vincoli — {night.description}\n{subtitle}" if night.description else f"Grafo dei vincoli\n{subtitle}"
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)

    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=150)
