"""Es. 1 - Notte piccola (8 job, 2 nodi): stampa della notte e grafo dei vincoli.

Uscite: results/grafo_vincoli.pdf
Uso:    python experiments/es1_modello.py
"""

from _setup import RESULTS
from cluster.csp import build_csp
from cluster.generator import small_night
from cluster.graph import draw_constraint_graph
from cluster.model import slot_to_time

# Seed scelto per mostrare entrambi i tipi di arco di dipendenza (intra-GPU e ponte tra 80 e 24 GB)
SMALL_NIGHT_SEED = 5


def main() -> None:
    night = small_night(seed=SMALL_NIGHT_SEED)
    csp = build_csp(night)

    print(f"=== {night.description} ===")
    print("Nodi:", ", ".join(f"N{n.id} ({n.gpu_mem_gb} GB)" for n in night.nodes))
    print("Job:")
    for j in night.jobs:
        deps = ", ".join(f"J{d}" for d in j.depends_on) or "nessuna"
        print(
            f"  J{j.id}: gpu={j.gpu_type} GB, mem={j.mem_gb} GB, "
            f"durata={j.duration} slot, deadline={j.deadline} ({slot_to_time(j.deadline)}), "
            f"dipendenze={deps}"
        )

    n_edges = sum(len(v) for v in csp.neighbors.values()) // 2
    n_deps = sum(len(j.depends_on) for j in night.jobs)
    avg_dom = sum(len(d) for d in csp.domains.values()) / len(csp.variables)
    print(
        f"CSP: {len(csp.variables)} variabili, dominio medio={avg_dom:.1f} valori, "
        f"{n_edges} archi ({n_deps} dipendenze)"
    )

    out = RESULTS / "grafo_vincoli.pdf"
    draw_constraint_graph(csp, str(out))
    print(f"Grafo salvato in: {out}")


if __name__ == "__main__":
    main()
