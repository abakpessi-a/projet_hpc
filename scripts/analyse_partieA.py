#!/usr/bin/env python3
# =====================================================================
# analyse_partieA.py — Exploitation des mesures brutes de la Partie A
#
# Entrée  : resultats/bruts/partieA.csv  (une ligne par exécution)
# Sorties : resultats/partieA_medianes.csv  (tableau de synthèse)
#           resultats/figures/A_temps_vs_N.png
#           resultats/figures/A_temps_vs_workers.png
#
# Protocole appliqué :
#   - on ne garde que les mesures vérifiées (verif == OK) ;
#   - pour chaque configuration, on retient la MÉDIANE des 5 répétitions
#     (moins sensible qu'une moyenne aux mesures perturbées par le système) ;
#   - accélération S = T1 / Tp, avec T1 = médiane séquentielle au même N ;
#   - efficacité  E = S / p × 100 %, p = nombre de processus MPI
#     (master inclus, comme le demande l'énoncé).
#
# Usage : python3 scripts/analyse_partieA.py   (depuis la racine du projet)
# Dépendances : pandas, matplotlib
# =====================================================================
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # rendu sans écran (fichiers PNG)
import matplotlib.pyplot as plt

RACINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BRUT = os.path.join(RACINE, "resultats", "bruts", "partieA.csv")
FIG = os.path.join(RACINE, "resultats", "figures")
os.makedirs(FIG, exist_ok=True)

# ---------- 1. Lecture et filtrage ----------
df = pd.read_csv(BRUT)
nb_err = (df.verif != "OK").sum()
print(f"{len(df)} mesures lues, {nb_err} en erreur (exclues)")
df = df[df.verif == "OK"]

# ---------- 2. Médiane par configuration ----------
cles = ["version", "placement", "N", "procs", "workers"]
med = df.groupby(cles, as_index=False)["temps_s"].median()

# ---------- 3. Accélération et efficacité ----------
t1 = med[med.version == "seq"].set_index("N")["temps_s"]   # T1 par taille
med["T1_s"] = med.N.map(t1)
med["S"] = med.T1_s / med.temps_s
med["E_pct"] = med.S / med.procs * 100
med = med.sort_values(["version", "placement", "workers", "N"])
med.to_csv(os.path.join(RACINE, "resultats", "partieA_medianes.csv"),
           index=False, float_format="%.6g")

# Affichage lisible dans le terminal
aff = med.copy()
aff["temps_ms"] = aff.temps_s * 1e3
print(aff[["version", "placement", "N", "procs", "workers", "temps_ms", "S", "E_pct"]]
      .to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# ---------- 4. Figures ----------
# Palette catégorielle validée (ordre fixe) + un marqueur différent par
# série, pour que l'identité ne repose pas sur la couleur seule.
SERIES = [  # (version, placement, libellé, couleur, marqueur)
    ("seq",      "local",   "Séquentiel",              "#257de0", "o"),
    ("sendrecv", "local",   "Send/Recv, local",        "#f47230", "s"),
    ("scatterv", "local",   "Scatterv/Reduce, local",  "#00b894", "^"),
    ("sendrecv", "cluster", "Send/Recv, cluster",      "#f2a600", "D"),
    ("scatterv", "cluster", "Scatterv/Reduce, cluster","#ee7fac", "v"),
]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.8})

def tracer(ax, x, y, lab, coul, mk):
    ax.plot(x, y, color=coul, marker=mk, markersize=7, linewidth=2, label=lab,
            markeredgecolor="white", markeredgewidth=1.2)

# Figure 1 : temps en fonction de N (4 workers pour MPI)
fig, ax = plt.subplots(figsize=(7, 4.5))
for v, pl, lab, c, mk in SERIES:
    d = med[(med.version == v) & (med.placement == pl)]
    if v != "seq":
        d = d[d.workers == 4]
    tracer(ax, d.N, d.temps_s * 1e3, lab, c, mk)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Taille des vecteurs N")
ax.set_ylabel("Temps médian (ms, échelle log)")
ax.set_title("Partie A : temps du produit scalaire (MPI avec 4 workers)")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "A_temps_vs_N.png"), dpi=150)

# Figure 2 : temps en fonction du nombre de workers, N = 10^6
fig, ax = plt.subplots(figsize=(7, 4.5))
Nmax = med.N.max()
for v, pl, lab, c, mk in SERIES[1:]:
    d = med[(med.version == v) & (med.placement == pl) & (med.N == Nmax)]
    tracer(ax, d.workers, d.temps_s * 1e3, lab, c, mk)
ax.axhline(t1[Nmax] * 1e3, color="#257de0", linewidth=2, linestyle="--")
ax.annotate(f"Séquentiel : {t1[Nmax]*1e3:.2f} ms", (1, t1[Nmax] * 1e3),
            xytext=(0, 6), textcoords="offset points", color="#444444")
ax.set_yscale("log"); ax.set_xticks([1, 2, 4]); ax.set_ylim(top=2000)
ax.set_xlabel("Nombre de workers")
ax.set_ylabel("Temps médian (ms, échelle log)")
ax.set_title(f"Partie A : temps selon le nombre de workers (N = {Nmax:,})".replace(",", " "))
ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "A_temps_vs_workers.png"), dpi=150)
print("Figures écrites dans", FIG)
