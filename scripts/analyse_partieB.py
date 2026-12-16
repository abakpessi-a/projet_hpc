#!/usr/bin/env python3
# =====================================================================
# analyse_partieB.py — Exploitation des mesures brutes de la Partie B
#
# Entrée  : resultats/bruts/partieB.csv (ou un autre CSV passé en argument)
# Sorties : resultats/partieB_medianes.csv
#           resultats/figures/B_temps_vs_N.png
#           resultats/figures/B_acceleration_vs_N.png
#           resultats/figures/B_efficacite_N1024.png
#
# Médiane des 5 répétitions ; T1 = médiane de la version séquentielle au
# même N ; p = processus × threads (master inclus) ;
# S = T1 / Tp ; E = S / p × 100 %.
# Usage : python3 scripts/analyse_partieB.py [chemin_csv]
# =====================================================================
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RACINE, "resultats", "bruts", "partieB.csv")
FIG = os.path.join(RACINE, "resultats", "figures")
os.makedirs(FIG, exist_ok=True)

df = pd.read_csv(SRC)
print(f"{len(df)} mesures, {(df.verif != 'OK').sum()} non OK, erreur relative max = {df.err.max():.2e}")
df = df[df.verif == "OK"]

cles = ["version", "placement", "N", "procs", "threads"]
med = df.groupby(cles, as_index=False)["temps_s"].median()
t1 = med[med.version == "seq"].set_index("N")["temps_s"]
med["p"] = med.procs * med.threads
med["T1_s"] = med.N.map(t1)
med["S"] = med.T1_s / med.temps_s
med["E_pct"] = med.S / med.p * 100

# Libellé lisible de chaque configuration
def libelle(r):
    if r.version == "seq": return "Séquentiel"
    if r.version == "omp": return f"OpenMP {r.threads} thr."
    if r.version == "mpi":
        return f"MPI {r.procs} proc." + (" (cluster)" if r.placement == "cluster" else "")
    return f"Hybride {r.procs}×{r.threads}"
med["config"] = med.apply(libelle, axis=1)
med = med.sort_values(["N", "placement", "version", "procs", "threads"])
med.to_csv(os.path.join(RACINE, "resultats", "partieB_medianes.csv"), index=False, float_format="%.6g")
aff = med.assign(temps_ms=med.temps_s * 1e3)
print(aff[aff.N >= 128][["N", "config", "p", "temps_ms", "S", "E_pct"]]
      .to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# ---------- Style ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.8})
# Palette catégorielle validée, ordre fixe, + marqueur distinct par série
SERIES = [  # (version, placement, procs, threads, libellé, couleur, marqueur)
    ("omp",     "local",   1, 4, "OpenMP 1×4",          "#257de0", "o"),
    ("mpi",     "local",   4, 1, "MPI 4×1",             "#f47230", "s"),
    ("hybride", "local",   1, 4, "Hybride 1×4",         "#00b894", "^"),
    ("hybride", "local",   2, 2, "Hybride 2×2",         "#f2a600", "D"),
    ("mpi",     "cluster", 3, 1, "MPI 3×1 (3 VM)",      "#ee7fac", "v"),
]
Ns = sorted(n for n in med.N.unique() if n >= 128)
d128 = med[med.N >= 128]

def serie(v, pl, pr, th):
    return d128[(d128.version == v) & (d128.placement == pl) &
                (d128.procs == pr) & (d128.threads == th)]

def tracer(ax, x, y, lab, c, mk, ls="-"):
    ax.plot(x, y, color=c, marker=mk, markersize=7, linewidth=2, linestyle=ls,
            label=lab, markeredgecolor="white", markeredgewidth=1.2)

# Figure 1 : temps vs N
fig, ax = plt.subplots(figsize=(7, 4.5))
s = d128[d128.version == "seq"]
tracer(ax, s.N, s.temps_s * 1e3, "Séquentiel", "#6b6b6b", "o", "--")
for v, pl, pr, th, lab, c, mk in SERIES:
    d = serie(v, pl, pr, th); tracer(ax, d.N, d.temps_s * 1e3, lab, c, mk)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(Ns, [str(n) for n in Ns])
ax.set_xlabel("Taille des matrices N"); ax.set_ylabel("Temps médian (ms, échelle log)")
ax.set_title("B : temps du produit matriciel C = A × B")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "B_temps_vs_N.png"), dpi=150)

# Figure 2 : accélération vs N
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.axhline(1, color="#9c9c9c", linewidth=1.2, linestyle=":")
ax.annotate("S = 1 (pas de gain)", (Ns[0], 1), xytext=(2, -13), textcoords="offset points",
            color="#555555", fontsize=9)
for v, pl, pr, th, lab, c, mk in SERIES:
    d = serie(v, pl, pr, th); tracer(ax, d.N, d.S, lab, c, mk)
ax.set_xscale("log", base=2); ax.set_xticks(Ns, [str(n) for n in Ns])
ax.set_ylim(0, max(4.2, d128.S.max() * 1.1))
ax.set_xlabel("Taille des matrices N"); ax.set_ylabel("Accélération S = T1 / Tp")
ax.set_title("B : accélération selon la taille (p = 4, sauf cluster p = 3)")
ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "B_acceleration_vs_N.png"), dpi=150)

# Figure 3 : efficacité de toutes les configurations à N = 1024 (barres)
Nmax = max(Ns)
d = med[(med.N == Nmax) & (med.version != "seq")].sort_values(["p", "placement", "version"])
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.grid(axis="x", visible=False)
x = range(len(d))
ax.bar(x, d.E_pct, color="#257de0", width=0.6, edgecolor="white", linewidth=2)
for xi, e in zip(x, d.E_pct):
    ax.annotate(f"{e:.0f} %", (xi, e), xytext=(0, 3), textcoords="offset points",
                ha="center", fontsize=8.5, color="#333333")
ax.axhline(100, color="#9c9c9c", linewidth=1.2, linestyle=":")
ax.set_xticks(list(x), [f"{c}\n(p = {p})" for c, p in zip(d.config, d.p)],
              rotation=35, ha="right", fontsize=8.5)
ax.set_ylabel("Efficacité E (%)"); ax.set_ylim(0, 115)
ax.set_title(f"B : efficacité des configurations, N = {Nmax}")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "B_efficacite_N1024.png"), dpi=150)
print("Figures écrites dans", FIG)
