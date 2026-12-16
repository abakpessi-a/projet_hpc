#!/usr/bin/env python3
# =====================================================================
# analyse_partieC.py — Exploitation des mesures brutes de la Partie C
#
# Entrée  : resultats/bruts/partieC.csv
# Sorties : resultats/partieC_medianes.csv
#           resultats/figures/C1_temps_schedule.png
#           resultats/figures/C1_acceleration.png
#           resultats/figures/C2_synchronisation.png
#
# Médiane des 5 répétitions ; T1 = médiane de la version « seq » au même N
# (mesurée dans chaque exécution, donc sur 20 valeurs) ;
# S = T1 / Tp ; E = S / p × 100 %, p = nombre de threads.
# Les versions volontairement fausses (race, private, firstprivate)
# sont gardées dans le tableau pour information mais exclues des courbes.
# =====================================================================
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
df = pd.read_csv(os.path.join(RACINE, "resultats", "bruts", "partieC.csv"))
FIG = os.path.join(RACINE, "resultats", "figures")
os.makedirs(FIG, exist_ok=True)

# ---------- Médianes ----------
seq = df[df.version == "seq"].groupby(["partie", "N"])["temps_s"].median()
par = df[df.version != "seq"]
med = par.groupby(["partie", "version", "N", "threads"], as_index=False).agg(
    temps_s=("temps_s", "median"),
    nb_ok=("verif", lambda v: (v == "OK").sum()))
med["T1_s"] = [seq[(p, n)] for p, n in zip(med.partie, med.N)]
med["S"] = med.T1_s / med.temps_s
med["E_pct"] = med.S / med.threads * 100
med = med.sort_values(["partie", "version", "N", "threads"])
med.to_csv(os.path.join(RACINE, "resultats", "partieC_medianes.csv"),
           index=False, float_format="%.6g")
print("T1 (médianes séquentielles, ms) :")
print((seq * 1e3).to_string(float_format=lambda x: f"{x:.4g}"))
aff = med.assign(temps_ms=med.temps_s * 1e3)
print(aff[["partie", "version", "N", "threads", "temps_ms", "S", "E_pct", "nb_ok"]]
      .to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# ---------- Style commun ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.8})
BLEU, ORANGE, VERT = "#257de0", "#f47230", "#00b894"
TH = [1, 2, 4, 8]

def courbe(ax, d, lab, c, mk, y="temps_s", k=1e3):
    ax.plot(d.threads, d[y] * k, color=c, marker=mk, markersize=7, linewidth=2,
            label=lab, markeredgecolor="white", markeredgewidth=1.2)

def ligne_seq(ax, t1_ms):
    ax.axhline(t1_ms, color="#6b6b6b", linewidth=1.5, linestyle="--")
    ax.annotate(f"Séquentiel : {t1_ms:.2f} ms", (2.6, t1_ms), xytext=(0, 5),
                textcoords="offset points", color="#444444")

def zone_surcharge(ax):
    # 8 threads > 4 vCPU de master : on le signale sur la figure
    ax.axvspan(5.5, 9, color="#f2f2f2", zorder=0)
    ax.text(6.9, ax.get_ylim()[1], "8 threads > 4 vCPU", ha="center",
            va="top", fontsize=8.5, color="#555555")

C1 = [("static", "schedule(static)", BLEU, "o"),
      ("dynamic1024", "schedule(dynamic, 1024)", VERT, "^"),
      ("dynamic", "schedule(dynamic)  [chunk = 1]", ORANGE, "s")]

# ---------- Figure C.1 a : temps selon la politique (N = 10^7) ----------
N1 = 10_000_000
fig, ax = plt.subplots(figsize=(7, 4.5))
for v, lab, c, mk in C1:
    courbe(ax, med[(med.partie == "C1") & (med.version == v) & (med.N == N1)], lab, c, mk)
ligne_seq(ax, seq[("C1", N1)] * 1e3)
ax.set_yscale("log"); ax.set_xscale("log", base=2); ax.set_xticks(TH, [str(t) for t in TH])
ax.set_ylim(1, 2000); zone_surcharge(ax)
ax.set_xlabel("Nombre de threads (OMP_NUM_THREADS)")
ax.set_ylabel("Temps médian (ms, échelle log)")
ax.set_title("C.1 : carré des éléments, N = 10 000 000")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "C1_temps_schedule.png"), dpi=150)

# ---------- Figure C.1 b : accélération de static et dynamic,1024 ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(TH[:3], TH[:3], color="#9c9c9c", linewidth=1.2, linestyle=":", label="Idéal (S = p)")
for N, c, mk in [(1_000_000, ORANGE, "s"), (10_000_000, BLEU, "o")]:
    d = med[(med.partie == "C1") & (med.version == "static") & (med.N == N)]
    courbe(ax, d, f"static, N = {N:,}".replace(",", " "), c, mk, y="S", k=1)
ax.set_xscale("log", base=2); ax.set_xticks(TH, [str(t) for t in TH])
ax.set_ylim(0, 4.5); zone_surcharge(ax)
ax.set_xlabel("Nombre de threads"); ax.set_ylabel("Accélération S = T1 / Tp")
ax.set_title("C.1 : accélération de schedule(static)")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "C1_acceleration.png"), dpi=150)

# ---------- Figure C.2 : critical / atomic / reduction (N = 10^6) ----------
N2 = 1_000_000
fig, ax = plt.subplots(figsize=(7, 4.5))
for v, lab, c, mk in [("critical", "critical", ORANGE, "s"),
                      ("atomic", "atomic update", VERT, "^"),
                      ("reduction", "reduction(+:total)", BLEU, "o")]:
    courbe(ax, med[(med.partie == "C2") & (med.version == v) & (med.N == N2)], lab, c, mk)
ligne_seq(ax, seq[("C2", N2)] * 1e3)
ax.set_yscale("log"); ax.set_xscale("log", base=2); ax.set_xticks(TH, [str(t) for t in TH])
ax.set_ylim(0.1, 1000); zone_surcharge(ax)
ax.set_xlabel("Nombre de threads"); ax.set_ylabel("Temps médian (ms, échelle log)")
ax.set_title("C.2 : somme des carrés, N = 1 000 000")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "C2_synchronisation.png"), dpi=150)
print("Figures écrites dans", FIG)
