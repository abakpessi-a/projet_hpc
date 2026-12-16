#!/bin/bash
# =====================================================================
# run_partieB.sh — Partie B : validation et campagne de mesures
#
# Versions : seq, omp, mpi, hybride (mêmes données, même noyau, -O2).
# Tailles  : N = 4 (validation), 128, 256, 512, 1024.
# Configurations (p = processus × threads) :
#   local (master seul, 4 vCPU) :
#     omp      : 1, 2, 4 threads
#     mpi      : 1, 2, 4 processus
#     hybride  : 1×4, 2×2, 4×1            (question B.6)
#   cluster (3 VM) :
#     mpi      : 3 processus (1 par VM), 6 processus (4 + 1 + 1)
#   2 processus × 4 threads demanderait 8 cœurs : non mesurable ici.
# Chaque configuration est répétée NREP = 5 fois (médiane ensuite).
# Chaque programme fait en plus une exécution d'échauffement non mesurée.
#
# Placement : --bind-to none laisse le système placer les threads.
#   Par défaut, Open MPI ATTACHE chaque processus à un cœur : en mode
#   hybride, les threads OpenMP d'un processus seraient alors tous
#   confinés sur ce seul cœur, et le parallélisme OpenMP serait perdu.
#
# Usage (sur master, depuis /cluster/projet_hpc) :
#   bash scripts/run_partieB.sh
# =====================================================================
set -u
cd "$(dirname "$0")/.."

NREP=5
TAILLES="4 128 256 512 1024"
CSV=resultats/bruts/partieB.csv
export REF_DIR=partieB/ref               # où la version seq écrit sa référence
mkdir -p resultats/bruts "$REF_DIR"

# ---- Compilation : -O2 partout ----
gcc   -O2 -fopenmp partieB/matrice_seq.c     -o partieB/matrice_seq     -lm || exit 1
gcc   -O2 -fopenmp partieB/matrice_omp.c     -o partieB/matrice_omp     -lm || exit 1
mpicc -O2          partieB/matrice_mpi.c     -o partieB/matrice_mpi     -lm || exit 1
mpicc -O2 -fopenmp partieB/matrice_hybride.c -o partieB/matrice_hybride -lm || exit 1

LOCAL="--host master:4 --bind-to none"           # 4 processus max sur master
CLUSTER="--hostfile hosts --bind-to none"

echo "version,placement,N,procs,threads,rep,temps_s,err,verif" > "$CSV"

# Convertit la ligne « RESULT ... » en ligne CSV ($1 = placement, $2 = rep)
vers_csv() {
    grep '^RESULT' | awk -v pl="$1" -v rep="$2" '{
        for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
        print v["version"] "," pl "," v["N"] "," v["procs"] "," v["threads"] "," \
              rep "," v["temps"] "," v["err"] "," v["verif"]
    }' >> "$CSV"
}

for N in $TAILLES; do
    for rep in $(seq 1 $NREP); do
        # 1) Référence séquentielle (écrit aussi partieB/ref/C_ref_N.bin)
        ./partieB/matrice_seq "$N" | vers_csv local "$rep"

        # 2) OpenMP
        for t in 1 2 4; do
            OMP_NUM_THREADS=$t ./partieB/matrice_omp "$N" | vers_csv local "$rep"
        done

        # 3) MPI sur master
        for p in 1 2 4; do
            mpirun $LOCAL -np $p ./partieB/matrice_mpi "$N" 2>&1 | vers_csv local "$rep"
        done

        # 4) Hybride sur master : 1x4, 2x2, 4x1
        #    -x OMP_NUM_THREADS transmet la variable à tous les processus
        for cfg in "1 4" "2 2" "4 1"; do
            set -- $cfg
            OMP_NUM_THREADS=$2 mpirun $LOCAL -x OMP_NUM_THREADS -np $1 \
                ./partieB/matrice_hybride "$N" 2>&1 | vers_csv local "$rep"
        done

        # 5) MPI sur les 3 VM
        mpirun $CLUSTER --map-by node -np 3 ./partieB/matrice_mpi "$N" 2>&1 | vers_csv cluster "$rep"
        mpirun $CLUSTER               -np 6 ./partieB/matrice_mpi "$N" 2>&1 | vers_csv cluster "$rep"
    done
    echo "N=$N : fait"
done

echo "Lignes en ERREUR ou NA (doit être vide) :"
grep -E ',(ERREUR|NA)$' "$CSV" || echo "  aucune"
echo "Mesures brutes enregistrées dans $CSV ($(($(wc -l < "$CSV") - 1)) lignes)"
