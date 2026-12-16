#!/bin/bash
# =====================================================================
# run_partieC.sh — Partie C : campagne de mesures OpenMP (sur master seul)
#
#   C.1 : omp_carres  -> N = 10^6 et 10^7
#   C.2 : omp_somme   -> N = 10^4, 10^5 et 10^6 (tailles de l'énoncé)
#   Threads : 1, 2, 4, 8, choisis par la variable OMP_NUM_THREADS
#             (le code n'est jamais modifié). 8 threads > 4 vCPU :
#             surcharge volontaire, pour la discussion.
#   Chaque configuration est exécutée NREP = 5 fois (médiane ensuite).
#
# Les programmes écrivent des lignes « RESULT clé=valeur ... » ;
# ce script les convertit en lignes CSV.
#
# Usage (sur master, depuis /cluster/projet_hpc) :
#   bash scripts/run_partieC.sh
# =====================================================================
set -u
cd "$(dirname "$0")/.."

NREP=5
THREADS="1 2 4 8"
CSV=resultats/bruts/partieC.csv
mkdir -p resultats/bruts

# Même niveau d'optimisation que pour toutes les autres versions
gcc -O2 -fopenmp partieC/omp_carres.c -o partieC/omp_carres || exit 1
gcc -O2 -fopenmp partieC/omp_somme.c  -o partieC/omp_somme  || exit 1

echo "partie,version,N,threads,rep,temps_s,verif" > "$CSV"

# Convertit "RESULT partie=C1 version=static N=.. threads=.. temps=.. verif=OK"
# en "C1,static,N,threads,rep,temps,OK"
vers_csv() {   # $1 = numéro de répétition ; lit la sortie du programme sur stdin
    grep '^RESULT' | awk -v rep="$1" '{
        for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
        print v["partie"] "," v["version"] "," v["N"] "," v["threads"] "," \
              rep "," v["temps"] "," v["verif"]
    }'
}

for p in $THREADS; do
    export OMP_NUM_THREADS=$p
    for rep in $(seq 1 $NREP); do
        for N in 1000000 10000000; do
            ./partieC/omp_carres "$N" | vers_csv "$rep" >> "$CSV"
        done
        for N in 10000 100000 1000000; do
            ./partieC/omp_somme "$N" | vers_csv "$rep" >> "$CSV"
        done
    done
    echo "OMP_NUM_THREADS=$p : fait"
done

# Contrôle : seules race/private/firstprivate doivent être en ERREUR
echo "Versions correctes en ERREUR (doit être vide) :"
grep ERREUR "$CSV" | grep -v -E ',(race|private|firstprivate),' || echo "  aucune"
echo "Mesures brutes enregistrées dans $CSV ($(($(wc -l < "$CSV") - 1)) lignes)"
