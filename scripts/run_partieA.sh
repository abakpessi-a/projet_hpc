#!/bin/bash
# =====================================================================
# run_partieA.sh — Partie A, question 4 : campagne de mesures
#
# Compile les 3 versions, puis exécute chaque configuration NREP fois
# (protocole : au moins 5 mesures, on retiendra la médiane).
#   - versions  : seq, sendrecv (MPI_Send/Recv), scatterv (Scatterv/Reduce)
#   - tailles   : N = 100, 10 000, 100 000, 1 000 000
#   - workers   : 1, 2, 4   (=> 2, 3, 5 processus MPI, master inclus)
#   - placement : "local"   = tous les processus sur master (mémoire partagée)
#                 "cluster" = processus répartis sur les 3 VM (--map-by node)
#
# Toutes les mesures BRUTES sont écrites dans un fichier CSV ;
# les médianes, accélérations et courbes seront calculées ensuite.
#
# Usage (sur master, depuis /cluster/projet_hpc) :
#   bash scripts/run_partieA.sh
# =====================================================================

set -u                                     # erreur si variable non définie
cd "$(dirname "$0")/.."                     # se placer à la racine du projet

NREP=5
TAILLES="100 10000 100000 1000000"
WORKERS="1 2 4"
HOSTS=hosts                                 # hostfile : master 4, node1 1, node2 1
CSV=resultats/bruts/partieA.csv
mkdir -p resultats/bruts

# ---- Compilation : même niveau d'optimisation -O2 pour toutes les versions ----
gcc   -O2 -fopenmp partieA/ps_seq.c          -o partieA/ps_seq          || exit 1
mpicc -O2          partieA/ps_mpi_sendrecv.c -o partieA/ps_mpi_sendrecv || exit 1
mpicc -O2          partieA/ps_mpi_scatterv.c -o partieA/ps_mpi_scatterv || exit 1

# En-tête du CSV : une ligne par exécution
echo "version,placement,N,procs,workers,rep,temps_s,verif" > "$CSV"

# Extrait le temps de la ligne "RESULT ... temps=X" et note OK/ERREUR
enregistrer() {   # $1=version $2=placement $3=N $4=procs $5=workers $6=rep $7=sortie
    local t verif
    t=$(echo "$7" | grep '^RESULT' | sed 's/.*temps=//')
    if echo "$7" | grep -q 'ERREUR' || [ -z "$t" ]; then verif=ERREUR; else verif=OK; fi
    echo "$1,$2,$3,$4,$5,$6,$t,$verif" >> "$CSV"
    [ "$verif" = OK ] || echo "  !! $1 $2 N=$3 procs=$4 : $verif"
}

# ---- 1) Référence séquentielle ----
for N in $TAILLES; do
    for rep in $(seq 1 $NREP); do
        out=$(./partieA/ps_seq "$N")
        enregistrer seq local "$N" 1 0 "$rep" "$out"
    done
    echo "seq N=$N : fait"
done

# ---- 2) Versions MPI ----
for placement in local cluster; do
    if [ "$placement" = local ]; then
        # Tous les processus sur master. Avec 4 workers il faut 5 processus
        # pour 4 vCPU : --oversubscribe l'autorise (à signaler dans le rapport).
        OPTS="--host master:5 --oversubscribe"
    else
        # Processus distribués en tourniquet : master, node1, node2, master...
        OPTS="--hostfile $HOSTS --map-by node"
    fi
    for version in sendrecv scatterv; do
        for nw in $WORKERS; do
            np=$((nw + 1))
            for N in $TAILLES; do
                for rep in $(seq 1 $NREP); do
                    out=$(mpirun $OPTS -np $np ./partieA/ps_mpi_$version "$N" 2>&1)
                    enregistrer "$version" "$placement" "$N" "$np" "$nw" "$rep" "$out"
                done
            done
            echo "$version $placement workers=$nw : fait"
        done
    done
done

echo "Mesures brutes enregistrées dans $CSV ($(($(wc -l < "$CSV") - 1)) lignes)"
