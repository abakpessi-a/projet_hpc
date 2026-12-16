#!/bin/bash
# =====================================================================
# demos_soutenance.sh — Démonstrations en direct pour la soutenance
#
# Chaque démo affiche son titre, ce que l'on doit observer, puis lance
# la commande. Le script attend « Entrée » entre deux démos, ce qui
# laisse le temps de commenter devant le jury.
#
# Usage (sur master, depuis /cluster/projet_hpc, les 3 VM allumées) :
#   bash scripts/demos_soutenance.sh        # toutes les démos
#   bash scripts/demos_soutenance.sh 7      # une seule démo (numéro)
#
# Prérequis : les programmes ont été compilés par run_partieA/B/C.sh
# (le script recompile de toute façon, en quelques secondes).
# =====================================================================
set -u
cd "$(dirname "$0")/.."
export REF_DIR=partieB/ref          # fichiers de référence de la partie B
CLUSTER="--hostfile hosts --map-by node"
LOCAL="--host master:4 --bind-to none"
SEULE="${1:-}"                      # numéro de démo demandé (optionnel)

# ---- Compilation (mêmes options que les campagnes de mesure) ----
gcc   -O2 -fopenmp partieA/ps_seq.c          -o partieA/ps_seq          || exit 1
# variante 32 bits, uniquement pour montrer le dépassement de capacité
gcc   -O2 -fopenmp -fwrapv -DSOMME_32 partieA/ps_seq.c -o partieA/ps_seq32 || exit 1
mpicc -O2          partieA/ps_mpi_sendrecv.c -o partieA/ps_mpi_sendrecv || exit 1
mpicc -O2          partieA/ps_mpi_scatterv.c -o partieA/ps_mpi_scatterv || exit 1
gcc   -O2 -fopenmp partieB/matrice_seq.c     -o partieB/matrice_seq     -lm || exit 1
gcc   -O2 -fopenmp partieB/matrice_omp.c     -o partieB/matrice_omp     -lm || exit 1
mpicc -O2          partieB/matrice_mpi.c     -o partieB/matrice_mpi     -lm || exit 1
mpicc -O2 -fopenmp partieB/matrice_hybride.c -o partieB/matrice_hybride -lm || exit 1
gcc   -O2 -fopenmp partieC/omp_carres.c      -o partieC/omp_carres      || exit 1
gcc   -O2 -fopenmp partieC/omp_somme.c       -o partieC/omp_somme       || exit 1
mkdir -p "$REF_DIR"

# demo NUM "Titre" "Ce qu'il faut observer" commande...
demo() {
    local num="$1" titre="$2" attendu="$3"; shift 3
    if [ -n "$SEULE" ] && [ "$SEULE" != "$num" ]; then return; fi
    echo
    echo "=================================================================="
    echo " Démo $num — $titre"
    echo " À observer : $attendu"
    echo " Commande   : $*"
    echo "=================================================================="
    "$@"
    if [ -z "$SEULE" ]; then read -r -p "  [Entrée] pour continuer... " _; fi
}

# ---------------------------- Cluster -------------------------------
demo 1 "Le cluster répond" \
  "un processus sur chacune des 3 VM : master, node1, node2" \
  mpirun $CLUSTER -np 3 hostname

# ---------------------------- Partie A ------------------------------
demo 2 "Exemple de l'énoncé : N = 100, 4 workers (Send/Recv)" \
  "blocs de 25, sommes 650 / 1900 / 3150 / 4400, total 10100 OK" \
  mpirun $CLUSTER --oversubscribe -np 5 ./partieA/ps_mpi_sendrecv 100

demo 3 "N non divisible : N = 10, 3 workers" \
  "tailles 4, 3, 3 : le reste va aux premiers workers" \
  mpirun $LOCAL --oversubscribe -np 4 ./partieA/ps_mpi_sendrecv 10

demo 4 "N plus petit que le nombre de workers : N = 2, 4 workers" \
  "deux workers annoncent un bloc vide, le résultat reste 6 OK" \
  mpirun $LOCAL --oversubscribe -np 5 ./partieA/ps_mpi_sendrecv 2

demo 5 "Version collective Scatterv + Reduce, même découpage" \
  "même résultat 10100 OK qu'en démo 2" \
  mpirun $CLUSTER --oversubscribe -np 5 ./partieA/ps_mpi_scatterv 100

demo 6 "Pourquoi int64 : somme sur 32 bits à la limite" \
  "N = 46340 juste ; N = 46341 dépasse 2^31 - 1 et devient négatif" \
  bash -c "./partieA/ps_seq32 46340; ./partieA/ps_seq32 46341; ./partieA/ps_seq 46341"

# ---------------------------- Partie B ------------------------------
demo 7 "Validation N = 4 : les 4 versions affichent la même matrice C" \
  "même C partout, err = 0, verif OK" \
  bash -c "./partieB/matrice_seq 4 && OMP_NUM_THREADS=2 ./partieB/matrice_omp 4 \
           && mpirun $LOCAL -np 2 ./partieB/matrice_mpi 4 \
           && OMP_NUM_THREADS=2 mpirun $LOCAL -x OMP_NUM_THREADS -np 2 ./partieB/matrice_hybride 4"

demo 8 "Niveau de support des threads MPI (hybride)" \
  "ligne « niveau fourni » : FUNNELED demandé, au moins FUNNELED fourni" \
  bash -c "OMP_NUM_THREADS=2 mpirun $LOCAL -x OMP_NUM_THREADS -np 2 ./partieB/matrice_hybride 8 | grep -i niveau"

demo 9 "Effet du placement : hybride 1 x 4, N = 512" \
  "--report-bindings montre le placement ; --bind-to core enferme les 4 threads sur 1 cœur : nettement plus lent" \
  bash -c "./partieB/matrice_seq 512 | grep RESULT; \
    echo '--- bind-to none :'; OMP_NUM_THREADS=4 mpirun --host master:4 --bind-to none --report-bindings -x OMP_NUM_THREADS -np 1 ./partieB/matrice_hybride 512 2>&1 | grep -E 'RESULT|bound|not bound'; \
    echo '--- bind-to core :'; OMP_NUM_THREADS=4 mpirun --host master:4 --bind-to core --report-bindings -x OMP_NUM_THREADS -np 1 ./partieB/matrice_hybride 512 2>&1 | grep -E 'RESULT|bound|not bound'"

demo 10 "Mesure en direct : séquentiel contre OpenMP 2 et 4 threads, N = 1024" \
  "environ 1,3 s, 0,75 s, 0,72 s : S ≈ 1,8, plafond des 2 cœurs physiques" \
  bash -c "./partieB/matrice_seq 1024 | grep RESULT; \
    for t in 2 4; do OMP_NUM_THREADS=\$t ./partieB/matrice_omp 1024 | grep RESULT; done"

# ---------------------------- Partie C ------------------------------
demo 11 "Ordonnancement : static, dynamic,1024 et dynamic (paquet de 1)" \
  "static le plus rapide ; dynamic par paquets de 1 des dizaines de fois plus lent" \
  env OMP_NUM_THREADS=4 ./partieC/omp_carres 10000000

demo 12 "Synchronisation : race, private, firstprivate, critical, atomic, reduction" \
  "race faux (≈ 1/4 du total) ; private/firstprivate laissent total à 0 ; reduction juste et rapide" \
  env OMP_NUM_THREADS=4 ./partieC/omp_somme 1000000

echo
echo "Fin des démonstrations."
