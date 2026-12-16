/* =====================================================================
 * matrice_seq.c — Partie B.1 : produit matriciel C = A × B, SÉQUENTIEL
 *
 * Version de référence :
 *   - son temps est T1 pour l'accélération S = T1 / Tp ;
 *   - son résultat est enregistré dans ref/C_ref_<N>.bin pour vérifier
 *     les trois autres versions.
 *
 * Compilation : gcc -O2 -fopenmp matrice_seq.c -o matrice_seq -lm
 *   (-fopenmp seulement pour omp_get_wtime, imposé par le protocole)
 * Exécution   : ./matrice_seq 512
 * ===================================================================== */
#include <omp.h>
#include "matrice_commun.h"

int main(int argc, char **argv)
{
    long N = (argc > 1) ? atol(argv[1]) : 4;
    if (N <= 0) { fprintf(stderr, "Usage : %s N\n", argv[0]); return 1; }

    double *A = alloc_mat(N, N), *B = alloc_mat(N, N), *C = alloc_mat(N, N);
    init_matrices(A, B, N);                       /* hors chronométrage */

    /* Échauffement : le calcul chronométré est exécuté DEUX fois et seule
     * la seconde est mesurée. La première « réveille » le processeur
     * (fréquence, vCPU de la VM), remplit les caches et provoque les
     * défauts de page de la première écriture dans C. Sans elle, les
     * premières mesures des petites tailles étaient anormalement lentes. */
    double t0 = 0.0, t1 = 0.0;
    for (int essai = 0; essai < 2; essai++) {
        t0 = omp_get_wtime();
        produit_lignes(A, B, C, N, N);            /* toutes les lignes  */
        t1 = omp_get_wtime();
    }

    afficher("A", A, N); afficher("B", B, N); afficher("C = A x B", C, N);

    /* La version séquentielle EST la référence : on l'enregistre. */
    if (!ecrire_ref(C, N))
        fprintf(stderr, "Attention : impossible d'écrire la référence "
                        "(le dossier ref/ existe-t-il ?)\n");

    printf("RESULT partie=B version=seq N=%ld procs=1 threads=1 temps=%.9f "
           "err=0 verif=OK\n", N, t1 - t0);
    free(A); free(B); free(C);
    return 0;
}
