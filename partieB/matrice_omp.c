/* =====================================================================
 * matrice_omp.c — Partie B.2 : produit matriciel, version OpenMP
 *
 * On parallélise la boucle sur les LIGNES de C : chaque thread calcule
 * un paquet de lignes complètes. Pourquoi les lignes ?
 *   - les lignes de C sont indépendantes : aucun thread n'écrit dans la
 *     même case qu'un autre => aucune synchronisation nécessaire ;
 *   - le grain est gros (une ligne = N² opérations) : le coût de gestion
 *     des threads est négligeable devant le calcul ;
 *   - schedule(static) : toutes les lignes coûtent pareil, un découpage
 *     fixé à l'avance est optimal (cf. partie C.1).
 *
 * Compilation : gcc -O2 -fopenmp matrice_omp.c -o matrice_omp -lm
 * Exécution   : OMP_NUM_THREADS=4 ./matrice_omp 512
 * ===================================================================== */
#include <omp.h>
#include "matrice_commun.h"

int main(int argc, char **argv)
{
    long N = (argc > 1) ? atol(argv[1]) : 4;
    if (N <= 0) { fprintf(stderr, "Usage : %s N\n", argv[0]); return 1; }

    double *A = alloc_mat(N, N), *B = alloc_mat(N, N), *C = alloc_mat(N, N);
    init_matrices(A, B, N);

    int nthreads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        nthreads = omp_get_num_threads();       /* nombre réel de threads */
    }

    /* Échauffement : le calcul chronométré est exécuté DEUX fois et seule
     * la seconde est mesurée. La première « réveille » le processeur
     * (fréquence, vCPU de la VM), remplit les caches et provoque les
     * défauts de page de la première écriture dans C. Sans elle, les
     * premières mesures des petites tailles étaient anormalement lentes. */
    double t0 = 0.0, t1 = 0.0;
    for (int essai = 0; essai < 2; essai++) {
        t0 = omp_get_wtime();
        /* Chaque itération i appelle le noyau commun sur UNE ligne :
         * &A[i*N] et &C[i*N] pointent sur la ligne i. B est partagée en
         * lecture seule par tous les threads. */
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < N; i++)
            produit_lignes(&A[i * N], B, &C[i * N], 1, N);
        t1 = omp_get_wtime();
    }

    afficher("C = A x B", C, N);
    double err; int v = verifier(C, N, &err);
    printf("RESULT partie=B version=omp N=%ld procs=1 threads=%d temps=%.9f "
           "err=%.3e verif=%s\n", N, nthreads, t1 - t0, err, texte_verif(v));
    free(A); free(B); free(C);
    return 0;
}
