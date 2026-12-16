/* =====================================================================
 * matrice_mpi.c — Partie B.3 : produit matriciel, version MPI
 *
 * Décomposition par blocs de LIGNES (mémoire distribuée) :
 *   1. MPI_Scatterv : le rang 0 distribue des blocs de lignes de A
 *      (blocs de tailles différentes si N n'est pas divisible par P) ;
 *   2. MPI_Bcast    : B est diffusée en entier à tous les rangs
 *      (chaque ligne de C a besoin de TOUTE la matrice B) ;
 *   3. chaque rang calcule SES lignes de C — le rang 0 compris :
 *      « tous les rangs participent au calcul » ;
 *   4. MPI_Gatherv  : le rang 0 rassemble les blocs de C.
 *
 * Volume communiqué : A et C (N² chacune) une fois, B (N²) vers chacun
 * des P-1 autres rangs ; le calcul, lui, coûte 2N³ opérations. Le
 * rapport calcul / communication grandit avec N : c'est pourquoi le
 * parallélisme devient rentable ici, contrairement à la partie A.
 *
 * Compilation : mpicc -O2 matrice_mpi.c -o matrice_mpi -lm
 * Exécution   : mpirun -np 4 ./matrice_mpi 512
 * ===================================================================== */
#include <mpi.h>
#include "matrice_commun.h"

int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long N = (argc > 1) ? atol(argv[1]) : 4;
    if (N <= 0) {
        if (rank == 0) fprintf(stderr, "Usage : mpirun -np P %s N\n", argv[0]);
        MPI_Finalize(); return 1;
    }

    /* --- Répartition des lignes : base = N/P, les « reste » premiers
     *     rangs reçoivent une ligne de plus. counts et displs sont en
     *     NOMBRE DE DOUBLES (lignes × N), comme l'attend Scatterv. --- */
    int *counts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));
    long base = N / size, reste = N % size, debut = 0;
    for (int r = 0; r < size; r++) {
        long nl = base + (r < reste ? 1 : 0);
        counts[r] = (int)(nl * N);
        displs[r] = (int)(debut * N);
        debut += nl;
    }
    long mes_lignes = counts[rank] / N;

    /* --- Allocation : matrices complètes au rang 0 seulement ;
     *     chaque rang a ses lignes de A et C, et B en entier. --- */
    double *A = NULL, *C = NULL;
    double *B = alloc_mat(N, N);
    double *a = alloc_mat(mes_lignes, N);
    double *c = alloc_mat(mes_lignes, N);
    if (rank == 0) {
        A = alloc_mat(N, N); C = alloc_mat(N, N);
        init_matrices(A, B, N);                  /* hors chronométrage */
    }

    /* Échauffement : le calcul chronométré est exécuté DEUX fois et seule
     * la seconde est mesurée. La première « réveille » le processeur
     * (fréquence, vCPU de la VM), remplit les caches et provoque les
     * défauts de page de la première écriture dans C. Sans elle, les
     * premières mesures des petites tailles étaient anormalement lentes. */
    double t_local = 0.0, t_max;
    for (int essai = 0; essai < 2; essai++) {
        MPI_Barrier(MPI_COMM_WORLD);             /* départ commun */
        double t0 = MPI_Wtime();

        MPI_Scatterv(A, counts, displs, MPI_DOUBLE,
                     a, counts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(B, (int)(N * N), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        produit_lignes(a, B, c, mes_lignes, N);  /* calcul local */

        MPI_Gatherv(c, counts[rank], MPI_DOUBLE,
                    C, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        t_local = MPI_Wtime() - t0;
    }
    /* Temps retenu = celui du rang le plus lent */
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        afficher("C = A x B", C, N);
        double err; int v = verifier(C, N, &err);
        printf("RESULT partie=B version=mpi N=%ld procs=%d threads=1 temps=%.9f "
               "err=%.3e verif=%s\n", N, size, t_max, err, texte_verif(v));
        free(A); free(C);
    }
    free(B); free(a); free(c); free(counts); free(displs);
    MPI_Finalize();
    return 0;
}
