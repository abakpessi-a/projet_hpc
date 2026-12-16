/* =====================================================================
 * matrice_hybride.c — Partie B.4 : produit matriciel, MPI + OpenMP
 *
 * Deux niveaux de parallélisme :
 *   - MPI    : entre processus (mémoire distribuée), même découpage en
 *              blocs de lignes que matrice_mpi.c ;
 *   - OpenMP : à l'intérieur de chaque processus (mémoire partagée), les
 *              lignes du bloc local sont réparties entre les threads.
 *
 * Niveau de support des threads : MPI_THREAD_FUNNELED
 *   « le programme a plusieurs threads, mais SEUL le thread principal
 *   fait des appels MPI ». C'est exactement notre cas : toutes les
 *   communications sont faites HORS des régions parallèles. On demande
 *   ce niveau avec MPI_Init_thread et on VÉRIFIE le niveau réellement
 *   fourni (provided) : s'il est inférieur, on arrête proprement.
 *
 * Compilation : mpicc -O2 -fopenmp matrice_hybride.c -o matrice_hybride -lm
 * Exécution   : OMP_NUM_THREADS=2 mpirun -np 2 ./matrice_hybride 512
 * ===================================================================== */
#include <mpi.h>
#include <omp.h>
#include "matrice_commun.h"

int main(int argc, char **argv)
{
    int rank, size, provided;

    /* Demande du niveau FUNNELED + vérification du niveau obtenu.
     * Ordre des niveaux : SINGLE < FUNNELED < SERIALIZED < MULTIPLE. */
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0)
            fprintf(stderr, "Erreur : MPI ne fournit que le niveau %d "
                            "(FUNNELED requis)\n", provided);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    long N = (argc > 1) ? atol(argv[1]) : 4;
    if (N <= 0) {
        if (rank == 0) fprintf(stderr, "Usage : mpirun -np P %s N\n", argv[0]);
        MPI_Finalize(); return 1;
    }

    /* Nombre réel de threads par processus */
    int nthreads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        nthreads = omp_get_num_threads();
    }
    if (rank == 0)
        printf("Hybride : %d processus MPI x %d threads OpenMP, niveau fourni = %s\n",
               size, nthreads,
               provided == MPI_THREAD_MULTIPLE   ? "MULTIPLE" :
               provided == MPI_THREAD_SERIALIZED ? "SERIALIZED" : "FUNNELED");

    /* --- Même répartition des lignes que la version MPI --- */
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

    double *A = NULL, *C = NULL;
    double *B = alloc_mat(N, N);
    double *a = alloc_mat(mes_lignes, N);
    double *c = alloc_mat(mes_lignes, N);
    if (rank == 0) {
        A = alloc_mat(N, N); C = alloc_mat(N, N);
        init_matrices(A, B, N);
    }

    /* Échauffement : le calcul chronométré est exécuté DEUX fois et seule
     * la seconde est mesurée. La première « réveille » le processeur
     * (fréquence, vCPU de la VM), remplit les caches et provoque les
     * défauts de page de la première écriture dans C. Sans elle, les
     * premières mesures des petites tailles étaient anormalement lentes. */
    double t_local = 0.0, t_max;
    for (int essai = 0; essai < 2; essai++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        /* ---- Communications : thread principal, HORS région parallèle ---- */
        MPI_Scatterv(A, counts, displs, MPI_DOUBLE,
                     a, counts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(B, (int)(N * N), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        /* ---- Calcul : les threads se partagent les lignes locales ----
         * Aucun appel MPI ici. La fin de la boucle « parallel for »
         * comporte une barrière implicite : toutes les lignes sont
         * calculées avant que le thread principal ne passe au Gatherv. */
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < mes_lignes; i++)
            produit_lignes(&a[i * N], B, &c[i * N], 1, N);

        /* ---- Communications : de nouveau hors région parallèle ---- */
        MPI_Gatherv(c, counts[rank], MPI_DOUBLE,
                    C, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        t_local = MPI_Wtime() - t0;
    }
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        afficher("C = A x B", C, N);
        double err; int v = verifier(C, N, &err);
        printf("RESULT partie=B version=hybride N=%ld procs=%d threads=%d temps=%.9f "
               "err=%.3e verif=%s\n", N, size, nthreads, t_max, err, texte_verif(v));
        free(A); free(C);
    }
    free(B); free(a); free(c); free(counts); free(displs);
    MPI_Finalize();
    return 0;
}
