/* =====================================================================
 * ps_mpi_scatterv.c — Partie A, question 5
 * Produit scalaire avec communications COLLECTIVES : MPI_Scatterv + MPI_Reduce
 *
 * Même découpage que la version Send/Recv, pour que la comparaison soit
 * équitable :
 *   - le rang 0 (master) reçoit un bloc VIDE (counts[0] = 0) : il ne
 *     calcule pas, comme dans le modèle Master/Worker ;
 *   - les rangs 1..P-1 (workers) se partagent les N éléments, les
 *     « reste » premiers recevant un élément de plus.
 *
 * Différences avec ps_mpi_sendrecv.c :
 *   - UN appel MPI_Scatterv par vecteur remplace la boucle de MPI_Send
 *     (et les MPI_Recv des workers) ;
 *   - UN appel MPI_Reduce(MPI_SUM) remplace la boucle de MPI_Recv +
 *     l'addition faite à la main par le master.
 *   Ces collectives sont des appels que TOUS les rangs exécutent ;
 *   la bibliothèque MPI choisit l'algorithme (par ex. en arbre) pour
 *   les réaliser efficacement.
 *
 * « v » de Scatterv : les blocs peuvent avoir des tailles différentes.
 *   counts[r] = nombre d'éléments envoyés au rang r
 *   displs[r] = indice, dans A, du premier élément envoyé au rang r
 *
 * Compilation : mpicc -O2 ps_mpi_scatterv.c -o ps_mpi_scatterv
 * Exécution   : mpirun -np 5 ./ps_mpi_scatterv 100   (rang 0 + 4 workers)
 * ===================================================================== */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <mpi.h>

int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long N = (argc > 1) ? atol(argv[1]) : 100;
    int nw = size - 1;                       /* nombre de workers */
    if (nw < 1 || N <= 0) {
        if (rank == 0)
            fprintf(stderr, "Usage : mpirun -np P %s N  (P >= 2, N > 0)\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* --- Tableaux counts / displs ---
     * Chaque rang les calcule lui-même (calcul identique et très léger),
     * ce qui évite de les communiquer. Seul le rang 0 en a besoin pour
     * Scatterv, mais chaque rang y lit sa propre taille counts[rank]. */
    int *counts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));
    long base = N / nw, reste = N % nw;
    counts[0] = 0;                           /* master : bloc vide */
    displs[0] = 0;
    for (int r = 1; r < size; r++) {
        counts[r] = (int)(base + ((r - 1) < reste ? 1 : 0));
        displs[r] = displs[r - 1] + counts[r - 1];
    }
    int ma_taille = counts[rank];

    /* --- Données ---
     * Le rang 0 alloue et initialise les vecteurs complets (hors chrono).
     * Chaque rang alloue un tampon local de la taille de SON bloc
     * (au moins 1 élément pour éviter malloc(0)). */
    int *A = NULL, *B = NULL;
    if (rank == 0) {
        A = malloc(N * sizeof(int));
        B = malloc(N * sizeof(int));
        if (!A || !B) { fprintf(stderr, "Erreur malloc\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (long i = 0; i < N; i++) { A[i] = (int)(i + 1); B[i] = 2; }
    }
    int *a = malloc((ma_taille > 0 ? ma_taille : 1) * sizeof(int));
    int *b = malloc((ma_taille > 0 ? ma_taille : 1) * sizeof(int));

    MPI_Barrier(MPI_COMM_WORLD);             /* départ commun du chrono */
    double t0 = MPI_Wtime();

    /* --- Distribution : un appel collectif par vecteur ---
     * Arguments côté émetteur (A, counts, displs) : lus seulement au rang 0.
     * Arguments côté récepteur (a, ma_taille) : utilisés par chaque rang. */
    MPI_Scatterv(A, counts, displs, MPI_INT, a, ma_taille, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(B, counts, displs, MPI_INT, b, ma_taille, MPI_INT, 0, MPI_COMM_WORLD);

    /* --- Calcul local (le rang 0 a ma_taille = 0 : la boucle ne tourne pas) --- */
    int64_t partielle = 0;
    for (int i = 0; i < ma_taille; i++)
        partielle += (int64_t)a[i] * (int64_t)b[i];

    /* --- Réduction : S = somme des partielles, résultat au rang 0 --- */
    int64_t S = 0;
    MPI_Reduce(&partielle, &S, 1, MPI_INT64_T, MPI_SUM, 0, MPI_COMM_WORLD);

    double t_local = MPI_Wtime() - t0;

    /* --- Affichages (hors chrono) --- */
    if (rank != 0) {
        char machine[MPI_MAX_PROCESSOR_NAME]; int len;
        MPI_Get_processor_name(machine, &len);
        if (ma_taille > 0)
            printf("[Worker %d sur %s] indices %d-%d, taille du bloc = %d, "
                   "somme partielle = %" PRId64 "\n", rank, machine,
                   displs[rank], displs[rank] + ma_taille - 1, ma_taille, partielle);
        else
            printf("[Worker %d sur %s] bloc vide, somme partielle = 0\n", rank, machine);
    }

    /* Temps retenu = maximum des temps de tous les rangs */
    double t_max;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int64_t attendu = (int64_t)N * (N + 1);
        printf("[Master] S = %" PRId64 " (attendu %" PRId64 ") -> %s\n",
               S, attendu, S == attendu ? "OK" : "ERREUR");
        printf("RESULT version=scatterv N=%ld procs=%d workers=%d temps=%.9f\n",
               N, size, nw, t_max);
        free(A); free(B);
    }

    free(a); free(b); free(counts); free(displs);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
