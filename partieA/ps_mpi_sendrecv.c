/* =====================================================================
 * ps_mpi_sendrecv.c — Partie A, questions 2 et 3
 * Produit scalaire en modèle MASTER / WORKER avec MPI_Send / MPI_Recv
 *
 * Rôles :
 *   - rang 0        = MASTER : possède A et B, distribue les blocs,
 *                     collecte les sommes partielles, calcule S.
 *   - rangs 1..P-1  = WORKERS : reçoivent un bloc de A et de B,
 *                     calculent leur somme partielle, la renvoient.
 *   Le master ne calcule pas (c'est le modèle demandé).
 *
 * Généralisation (question 3) :
 *   - nombre de workers quelconque : nw = P - 1 (P = nb de processus) ;
 *   - N quelconque : on répartit le RESTE r = N % nw en donnant un
 *     élément de plus aux r premiers workers. Les tailles de blocs
 *     diffèrent donc d'au plus 1 (équilibrage optimal).
 *   - sommes et produits en int64_t.
 *
 * Mesure du temps (protocole) :
 *   MPI_Barrier pour partir tous ensemble, chronométrage MPI_Wtime de la
 *   distribution + calcul + collecte (communications incluses), puis
 *   MAXIMUM des temps de tous les rangs avec MPI_Reduce(MPI_MAX).
 *   L'initialisation des vecteurs est exclue.
 *
 * Compilation : mpicc -O2 ps_mpi_sendrecv.c -o ps_mpi_sendrecv
 * Exécution   : mpirun -np 5 ./ps_mpi_sendrecv 100      (1 master + 4 workers)
 * ===================================================================== */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <mpi.h>

/* Étiquettes (tags) des messages : elles permettent au récepteur de
 * distinguer les différents types de messages venant d'un même émetteur. */
#define TAG_INFO   0   /* {indice de début, taille du bloc} */
#define TAG_A      1   /* bloc du vecteur A                 */
#define TAG_B      2   /* bloc du vecteur B                 */
#define TAG_SOMME  3   /* somme partielle renvoyée          */

int main(int argc, char **argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Tous les rangs lisent N sur la ligne de commande (mpirun transmet
     * les mêmes arguments à chaque processus). */
    long N = (argc > 1) ? atol(argv[1]) : 100;
    int nw = size - 1;                       /* nombre de workers */

    if (nw < 1 || N <= 0) {
        if (rank == 0)
            fprintf(stderr, "Usage : mpirun -np P %s N  (P >= 2, N > 0)\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    double t_local = 0.0;                    /* temps mesuré par ce rang */

    if (rank == 0) {
        /* =========================== MASTER =========================== */

        /* Allocation + initialisation : HORS chronométrage */
        int *A = malloc(N * sizeof(int));
        int *B = malloc(N * sizeof(int));
        if (!A || !B) { fprintf(stderr, "Erreur malloc\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (long i = 0; i < N; i++) { A[i] = (int)(i + 1); B[i] = 2; }

        MPI_Barrier(MPI_COMM_WORLD);         /* départ commun du chrono */
        double t0 = MPI_Wtime();

        /* --- Distribution des blocs ---
         * base  = taille minimale d'un bloc
         * reste = éléments en trop, donnés un par un aux premiers workers */
        long base  = N / nw;
        long reste = N % nw;
        long debut = 0;
        for (int w = 1; w <= nw; w++) {
            long taille = base + ((w - 1) < reste ? 1 : 0);
            long info[2] = { debut, taille };
            /* 1) on annonce le bloc, 2) on envoie les données.
             * &A[debut] : adresse du premier élément du bloc, aucune copie. */
            MPI_Send(info,      2,          MPI_LONG, w, TAG_INFO, MPI_COMM_WORLD);
            MPI_Send(&A[debut], (int)taille, MPI_INT,  w, TAG_A,    MPI_COMM_WORLD);
            MPI_Send(&B[debut], (int)taille, MPI_INT,  w, TAG_B,    MPI_COMM_WORLD);
            debut += taille;
        }

        /* --- Collecte des sommes partielles ---
         * MPI_ANY_SOURCE : on traite les réponses dans l'ordre où elles
         * arrivent, sans attendre un worker lent. L'addition d'entiers
         * étant exacte et commutative, le résultat ne dépend pas de l'ordre. */
        int64_t S = 0;
        for (int k = 0; k < nw; k++) {
            int64_t partielle;
            MPI_Recv(&partielle, 1, MPI_INT64_T, MPI_ANY_SOURCE, TAG_SOMME,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            S += partielle;
        }

        t_local = MPI_Wtime() - t0;

        /* Vérification (hors chrono) */
        int64_t attendu = (int64_t)N * (N + 1);
        printf("[Master] S = %" PRId64 " (attendu %" PRId64 ") -> %s\n",
               S, attendu, S == attendu ? "OK" : "ERREUR");

        free(A); free(B);
    } else {
        /* =========================== WORKER =========================== */
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        /* Réception de la description du bloc, puis des données.
         * Le worker n'alloue QUE la taille de son bloc : c'est l'intérêt
         * de la mémoire distribuée (chaque nœud ne stocke qu'une partie). */
        long info[2];
        MPI_Recv(info, 2, MPI_LONG, 0, TAG_INFO, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        long debut = info[0], taille = info[1];

        int *a = malloc((taille > 0 ? taille : 1) * sizeof(int));
        int *b = malloc((taille > 0 ? taille : 1) * sizeof(int));
        MPI_Recv(a, (int)taille, MPI_INT, 0, TAG_A, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(b, (int)taille, MPI_INT, 0, TAG_B, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        /* Somme partielle en 64 bits */
        int64_t partielle = 0;
        for (long i = 0; i < taille; i++)
            partielle += (int64_t)a[i] * (int64_t)b[i];

        MPI_Send(&partielle, 1, MPI_INT64_T, 0, TAG_SOMME, MPI_COMM_WORLD);
        t_local = MPI_Wtime() - t0;

        /* Affichage demandé (question 2) : rang, taille du bloc, somme.
         * Fait APRÈS l'envoi pour ne pas retarder le master. */
        char machine[MPI_MAX_PROCESSOR_NAME]; int len;
        MPI_Get_processor_name(machine, &len);
        if (taille > 0)
            printf("[Worker %d sur %s] indices %ld-%ld, taille du bloc = %ld, "
                   "somme partielle = %" PRId64 "\n",
                   rank, machine, debut, debut + taille - 1, taille, partielle);
        else   /* cas N < nombre de workers : certains n'ont rien à faire */
            printf("[Worker %d sur %s] bloc vide (N < nombre de workers), "
                   "somme partielle = 0\n", rank, machine);
        free(a); free(b);
    }

    /* Temps retenu = maximum sur tous les rangs (le plus lent fixe la durée) */
    double t_max;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("RESULT version=sendrecv N=%ld procs=%d workers=%d temps=%.9f\n",
               N, size, nw, t_max);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
