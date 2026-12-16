/* =====================================================================
 * ps_seq.c — Partie A, question 1 : produit scalaire SÉQUENTIEL
 *
 * Calcule S = somme_{i=0}^{N-1} A[i] * B[i]
 * avec l'initialisation imposée par l'énoncé : A[i] = i + 1, B[i] = 2.
 *
 * Cette version sert de RÉFÉRENCE :
 *   - pour la justesse : les versions MPI doivent donner le même S ;
 *   - pour le temps T1 utilisé dans le calcul de l'accélération S = T1 / Tp.
 *
 * Vérification analytique :
 *   S = somme 2*(i+1) = 2 * N(N+1)/2 = N(N+1)
 *   -> on connaît le résultat exact sans rien calculer, ce qui permet
 *      un contrôle automatique « OK / ERREUR ».
 *
 * Compilation : gcc -O2 -fopenmp ps_seq.c -o ps_seq
 *   (-fopenmp uniquement pour omp_get_wtime(), imposé par le protocole
 *    pour chronométrer les versions séquentielles ; aucun thread n'est créé)
 * Exécution   : ./ps_seq 1000000
 * ===================================================================== */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>    /* int64_t : entier signé garanti sur 64 bits      */
#include <inttypes.h>  /* PRId64  : format printf portable pour int64_t   */
#include <omp.h>       /* omp_get_wtime() : horloge murale haute précision */

/* Variante de DÉMONSTRATION (soutenance) : compilée avec -DSOMME_32, la
 * somme est faite sur 32 bits pour montrer le dépassement de capacité.
 *   gcc -O2 -fopenmp -fwrapv -DSOMME_32 ps_seq.c -o ps_seq32
 * (-fwrapv rend le débordement défini : la valeur « fait le tour »,
 *  au lieu d'un comportement indéfini en C.) */
#ifdef SOMME_32
typedef int32_t somme_t;
#else
typedef int64_t somme_t;   /* version normale : 64 bits */
#endif

int main(int argc, char **argv)
{
    /* ---- 1. Lecture de N sur la ligne de commande (défaut : 100) ---- */
    long N = (argc > 1) ? atol(argv[1]) : 100;
    if (N <= 0) {
        fprintf(stderr, "Usage : %s N   (N > 0)\n", argv[0]);
        return EXIT_FAILURE;
    }

    /* ---- 2. Allocation dynamique ----
     * Pour N = 1 000 000, deux tableaux de int font 8 Mo : trop pour la
     * pile (souvent limitée à 8 Mo), d'où malloc sur le tas.
     * Les éléments restent des int (« vecteurs de N entiers ») :
     * A[i] <= 1 000 000 tient largement dans 32 bits. */
    int *A = malloc(N * sizeof(int));
    int *B = malloc(N * sizeof(int));
    if (A == NULL || B == NULL) {
        fprintf(stderr, "Erreur : allocation mémoire impossible\n");
        return EXIT_FAILURE;
    }

    /* ---- 3. Initialisation (EXCLUE du chronométrage, cf. protocole) ---- */
    for (long i = 0; i < N; i++) {
        A[i] = (int)(i + 1);
        B[i] = 2;
    }

    /* ---- 4. Calcul chronométré ----
     * Pourquoi 64 bits ? Pour N = 10^6, S = N(N+1) ≈ 10^12, alors qu'un
     * int 32 bits s'arrête à 2 147 483 647 ≈ 2·10^9 : il déborderait.
     * Le cast (int64_t) AVANT la multiplication force le produit à être
     * calculé lui aussi en 64 bits (sinon il serait fait en 32 bits,
     * puis seulement converti, trop tard). */
    double t0 = omp_get_wtime();

    somme_t somme = 0;
    for (long i = 0; i < N; i++) {
        somme += (somme_t)A[i] * (somme_t)B[i];
    }

    double t1 = omp_get_wtime();

    /* ---- 5. Vérification et affichage (hors chronométrage) ---- */
    int64_t attendu = (int64_t)N * (int64_t)(N + 1);
    printf("Produit scalaire sequentiel : N = %ld\n", N);
    printf("S = %" PRId64 " (attendu %" PRId64 ") -> %s\n",
           (int64_t)somme, attendu, ((int64_t)somme == attendu) ? "OK" : "ERREUR");
    /* Ligne au format fixe, facile à extraire par les scripts de mesure */
    printf("RESULT version=seq N=%ld procs=1 temps=%.9f\n", N, t1 - t0);

    free(A);
    free(B);
    return ((int64_t)somme == attendu) ? EXIT_SUCCESS : EXIT_FAILURE;
}
