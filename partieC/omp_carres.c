/* =====================================================================
 * omp_carres.c — Partie C.1 : parallélisation d'une boucle avec OpenMP
 *
 * 1. Tableau de N entiers pseudo-aléatoires dans [0, 100], graine FIXE
 *    (mêmes données à chaque exécution => résultats reproductibles).
 * 2. Fonction qui remplace chaque élément par son carré.
 * 3. Boucle parallélisée avec « omp parallel for » ; on affiche le nombre
 *    RÉEL de threads obtenus dans la région parallèle.
 * 4. Le nombre de threads se choisit SANS modifier le code :
 *        OMP_NUM_THREADS=4 ./omp_carres 1000000
 * 5. Comparaison des politiques d'ordonnancement :
 *      - schedule(static)       : itérations découpées à l'avance en
 *                                 blocs égaux, un bloc par thread ;
 *      - schedule(dynamic)      : chaque thread prend 1 itération à la
 *                                 fois dans une file commune (chunk = 1
 *                                 par défaut) => beaucoup de synchronisation ;
 *      - schedule(dynamic,1024) : variante dynamique par paquets de 1024,
 *                                 pour montrer l'effet de la taille de chunk.
 *
 * Chaque version repart du tableau INITIAL (copie avant chaque essai),
 * et le résultat est comparé à une version séquentielle de référence.
 *
 * Compilation : gcc -O2 -fopenmp omp_carres.c -o omp_carres
 * Exécution   : OMP_NUM_THREADS=4 ./omp_carres 1000000
 * ===================================================================== */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define GRAINE 42   /* graine fixe : même tableau à chaque exécution */

/* --- Versions de la fonction « carré » ---
 * Le carré d'un entier <= 100 vaut au plus 10 000 : un int suffit. */

static void carres_seq(int *t, long n)
{
    for (long i = 0; i < n; i++)
        t[i] = t[i] * t[i];
}

static void carres_static(int *t, long n)
{
    /* Thread k reçoit le k-ième bloc contigu d'environ n/p itérations. */
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++)
        t[i] = t[i] * t[i];
}

static void carres_dynamic(int *t, long n)
{
    /* Chaque thread réclame une itération à la fois à un compteur partagé. */
    #pragma omp parallel for schedule(dynamic)
    for (long i = 0; i < n; i++)
        t[i] = t[i] * t[i];
}

static void carres_dynamic_chunk(int *t, long n)
{
    /* Même principe, mais par paquets de 1024 itérations : 1024 fois
     * moins de prises dans la file commune. */
    #pragma omp parallel for schedule(dynamic, 1024)
    for (long i = 0; i < n; i++)
        t[i] = t[i] * t[i];
}

/* Applique une version sur une COPIE du tableau initial, mesure le temps
 * et vérifie le résultat par rapport à la référence séquentielle. */
static void essai(const char *nom, void (*f)(int *, long),
                  const int *init, const int *ref, int *travail,
                  long n, int nthreads)
{
    memcpy(travail, init, n * sizeof(int));     /* hors chronométrage */
    double t0 = omp_get_wtime();
    f(travail, n);
    double t1 = omp_get_wtime();
    int ok = (memcmp(travail, ref, n * sizeof(int)) == 0);
    printf("RESULT partie=C1 version=%s N=%ld threads=%d temps=%.9f verif=%s\n",
           nom, n, nthreads, t1 - t0, ok ? "OK" : "ERREUR");
}

int main(int argc, char **argv)
{
    long N = (argc > 1) ? atol(argv[1]) : 1000000;
    if (N <= 0) { fprintf(stderr, "Usage : %s N\n", argv[0]); return 1; }

    int *init = malloc(N * sizeof(int));     /* tableau initial (jamais modifié) */
    int *ref  = malloc(N * sizeof(int));     /* résultat séquentiel de référence */
    int *trav = malloc(N * sizeof(int));     /* tableau de travail               */
    if (!init || !ref || !trav) { fprintf(stderr, "Erreur malloc\n"); return 1; }

    /* 1. Remplissage pseudo-aléatoire, graine fixe, valeurs dans [0, 100] */
    srand(GRAINE);
    for (long i = 0; i < N; i++)
        init[i] = rand() % 101;

    /* 3. Nombre RÉEL de threads : omp_get_num_threads() n'a de sens
     *    qu'À L'INTÉRIEUR d'une région parallèle (dehors, il vaut 1).
     *    « single » : un seul thread affiche. */
    int nthreads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        {
            nthreads = omp_get_num_threads();
            printf("Region parallele : %d thread(s) (processeurs disponibles : %d)\n",
                   nthreads, omp_get_num_procs());
        }
    }

    /* Référence séquentielle (aussi chronométrée : c'est T1) */
    memcpy(ref, init, N * sizeof(int));
    double t0 = omp_get_wtime();
    carres_seq(ref, N);
    double t1 = omp_get_wtime();
    printf("RESULT partie=C1 version=seq N=%ld threads=1 temps=%.9f verif=OK\n",
           N, t1 - t0);

    /* 5. Les trois politiques d'ordonnancement */
    essai("static",       carres_static,        init, ref, trav, N, nthreads);
    essai("dynamic",      carres_dynamic,       init, ref, trav, N, nthreads);
    essai("dynamic1024",  carres_dynamic_chunk, init, ref, trav, N, nthreads);

    free(init); free(ref); free(trav);
    return 0;
}
