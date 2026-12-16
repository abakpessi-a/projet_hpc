/* =====================================================================
 * omp_somme.c — Partie C.2 : synchronisation et réduction en OpenMP
 *
 * Dans la MÊME boucle, on met chaque élément au carré et on accumule la
 * somme des carrés dans un entier 64 bits initialisé à 0.
 * (N = 10^6, valeurs <= 100 : somme jusqu'à 10^10 > 2^31 => int64_t.)
 *
 * Six versions, chacune repartant du tableau INITIAL :
 *   seq        : référence séquentielle (valeur exacte + temps T1)
 *   race       : accumulateur PARTAGÉ sans synchronisation -> faux (1)
 *   private    : accumulateur private      -> somme globale perdue (2)
 *   firstprivate : accumulateur firstprivate -> idem (2)
 *   critical   : total += ... dans une section critique     -> juste (3)
 *   atomic     : total += ... en « atomic update »          -> juste (4)
 *   reduction  : clause reduction(+:total)                  -> juste (5)
 *
 * Compilation : gcc -O2 -fopenmp omp_somme.c -o omp_somme
 * Exécution   : OMP_NUM_THREADS=4 ./omp_somme 1000000
 * ===================================================================== */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <omp.h>

#define GRAINE 42
#define NB_ESSAIS_RACE 5   /* on répète la version fausse pour voir varier le résultat */

static long N;
static int *init, *t;      /* tableau initial / tableau de travail */
static int nthreads;

/* Remet le tableau de travail dans son état initial (hors chrono) */
static void reinitialiser(void) { memcpy(t, init, N * sizeof(int)); }

/* Affiche une ligne au format fixe lue par le script de mesures */
static void resultat(const char *v, double temps, int64_t total, int64_t attendu)
{
    printf("RESULT partie=C2 version=%s N=%ld threads=%d temps=%.9f "
           "total=%" PRId64 " verif=%s\n", v, N, nthreads, temps, total,
           total == attendu ? "OK" : "ERREUR");
}

int main(int argc, char **argv)
{
    N = (argc > 1) ? atol(argv[1]) : 1000000;
    if (N <= 0) { fprintf(stderr, "Usage : %s N\n", argv[0]); return 1; }
    init = malloc(N * sizeof(int));
    t    = malloc(N * sizeof(int));
    if (!init || !t) { fprintf(stderr, "Erreur malloc\n"); return 1; }

    srand(GRAINE);
    for (long i = 0; i < N; i++) init[i] = rand() % 101;

    #pragma omp parallel
    {
        #pragma omp single
        nthreads = omp_get_num_threads();
    }
    printf("N = %ld, %d thread(s)\n", N, nthreads);

    double t0, t1;
    int64_t total;

    /* ---------- Référence séquentielle ---------- */
    reinitialiser();
    total = 0;
    t0 = omp_get_wtime();
    for (long i = 0; i < N; i++) { t[i] = t[i] * t[i]; total += t[i]; }
    t1 = omp_get_wtime();
    const int64_t attendu = total;
    resultat("seq", t1 - t0, total, attendu);

    /* ---------- (1) Accumulateur partagé SANS synchronisation ----------
     * « total += x » n'est pas une opération indivisible : c'est
     *   lire total -> ajouter x -> écrire total.
     * Deux threads peuvent lire la même valeur, ajouter chacun leur x,
     * puis écrire : une des deux additions est perdue (CONDITION DE
     * CONCURRENCE). Avec -O2, le compilateur garde même souvent total
     * dans un registre et n'écrit qu'à la fin : chaque thread écrase
     * alors le travail des autres. Le résultat est faux ET variable. */
    for (int e = 1; e <= NB_ESSAIS_RACE; e++) {
        reinitialiser();
        total = 0;
        t0 = omp_get_wtime();
        #pragma omp parallel for shared(total)
        for (long i = 0; i < N; i++) {
            t[i] = t[i] * t[i];
            total += t[i];                     /* <-- accès concurrent ! */
        }
        t1 = omp_get_wtime();
        printf("  race essai %d : total = %" PRId64 " (attendu %" PRId64 ")\n",
               e, total, attendu);
        if (e == NB_ESSAIS_RACE) resultat("race", t1 - t0, total, attendu);
    }

    /* ---------- (2a) Accumulateur private ----------
     * Chaque thread reçoit sa PROPRE copie de total, NON INITIALISÉE
     * (sa valeur de départ est indéfinie : la lire serait une erreur).
     * On l'initialise donc explicitement à 0 dans la région.
     * Chaque thread calcule ainsi une somme partielle correcte, mais
     * les copies disparaissent à la fin de la région : la variable
     * d'origine n'est jamais modifiée et vaut toujours 0. */
    reinitialiser();
    total = 0;
    int64_t somme_des_partielles = 0;          /* pour montrer qu'elles sont justes */
    t0 = omp_get_wtime();
    #pragma omp parallel private(total)
    {
        total = 0;                             /* indispensable avec private */
        #pragma omp for
        for (long i = 0; i < N; i++) { t[i] = t[i] * t[i]; total += t[i]; }
        printf("  private : thread %d, copie locale = %" PRId64 "\n",
               omp_get_thread_num(), total);
        #pragma omp atomic
        somme_des_partielles += total;         /* uniquement pour l'explication */
    }
    t1 = omp_get_wtime();
    printf("  private : variable d'origine = %" PRId64
           ", somme des copies = %" PRId64 "\n", total, somme_des_partielles);
    resultat("private", t1 - t0, total, attendu);

    /* ---------- (2b) Accumulateur firstprivate ----------
     * Comme private, mais chaque copie est INITIALISÉE avec la valeur
     * qu'avait total juste avant la région (ici 0). Pas besoin de
     * « total = 0 » dans la région. Mais là encore, les copies ne sont
     * pas recombinées : la variable d'origine reste à 0. */
    reinitialiser();
    total = 0;
    t0 = omp_get_wtime();
    #pragma omp parallel for firstprivate(total)
    for (long i = 0; i < N; i++) { t[i] = t[i] * t[i]; total += t[i]; }
    t1 = omp_get_wtime();
    printf("  firstprivate : variable d'origine = %" PRId64 "\n", total);
    resultat("firstprivate", t1 - t0, total, attendu);

    /* ---------- (3) Section critique ----------
     * Un seul thread à la fois exécute le bloc : plus de perte, mais
     * chaque itération attend son tour (verrou) => très lent. */
    reinitialiser();
    total = 0;
    t0 = omp_get_wtime();
    #pragma omp parallel for
    for (long i = 0; i < N; i++) {
        t[i] = t[i] * t[i];                    /* calcul en parallèle  */
        #pragma omp critical
        total += t[i];                         /* accumulation en série */
    }
    t1 = omp_get_wtime();
    resultat("critical", t1 - t0, total, attendu);

    /* ---------- (4) Atomic update ----------
     * Le processeur réalise lecture+ajout+écriture en UNE instruction
     * matérielle indivisible (ex. « lock add » sur x86) : moins coûteux
     * qu'un verrou, mais les threads se disputent toujours la même case
     * mémoire à chaque itération. */
    reinitialiser();
    total = 0;
    t0 = omp_get_wtime();
    #pragma omp parallel for
    for (long i = 0; i < N; i++) {
        t[i] = t[i] * t[i];
        #pragma omp atomic update
        total += t[i];
    }
    t1 = omp_get_wtime();
    resultat("atomic", t1 - t0, total, attendu);

    /* ---------- (5) Réduction ----------
     * OpenMP crée une copie privée par thread, initialisée à 0 (élément
     * neutre de +), chaque thread accumule SANS synchronisation, puis
     * les copies sont additionnées UNE SEULE FOIS à la fin dans total.
     * => p synchronisations au lieu de N. */
    reinitialiser();
    total = 0;
    t0 = omp_get_wtime();
    #pragma omp parallel for reduction(+:total)
    for (long i = 0; i < N; i++) { t[i] = t[i] * t[i]; total += t[i]; }
    t1 = omp_get_wtime();
    resultat("reduction", t1 - t0, total, attendu);

    free(init); free(t);
    return 0;
}
