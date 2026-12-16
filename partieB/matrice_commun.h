/* =====================================================================
 * matrice_commun.h — Partie B : fonctions communes aux 4 versions
 *
 * Toutes les versions (séquentielle, OpenMP, MPI, hybride) utilisent :
 *   - la MÊME initialisation déterministe de A et B ;
 *   - le MÊME noyau de calcul (ordre des boucles i-k-j) ;
 *   - la MÊME vérification par rapport à la référence séquentielle.
 * Seule la façon de répartir le travail change : la comparaison des
 * temps mesure donc uniquement l'effet de la parallélisation.
 *
 * Stockage : matrices N×N de double rangées LIGNE PAR LIGNE dans un
 * tableau 1D contigu : M[i][j] = M[i*N + j]. Un seul bloc mémoire
 * permet d'envoyer k lignes consécutives en UN message MPI.
 * ===================================================================== */
#ifndef MATRICE_COMMUN_H
#define MATRICE_COMMUN_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

/* --- Allocation d'une matrice de nl lignes et N colonnes (au moins 1 case) --- */
static inline double *alloc_mat(long nl, long N)
{
    size_t n = (size_t)(nl > 0 ? nl : 1) * (size_t)N;
    double *M = malloc(n * sizeof(double));
    if (!M) { fprintf(stderr, "Erreur : allocation de %zu doubles\n", n); exit(1); }
    return M;
}

/* --- Initialisation déterministe ---
 * Formules simples, sans aléatoire : on obtient exactement les mêmes
 * matrices sur toutes les machines et à chaque exécution.
 * Les valeurs sont d'ordre 1 et de signes variés (B est centrée), ce
 * qui produit des compensations dans les sommes : un test plus exigeant
 * pour la précision qu'avec des valeurs toutes positives. */
static inline void init_matrices(double *A, double *B, long N)
{
    for (long i = 0; i < N; i++)
        for (long j = 0; j < N; j++) {
            A[i * N + j] = (double)((i + 2 * j) % 11) / 11.0;          /* dans [0, 1[    */
            B[i * N + j] = (double)((3 * i + j) % 13) / 13.0 - 0.5;    /* dans [-0.5, 0.5[ */
        }
}

/* --- Noyau de calcul : C[0..nl-1][*] = A[0..nl-1][*] × B ---
 * Ordre i-k-j plutôt que i-j-k : la boucle la plus interne (j) parcourt
 * B et C LIGNE PAR LIGNE, donc des cases contiguës en mémoire. C'est
 * bien plus favorable au cache (et vectorisable par le compilateur)
 * que de parcourir B colonne par colonne (ordre i-j-k).
 * Remarque : pour chaque C[i][j], les termes sont toujours additionnés
 * dans l'ordre k = 0, 1, ..., N-1, quelle que soit la version. */
static inline void produit_lignes(const double *A, const double *B, double *C,
                           long nl, long N)
{
    for (long i = 0; i < nl; i++) {
        double *ci = &C[i * N];
        for (long j = 0; j < N; j++) ci[j] = 0.0;
        for (long k = 0; k < N; k++) {
            const double aik = A[i * N + k];
            const double *bk = &B[k * N];
            for (long j = 0; j < N; j++)
                ci[j] += aik * bk[j];
        }
    }
}

/* --- Référence séquentielle sur disque ---
 * La version séquentielle enregistre son résultat dans
 * <dossier>/C_ref_<N>.bin ; les autres versions le relisent pour se
 * comparer, sans avoir à recalculer la référence à chaque exécution.
 * Avec /cluster partagé en NFS, le fichier est visible de toutes les VM. */
static inline void chemin_ref(char *buf, size_t taille, long N)
{
    const char *dossier = getenv("REF_DIR");          /* modifiable si besoin */
    snprintf(buf, taille, "%s/C_ref_%ld.bin", dossier ? dossier : "ref", N);
}

static inline int ecrire_ref(const double *C, long N)
{
    char chemin[512]; chemin_ref(chemin, sizeof chemin, N);
    FILE *f = fopen(chemin, "wb");
    if (!f) return 0;
    size_t n = fwrite(C, sizeof(double), (size_t)N * N, f);
    fclose(f);
    return n == (size_t)N * N;
}

/* --- Vérification ---
 * Erreur relative : err = max|C - Cref| / max|Cref|.
 * Tolérance justifiée : pour un produit scalaire de longueur N en
 * double, l'erreur d'arrondi est bornée par environ N·u·Σ|a_k b_k|,
 * avec u = DBL_EPSILON/2 ≈ 1,1e-16 (borne classique de Higham).
 * On retient donc tol = N × DBL_EPSILON (≈ 2,3e-13 pour N = 1024),
 * marge ×2 incluse. Comme toutes nos versions additionnent dans le même
 * ordre, on s'attend en pratique à err = 0 ; un écart au-delà de tol
 * signalerait une vraie erreur (ligne oubliée, décalage d'indice...).
 * Retour : 1 = OK, 0 = ERREUR, -1 = référence absente (NA). */
static inline int verifier(const double *C, long N, double *err_out)
{
    char chemin[512]; chemin_ref(chemin, sizeof chemin, N);
    FILE *f = fopen(chemin, "rb");
    if (!f) { *err_out = -1.0; return -1; }
    double *R = alloc_mat(N, N);
    size_t n = fread(R, sizeof(double), (size_t)N * N, f);
    fclose(f);
    if (n != (size_t)N * N) { free(R); *err_out = -1.0; return -1; }

    double diff = 0.0, ref = 0.0;
    for (size_t p = 0; p < (size_t)N * N; p++) {
        diff = fmax(diff, fabs(C[p] - R[p]));
        ref  = fmax(ref, fabs(R[p]));
    }
    free(R);
    *err_out = (ref > 0.0) ? diff / ref : diff;
    return *err_out <= (double)N * DBL_EPSILON;
}

static inline const char *texte_verif(int v) { return v == 1 ? "OK" : (v == 0 ? "ERREUR" : "NA"); }

/* --- Affichage d'une petite matrice (validation visuelle pour N = 4) --- */
static inline void afficher(const char *nom, const double *M, long N)
{
    if (N > 8) return;
    printf("%s =\n", nom);
    for (long i = 0; i < N; i++) {
        for (long j = 0; j < N; j++) printf(" %9.5f", M[i * N + j]);
        printf("\n");
    }
}

#endif
