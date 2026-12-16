# Projet HPC 2026-2027 — MPI & OpenMP (IMSP, Master 2 TIC)

Codes C commentés, scripts de compilation/exécution, résultats bruts et figures.

## Arborescence
- `partieA/` : produit scalaire (séquentiel, MPI Send/Recv, MPI Scatterv/Reduce)
- `partieB/` : produit matriciel (séquentiel, OpenMP, MPI, hybride) + `matrice_commun.h`
- `partieC/` : OpenMP (`omp_carres.c` : schedule ; `omp_somme.c` : race, private, firstprivate, critical, atomic, reduction)
- `scripts/` : `run_partieX.sh` (compilation -O2 + 5 mesures par configuration) et `analyse_partieX.py` (médianes, S, E, figures)
- `resultats/bruts/` : mesures brutes (CSV) ; `resultats/*_medianes.csv` ; `resultats/figures/`
- `rapport/captures/` : sorties de validation et relevés d'environnement
- `hosts` : fichier d'hôtes MPI du cluster (master 4 slots, node1 et node2 1 slot)

## Reproduire (sur master, 3 VM allumées, dossier partagé /cluster en NFS)
    cd /cluster/projet_hpc
    bash scripts/run_partieA.sh
    bash scripts/run_partieB.sh
    bash scripts/run_partieC.sh
    python3 scripts/analyse_partieA.py   # idem B et C (pandas + matplotlib)

## Soutenance
    bash scripts/demos_soutenance.sh      # 12 démos commentées (ou : ... demos_soutenance.sh 9)

Environnement de mesure : Intel Core i5-4300U (2 cœurs × 2 threads), VM Ubuntu 24.04.5,
gcc 13.3.0, Open MPI 4.1.6, QEMU 8.2.2 / libvirt 10.0.0.
