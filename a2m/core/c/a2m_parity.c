/*
 * A2M - programme de test de parité Python / C (PC uniquement, pas pour l'ESP32).
 *
 *   a2m_parity chain    entree.bin sortie.bin
 *       entrée : int32 n, puis n × A2M_N_CHANNELS double (signal brut)
 *       sortie : pour chaque fenêtre : int32 fin, A2M_N_FEATURES double,
 *                A2M_N_CLASSES double (scores), int32 classe
 *
 *   a2m_parity classify entree.bin sortie.bin
 *       entrée : int32 n, puis n × A2M_N_FEATURES double (features)
 *       sortie : pour chaque vecteur : A2M_N_CLASSES double, int32 classe
 *
 * Les fichiers sont en double quelle que soit la précision de calcul (a2m_real).
 */
#include "a2m_emg.h"

#include <stdio.h>
#include <string.h>

static int read_n(FILE *in, int32_t *n)
{
    return fread(n, sizeof *n, 1, in) == 1 && *n >= 0;
}

static int write_doubles(FILE *out, const a2m_real *v, int count)
{
    for (int i = 0; i < count; ++i) {
        double d = (double)v[i];
        if (fwrite(&d, sizeof d, 1, out) != 1)
            return 0;
    }
    return 1;
}

static int run_chain(FILE *in, FILE *out)
{
    int32_t n;
    if (!read_n(in, &n))
        return 0;
    static a2m_state st;
    a2m_reset(&st);
    for (int32_t i = 0; i < n; ++i) {
        double raw[A2M_N_CHANNELS];
        a2m_real sample[A2M_N_CHANNELS];
        a2m_real features[A2M_N_FEATURES];
        a2m_real scores[A2M_N_CLASSES];
        if (fread(raw, sizeof(double), A2M_N_CHANNELS, in) != A2M_N_CHANNELS)
            return 0;
        for (int c = 0; c < A2M_N_CHANNELS; ++c)
            sample[c] = (a2m_real)raw[c];
        if (!a2m_push_sample(&st, sample, features))
            continue;
        int32_t k = a2m_classify(features, scores);
        if (fwrite(&i, sizeof i, 1, out) != 1 || !write_doubles(out, features, A2M_N_FEATURES)
            || !write_doubles(out, scores, A2M_N_CLASSES) || fwrite(&k, sizeof k, 1, out) != 1)
            return 0;
    }
    return 1;
}

static int run_classify(FILE *in, FILE *out)
{
    int32_t n;
    if (!read_n(in, &n))
        return 0;
    for (int32_t i = 0; i < n; ++i) {
        double raw[A2M_N_FEATURES];
        a2m_real features[A2M_N_FEATURES];
        a2m_real scores[A2M_N_CLASSES];
        if (fread(raw, sizeof(double), A2M_N_FEATURES, in) != A2M_N_FEATURES)
            return 0;
        for (int j = 0; j < A2M_N_FEATURES; ++j)
            features[j] = (a2m_real)raw[j];
        int32_t k = a2m_classify(features, scores);
        if (!write_doubles(out, scores, A2M_N_CLASSES) || fwrite(&k, sizeof k, 1, out) != 1)
            return 0;
    }
    return 1;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage : %s chain|classify entree.bin sortie.bin\n", argv[0]);
        return 2;
    }
    FILE *in = fopen(argv[2], "rb");
    FILE *out = fopen(argv[3], "wb");
    if (in == NULL || out == NULL) {
        fprintf(stderr, "fichier introuvable ou illisible\n");
        return 2;
    }
    int ok;
    if (strcmp(argv[1], "chain") == 0)
        ok = run_chain(in, out);
    else if (strcmp(argv[1], "classify") == 0)
        ok = run_classify(in, out);
    else {
        fprintf(stderr, "mode inconnu : %s\n", argv[1]);
        return 2;
    }
    fclose(in);
    fclose(out);
    if (!ok) {
        fprintf(stderr, "entrée tronquée ou écriture impossible\n");
        return 1;
    }
    return 0;
}
