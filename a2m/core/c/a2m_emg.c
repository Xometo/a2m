/*
 * A2M - implémentation de a2m_emg.h. Voir ce fichier pour l'utilisation.
 */
#define A2M_MODEL_IMPLEMENTATION /* les tableaux de a2m_model.h sont définis ici */
#include "a2m_emg.h"

#include <math.h>
#include <stddef.h>

#ifdef A2M_USE_DOUBLE
#define A2M_SQRT sqrt
#define A2M_FABS fabs
#else
#define A2M_SQRT sqrtf
#define A2M_FABS fabsf
#endif

void a2m_reset(a2m_state *st)
{
    st->n_seen = 0;
    st->next_end = A2M_WINDOW - 1;
}

/* Premier échantillon : état en régime établi (scipy.signal.sosfilt_zi × x0),
   pour éviter un grand transitoire si le capteur a un décalage continu. */
static void init_filter(a2m_state *st, const a2m_real x[A2M_N_CHANNELS])
{
    for (int s = 0; s < A2M_N_SECTIONS; ++s)
        for (int c = 0; c < A2M_N_CHANNELS; ++c) {
            st->z[s][0][c] = A2M_ZI[s][0] * x[c];
            st->z[s][1][c] = A2M_ZI[s][1] * x[c];
        }
}

void a2m_filter(a2m_state *st, a2m_real sample[A2M_N_CHANNELS])
{
    for (int c = 0; c < A2M_N_CHANNELS; ++c) {
        a2m_real x = sample[c];
        for (int s = 0; s < A2M_N_SECTIONS; ++s) {
            const a2m_real *k = A2M_SOS[s]; /* b0 b1 b2 a0 a1 a2, a0 = 1 */
            a2m_real y = k[0] * x + st->z[s][0][c];
            st->z[s][0][c] = k[1] * x - k[4] * y + st->z[s][1][c];
            st->z[s][1][c] = k[2] * x - k[5] * y;
            x = y;
        }
        sample[c] = x;
    }
}

/* RMS, MAV, ZC, WL d'une voie, échantillons pris dans l'ordre chronologique. */
static void channel_features(const a2m_real *buf, uint32_t oldest, a2m_real out[4])
{
    a2m_real sum_sq = 0, sum_abs = 0, wl = 0, zc = 0;
    a2m_real prev = 0;
    for (uint32_t i = 0; i < A2M_WINDOW; ++i) {
        a2m_real x = buf[(oldest + i) % A2M_WINDOW];
        sum_sq += x * x;
        sum_abs += A2M_FABS(x);
        if (i > 0) {
            a2m_real d = A2M_FABS(x - prev);
            wl += d;
            if (prev * x < 0 && d >= (a2m_real)A2M_ZC_THRESHOLD)
                zc += 1;
        }
        prev = x;
    }
    out[0] = A2M_SQRT(sum_sq / A2M_WINDOW);
    out[1] = sum_abs / A2M_WINDOW;
    out[2] = zc;
    out[3] = wl;
}

int a2m_push_sample(a2m_state *st, const a2m_real sample[A2M_N_CHANNELS],
                    a2m_real features[A2M_N_FEATURES])
{
    a2m_real x[A2M_N_CHANNELS];
    for (int c = 0; c < A2M_N_CHANNELS; ++c)
        x[c] = sample[c];
    if (st->n_seen == 0)
        init_filter(st, x);
    a2m_filter(st, x);

    uint32_t pos = st->n_seen % A2M_WINDOW;
    for (int c = 0; c < A2M_N_CHANNELS; ++c)
        st->buf[c][pos] = x[c];

    uint32_t index = st->n_seen++;
    if (index != st->next_end)
        return 0;
    st->next_end += A2M_STEP;

    uint32_t oldest = (pos + 1) % A2M_WINDOW;
    for (int c = 0; c < A2M_N_CHANNELS; ++c)
        channel_features(st->buf[c], oldest, &features[4 * c]); /* voie par voie */
    return 1;
}

int a2m_classify(const a2m_real features[A2M_N_FEATURES], a2m_real scores[A2M_N_CLASSES])
{
    a2m_real z[A2M_N_FEATURES];
    for (int j = 0; j < A2M_N_FEATURES; ++j)
        z[j] = (features[j] - A2M_MEAN[j]) / A2M_SCALE[j];

    int best = 0;
    a2m_real best_score = 0;
    for (int k = 0; k < A2M_N_CLASSES; ++k) {
        a2m_real s = A2M_INTERCEPT[k];
        for (int j = 0; j < A2M_N_FEATURES; ++j)
            s += A2M_COEF[k][j] * z[j];
        if (scores != NULL)
            scores[k] = s;
        if (k == 0 || s > best_score) { /* égalité : première classe, comme argmax */
            best = k;
            best_score = s;
        }
    }
    return best;
}
