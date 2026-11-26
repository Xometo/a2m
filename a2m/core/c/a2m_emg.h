/*
 * A2M - reconnaissance de gestes EMG, chaîne complète en C portable (ESP32).
 *
 *   échantillon brut -> filtre (biquads) -> fenêtre glissante -> RMS, MAV, ZC, WL
 *                    -> normalisation -> scores linéaires -> classe
 *
 * Calcul identique à celui de l'application Python (a2m/core/dsp.py,
 * features.py, ml.py). Les constantes du modèle viennent de a2m_model.h,
 * généré par la page « Export C ».
 *
 * Utilisation :
 *     static a2m_state st;
 *     a2m_reset(&st);
 *     pour chaque échantillon (une valeur par voie, en mV) :
 *         a2m_real features[A2M_N_FEATURES];
 *         if (a2m_push_sample(&st, sample, features)) {
 *             int k = a2m_classify(features, NULL);   // A2M_CLASS_NAMES[k]
 *         }
 *
 * Précision : float par défaut (FPU simple précision de l'ESP32). Compiler
 * avec -DA2M_USE_DOUBLE pour reproduire Python à l'identique.
 *
 * Aucune allocation dynamique : tout l'état tient dans `a2m_state`.
 */
#ifndef A2M_EMG_H
#define A2M_EMG_H

#include <stdint.h>

#ifdef A2M_USE_DOUBLE
typedef double a2m_real;
#else
typedef float a2m_real;
#endif

#include "a2m_model.h"

typedef struct {
    /* État des biquads (forme directe II transposée), par section et par voie. */
    a2m_real z[A2M_N_SECTIONS][2][A2M_N_CHANNELS];
    /* Derniers échantillons filtrés (tampon circulaire d'une fenêtre). */
    a2m_real buf[A2M_N_CHANNELS][A2M_WINDOW];
    uint32_t n_seen;   /* échantillons reçus depuis a2m_reset() */
    uint32_t next_end; /* index du dernier échantillon de la prochaine fenêtre */
} a2m_state;

/* Nouvelle acquisition : le filtre repart en régime établi sur le prochain échantillon. */
void a2m_reset(a2m_state *st);

/* Filtre un échantillon (une valeur par voie) en place. */
void a2m_filter(a2m_state *st, a2m_real sample[A2M_N_CHANNELS]);

/*
 * Ajoute un échantillon brut. Renvoie 1 quand une fenêtre se termine sur cet
 * échantillon (tous les A2M_STEP échantillons) et écrit alors ses features
 * dans `features` ; renvoie 0 sinon.
 */
int a2m_push_sample(a2m_state *st, const a2m_real sample[A2M_N_CHANNELS],
                    a2m_real features[A2M_N_FEATURES]);

/*
 * Classe d'un vecteur de features (index dans A2M_CLASS_NAMES).
 * `scores` (A2M_N_CLASSES valeurs) peut être NULL.
 */
int a2m_classify(const a2m_real features[A2M_N_FEATURES], a2m_real scores[A2M_N_CLASSES]);

#endif /* A2M_EMG_H */
