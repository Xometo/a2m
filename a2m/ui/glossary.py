"""Explications des notions techniques, pour quelqu'un qui découvre le traitement du signal
et l'apprentissage automatique. Affichées par les « i » de l'interface (`InfoTip`).

Les valeurs (fréquences, ordre, Q…) viennent de la configuration : le texte suit les réglages.
"""

from __future__ import annotations

from a2m.core.config import Config
from a2m.ui.formatting import fmt_float


def bandpass(cfg: Config) -> tuple[str, str]:
    """Filtre passe-bande."""
    low, high = fmt_float(cfg.bandpass_low, 0), fmt_float(cfg.bandpass_high, 0)
    return (
        "Filtre passe-bande",
        f"Ne laisse passer que les fréquences comprises entre {low} et {high} Hz, là où se "
        "trouve l'activité électrique des muscles.\n\n"
        f"En dessous de {low} Hz, il retire les variations lentes : câbles qui bougent, "
        f"électrode qui glisse sur la peau. Au-dessus de {high} Hz, le bruit électronique.\n\n"
        f"L'ordre ({cfg.bandpass_order}) règle la netteté de la coupure : plus il est élevé, "
        "plus la frontière est franche.",
    )


def notch(cfg: Config) -> tuple[str, str]:
    """Filtre coupe-bande secteur."""
    f = fmt_float(cfg.notch_freq, 0)
    width = fmt_float(cfg.notch_freq / cfg.notch_q, 1)
    return (
        "Notch secteur (coupe-bande)",
        f"Supprime une seule fréquence : les {f} Hz du réseau électrique (prises, chargeurs, "
        "néons). Les électrodes et les câbles captent ce bourdonnement comme une antenne, "
        "souvent plus fort que le signal des muscles.\n\n"
        f"Le facteur Q ({fmt_float(cfg.notch_q, 0)}) règle la finesse : seuls ≈ {width} Hz "
        f"autour de {f} Hz sont retirés, le reste du signal musculaire est conservé.",
    )


def spectrum() -> tuple[str, str]:
    """Spectre par transformée de Fourier rapide."""
    return (
        "Spectre (FFT)",
        "Décompose le signal en fréquences, comme un égaliseur audio : chaque point indique "
        "la quantité d'énergie présente à cette fréquence. FFT (transformée de Fourier "
        "rapide) est le nom de l'algorithme qui fait ce calcul.\n\n"
        "Comparer « brut » et « filtré » montre l'effet des filtres : le pic du secteur "
        "doit disparaître et l'énergie des muscles (environ 20 à 150 Hz) doit rester.",
    )


def loso() -> tuple[str, str]:
    """Précision en validation par session."""
    return (
        "Précision LOSO (validation par session)",
        "LOSO signifie « leave one session out », laisser une session de côté. Le modèle est "
        "entraîné sur toutes les sessions sauf une, puis testé sur celle-ci, qu'il n'a jamais "
        "vue. On recommence en laissant de côté chaque session tour à tour.\n\n"
        "C'est la part des fenêtres bien reconnues : la précision à attendre lors d'une "
        "nouvelle utilisation (autre jour, électrodes replacées). Tester sur des données "
        "déjà vues donnerait un chiffre trop optimiste.",
    )


def balanced_accuracy() -> tuple[str, str]:
    """Précision équilibrée."""
    return (
        "Précision équilibrée",
        "Moyenne des précisions de chaque geste, chacun comptant autant que les autres.\n\n"
        "Le repos occupe beaucoup plus de temps que chaque geste : un modèle qui reconnaît "
        "bien le repos mais mal un geste peut garder une bonne précision globale. La "
        "précision équilibrée ne se laisse pas tromper : si elle est nettement plus basse, "
        "un geste au moins est mal reconnu.",
    )


def lda() -> tuple[str, str]:
    """Analyse discriminante linéaire."""
    return (
        "LDA (analyse discriminante linéaire)",
        "Apprend le « profil moyen » de chaque geste (niveau d'activité de chaque voie) et la "
        "façon dont ces mesures varient d'une répétition à l'autre. Une nouvelle fenêtre est "
        "attribuée au geste dont elle est la plus proche.\n\n"
        "Rapide, stable même avec peu de sessions : un bon premier choix.",
    )


def linear_svm(cfg: Config) -> tuple[str, str]:
    """Machine à vecteurs de support linéaire."""
    return (
        "SVM linéaire (machine à vecteurs de support)",
        "Cherche, entre chaque geste et les autres, la frontière qui laisse la plus grande "
        "marge. Elle s'appuie surtout sur les exemples difficiles, ceux qui sont à la limite "
        "entre deux gestes.\n\n"
        "Parfois meilleure quand des gestes se ressemblent ; dépend d'un réglage de "
        f"régularisation C (actuellement {fmt_float(cfg.svm_c, 2)}).",
    )


def classifiers(cfg: Config) -> tuple[str, str]:
    """Choix du classifieur (LDA ou SVM linéaire)."""
    _, lda_text = lda()
    _, svm_text = linear_svm(cfg)
    return (
        "Classifieur : LDA ou SVM linéaire",
        f"LDA : {lda_text.split(chr(10))[0]}\n\nSVM linéaire : {svm_text.split(chr(10))[0]}\n\n"
        "Les deux calculent un score par geste par une simple somme pondérée des mesures de "
        "la fenêtre ; le plus haut score l'emporte. Ce calcul est facile à refaire sur "
        "l'ESP32. Comparez leurs précisions LOSO pour choisir.",
    )
