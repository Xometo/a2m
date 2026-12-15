# A2M : application EMG pour prothèse bionique

Application de bureau en Python qui lit les signaux EMG de l'avant-bras, les filtre en temps réel, enregistre des sessions étiquetées, entraîne un classifieur de gestes et pilote une main virtuelle 3D. Le but final est de commander les 5 moteurs de doigts d'une prothèse via un ESP32.

Projet mené au sein de l'association **A2M**. L'application sert de banc d'essai : le filtrage, les features et le modèle sont conçus pour être portés en C sur microcontrôleur.

## Fonctionnalités

- **Acquisition** derrière une interface commune `DataSource` : capteurs PLUX MuscleBIT (4 voies à 1 kHz, Bluetooth), source simulée et rejeu de fichiers CSV
- **Signal live** : 4 voies affichées à 1 kHz, acquisition dans un thread séparé, buffer circulaire préalloué
- **Filtrage causal en streaming** : passe-bande Butterworth 20–450 Hz et notch 50 Hz, état conservé entre les blocs, spectre FFT de contrôle
- **Enregistrement guidé** : séquence de gestes avec compte à rebours et répétitions, sauvegarde CSV + métadonnées JSON
- **Entraînement** : features RMS, MAV, ZC et WL sur fenêtres glissantes, classifieurs LDA et SVM linéaire, validation *leave-one-session-out*
- **Prédiction live** lissée par vote majoritaire, avec main virtuelle 3D articulée
- **Gestes personnalisés** et association libre geste → position de chaque doigt
- **Export C** du modèle (coefficients, normalisation, fenêtrage) pour ESP32, avec test de parité Python / C
- **Tableau de bord** : couverture gestes × sessions, précision attendue par geste, bibliothèque des sessions
- Interface PyQt6 avec barre latérale, thèmes clair et sombre, et bulles d'aide sur les notions techniques

## Architecture

```
a2m/
├── core/   # logique métier, sans aucune dépendance à PyQt
│   ├── sources/        # MuscleBIT, source simulée, rejeu CSV
│   ├── dsp.py          # filtre passe-bande + notch en streaming
│   ├── features.py     # RMS, MAV, ZC, WL
│   ├── ml.py           # LDA, SVM, validation par session
│   ├── prediction.py   # pipeline de prédiction live
│   ├── protocol.py     # protocole d'enregistrement guidé
│   ├── mapping.py      # geste → doigts
│   └── export_c.py     # génération du modèle en C
└── ui/     # PyQt6 + pyqtgraph uniquement : pages, widgets, thèmes
```

L'interface dépend de `core/`, jamais l'inverse : toute la logique se teste sans matériel ni interface graphique.

## Avancement

| Étape | Contenu | État |
|---|---|---|
| 1 | Squelette, sources simulée et CSV | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 2 | Vue live 4 voies, interface et thèmes | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 3 | Filtrage passe-bande + notch 50 Hz | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 4 | Source MuscleBIT (API PLUX) | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 5 | Protocole d'enregistrement guidé | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 6 | Features, LDA / SVM, validation par session | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 7 | Prédiction live et main virtuelle 3D | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 8 | Association geste → mouvement des doigts | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 9 | Export du modèle en C et test de parité | <img src="https://api.iconify.design/lucide/circle-check.svg?color=%233fb950" height="16" /> Terminé |
| 10 | Capteurs MyoWare 2.0 et moteurs pilotés par ESP32 | <img src="https://api.iconify.design/lucide/clock.svg?color=%238b949e" height="16" /> À venir |

## Stack

Python 3.13 · PyQt6 · pyqtgraph · NumPy · SciPy · scikit-learn · pandas · C · pytest · ruff

## Installation (Windows)

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python -m a2m        :: ou double-clic sur lancer.bat
pytest               :: les tests tournent sans matériel
```

Le module PLUX (binaire propriétaire) et le modèle 3D de la main ne sont pas inclus dans le dépôt. Le modèle 3D, issu de la Brunel Hand d'Open Bionics, se télécharge avec `scripts/fetch_hand_model.py`.
