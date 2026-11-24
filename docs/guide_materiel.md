# Guide d'utilisation du matériel : du MuscleBIT aux premières sessions

Guide pas à pas pour passer de la simulation au vrai signal EMG. À suivre dans l'ordre : chaque phase valide la précédente.

> **Ce banc d'essai n'est pas un dispositif médical.** Pas d'électrodes sur une peau lésée ou irritée, arrêter en cas de gêne, électrodes à usage unique.

**Où en est l'application ?** Elle sait aujourd'hui lire une source **simulée** ou **rejouer un CSV**. La lecture du MuscleBIT dans l'application (étape 4b) n'est **pas encore faite** : elle se code une fois le script de test validé sur le matériel (phase 3). D'où l'ordre ci-dessous.

| Phase | Ce qu'on fait | Durée indicative |
|---|---|---|
| 1 | Préparer le matériel et le poste | 30 min, une fois |
| 2 | Installer le module Python PLUX | 15 min, une fois |
| 3 | Tester le MuscleBIT avec le script autonome | 15 min |
| 4 | Faire intégrer le MuscleBIT à l'application (avec Claude) | une session de travail |
| 5 | Poser les électrodes | 10 min par séance |
| 6 | Vérifier le signal dans « Signal live » | 5 min par séance |
| 7 | Enregistrer une séance guidée | 5 min par séance |
| 8 | Contrôler la séance dans « Sessions » | 2 min par séance |
| 9 | Répéter jusqu'à l'objectif (3 sessions sur 2 jours) | 2 jours au moins |

---

## Phase 1 : préparer le matériel et le poste

**Matériel du kit MuscleBIT** : hub, 4 capteurs EMG, câble de référence, batterie, électrodes, dongle Bluetooth.

- [ ] **Charger la batterie** complètement avant la première séance.
- [ ] **Brancher le dongle Bluetooth** sur le PC (Windows natif, pas WSL : WSL n'accède pas au Bluetooth).
- [ ] **Vérifier le matériel avec le logiciel de PLUX** (OpenSignals), si tu l'as : appairer le hub, voir les 4 voies bouger quand tu serres le poing. Si ça ne marche pas là, le problème est matériel, pas dans A2M.
- [ ] **Noter l'adresse de l'appareil** affichée par OpenSignals (de la forme `BTH00:07:80:XX:XX:XX`) : elle servira en phase 3.
- [ ] **Fermer OpenSignals** avant de passer à la suite : un seul programme à la fois peut se connecter au hub.

## Phase 2 : installer le module Python PLUX

Le module PLUX est fourni en binaire et n'existe en 64 bits que pour certaines versions de Python. Le projet utilise **Python 3.13**, donc le dossier **`Win64_313`**.

1. Télécharger le dépôt **pluxbiosignals/python-samples** (GitHub), dossier `PLUX-API-Python3/Win64_313`.
2. Copier ces trois fichiers dans **`C:\Users\Martin\a2m\vendor\plux\`** (créer le dossier) :
   - `plux.pyd`
   - `LibFT4222-64.dll`
   - `LibFT4222AB-64.dll`
3. Vérifier que le dossier est ignoré par git (ces fichiers ne doivent pas être commités) : `git status` ne doit pas lister `vendor/`.

> Le script de test et la règle `vendor/plux/` du `.gitignore` sont sur la branche **`feat/04-musclebit`**, pas encore fusionnée. Si `scripts\test_musclebit.py` n'existe pas, demander à Claude de fusionner cette branche (un petit conflit dans `.gitignore` est à résoudre).

## Phase 3 : tester le MuscleBIT avec le script autonome

Toutes les commandes se lancent depuis `C:\Users\Martin\a2m`, environnement activé (`.venv\Scripts\activate`).

### 3.1 Le module se charge-t-il, et voit-il le hub ?

```
python scripts\test_musclebit.py --list
```

- **Attendu** : une ligne par appareil trouvé, avec son adresse.
- La recherche Bluetooth peut prendre une dizaine de secondes.

### 3.2 Première acquisition (10 s)

Poser au moins une électrode (phase 5) pour voir quelque chose, puis :

```
python scripts\test_musclebit.py --address BTH00:07:80:XX:XX:XX --duration 10 --out-dir data\tests_materiel --notes "premier test"
```

- **Serrer et relâcher le poing** plusieurs fois pendant les 10 s.
- `--out-dir data\tests_materiel` garde ces essais **hors de `data\sessions`** : ce ne sont pas des séances étiquetées, ils ne doivent pas compter dans la page Sessions ni dans la couverture.

### 3.3 Lire le bilan

Le script affiche un bilan, puis `RÉSULTAT : OK` ou `RÉSULTAT : PROBLÈME`.

| Ligne du bilan | Valeur attendue | Si ce n'est pas le cas |
|---|---|---|
| Échantillons reçus | ≈ 10 000 pour 10 s | voir « débit mesuré » |
| Perdus | 0 | trous Bluetooth : rapprocher le hub du dongle, éloigner le Wi-Fi / téléphone, réessayer |
| Débit mesuré | ≈ 1 000 Hz (± 2 %) | le hub ne tient pas 1 kHz sur 4 voies : le noter, c'est un point de vigilance du projet |
| Écart-type par voie | nettement plus grand pendant la contraction | voie qui ne bouge pas : électrode, câble ou port |
| Saturation | ≈ 0 % | électrodes trop proches d'une source de bruit, ou gain : essayer `--bits 8` pour comparer |

Codes de sortie : `0` acquisition propre, `1` trous ou débit anormal, `2` erreur (module, connexion).

### 3.4 Variantes utiles

| Besoin | Option |
|---|---|
| Durée plus longue (test de stabilité) | `--duration 60` |
| Seulement certains ports | `--ports 1,2` |
| Résolution 8 bits si 16 est refusée | `--bits 8` |
| Module PLUX ailleurs que `vendor\plux` | `--plux-dir C:\chemin\vers\Win64_313` |
| Recherche limitée au Bluetooth classique | `--list --domain BTH` |

**Garder la sortie complète de la console** (copier-coller) : c'est ce dont Claude a besoin pour la phase 4.

## Phase 4 : faire intégrer le MuscleBIT à l'application

Une fois le script **OK** (ou ses problèmes compris), demander à Claude l'**étape 4b**, en collant la sortie du script :

> « Étape 4b : le script test_musclebit marche, voici sa sortie : […]. Intègre le MuscleBIT comme source dans l'application. »

Ce qui sera fait : une source `MuscleBitSource` (même interface que la source simulée), proposée dans la liste « Source » des pages Signal live et Enregistrement, avec gestion des déconnexions et des paquets perdus. **Les phases 6 à 8 supposent cette étape faite.**

## Phase 5 : poser les électrodes

### Préparer la peau
- [ ] Nettoyer l'avant-bras à l'alcool, laisser **sécher complètement**.
- [ ] Raser si la pilosité est importante à l'emplacement des électrodes.

### Placement (avant-bras, main au repos, paume vers le haut)
Chaque capteur a deux électrodes de mesure : les placer **dans l'axe des fibres du muscle** (le long de l'avant-bras), à environ 2 cm l'une de l'autre, sur le ventre du muscle (la partie la plus épaisse quand on contracte).

| Voie | Zone proposée | Pour repérer le muscle |
|---|---|---|
| ch1 | **Face antérieure**, tiers supérieur, côté auriculaire (fléchisseurs des doigts) | serrer le poing : la zone se durcit |
| ch2 | **Face postérieure**, tiers supérieur, au milieu (extenseurs des doigts) | ouvrir grand la main, doigts tendus |
| ch3 | **Face antérieure**, côté pouce (fléchisseur du pouce, fléchisseur radial du carpe) | pince pouce-index appuyée |
| ch4 | **Face postérieure**, côté auriculaire (extenseur de l'index / ulnaire) | pointer l'index, autres doigts repliés |

C'est un point de départ : l'important est que **les 4 voies réagissent différemment selon les gestes**. Ajuster en regardant le signal (phase 6).

- **Câble de référence** : sur une **zone osseuse**, loin des muscles mesurés (coude : olécrane ou épicondyle ; ou poignet : styloïde de l'ulna).
- **Fixer les câbles** (sparadrap) pour qu'ils ne tirent pas sur les électrodes : un câble qui bouge crée des artefacts.
- **Noter le placement** (il sera recopié dans les notes de la séance) : par exemple « ch1 fléchisseurs à 4 doigts sous le pli du coude, réf. au coude ». Une photo de l'avant-bras aide aussi.

## Phase 6 : vérifier le signal dans « Signal live »

1. Lancer l'application : `python -m a2m`.
2. Page **Signal live** : choisir la source **MuscleBIT** (après la phase 4), puis **Démarrer**.
3. Mode d'affichage **Filtré**.

| Vérification | Attendu | Sinon |
|---|---|---|
| Fréquence (carte Acquisition) | ≈ 1 000 Hz | voir la phase 3.3 |
| Bras **relâché** | 4 lignes presque plates, bruit faible | électrode décollée, peau mal préparée |
| **Poing serré** | grandes bouffées sur ch1 surtout | revoir le placement de ch1 |
| **Main ouverte** | bouffées sur ch2 surtout | revoir le placement de ch2 |
| Pince, pointer | une répartition différente entre les voies | déplacer ch3 / ch4 |
| Spectre (cocher « Afficher le spectre ») | pas de pic marqué à 50 Hz en filtré | référence mal placée, câbles près d'une prise ou d'un chargeur |

Mode **Brut** : utile pour voir le parasite 50 Hz et l'effet du filtre.

## Phase 7 : enregistrer une séance guidée

Page **Enregistrement** :

1. **Source** : MuscleBIT (ou laisser l'acquisition lancée depuis Signal live, la page la réutilise).
2. **Protocole** : laisser les valeurs par défaut au début, soit 4 gestes × 5 répétitions, 4 s de geste et 3 s de repos, **≈ 2 min 23 s**. (Modifiables ici ou dans Paramètres.)
3. **Placement des électrodes** : recopier ta note de la phase 5.
4. **Démarrer la séance**, puis suivre l'écran :
   - « Repos » : main et avant-bras détendus ;
   - « Préparez-vous : … » et le compte à rebours ;
   - le **geste en grand** : le faire et **le tenir** jusqu'à la fin du temps (en cuivre) ;
   - garder la **même force** d'un essai à l'autre, sans forcer au maximum.
5. À la fin : « Session enregistrée : AAAAMMJJ_HHMMSS.csv ». Le CSV et son JSON sont dans `data\sessions\`.

**Annuler** supprime la séance en cours (rien n'est gardé). Si la source s'arrête pendant la séance, elle est abandonnée de la même façon.

## Phase 8 : contrôler la séance dans « Sessions »

Page **Sessions**, sélectionner la séance :

| Élément | Attendu |
|---|---|
| Pastille | **Bonne qualité** (sinon « À vérifier » avec la raison) |
| Part valide | ≈ 75 à 80 % (les marges autour des changements de consigne sont exclues) |
| Qualité des voies | 4 × **OK** ; « Faible » ou « Plat » = électrode à revoir |
| Gestes | 5 répétitions de chaque geste |
| Signal | les zones surlignées (gestes) montrent des bouffées, les repos sont calmes |

Une séance ratée (électrode décollée, geste oublié…) : la **supprimer** et la refaire. Mieux vaut moins de séances, mais propres.

## Phase 9 : atteindre l'objectif avant l'entraînement

Le **tableau de bord** (carte « Couverture des gestes ») suit l'objectif : **au moins 3 sessions sur 2 jours différents**, chaque geste dans chaque session. Il indique ce qui manque (« encore 1 session », « 1 jour de plus »).

Pourquoi c'est important : le modèle sera validé **session par session** (entraîné sur toutes les sessions sauf une, testé sur celle-là). Des sessions trop semblables donneraient une précision trompeuse.

- [ ] **Entre deux sessions, retirer et reposer les électrodes** (même zone, pas exactement au même millimètre) : c'est ce qui arrivera avec la prothèse.
- [ ] **Changer de jour** pour au moins une session.
- [ ] Varier un peu la position du bras (coude posé, bras le long du corps) d'une session à l'autre.

Quand la pastille passe à **« Prêt pour l'entraînement »** : demander à Claude l'**étape 6** (features, entraînement LDA / SVM linéaire, validation par session).

---

## Dépannage

| Symptôme | Cause probable | Que faire |
|---|---|---|
| `Impossible d'importer le module PLUX` | fichiers absents ou mauvaise version | phase 2 : les 3 fichiers de `Win64_313` dans `vendor\plux` |
| `DLL load failed` | DLL FT4222 manquantes | `LibFT4222-64.dll` et `LibFT4222AB-64.dll` à côté de `plux.pyd` |
| `Aucun appareil trouvé` | hub éteint, batterie vide, dongle absent, OpenSignals ouvert | allumer, charger, rebrancher le dongle, fermer OpenSignals |
| `Connexion impossible` | mauvaise adresse, hub déjà connecté ailleurs | relancer `--list`, copier l'adresse exacte |
| Échantillons perdus | distance, interférences radio | rapprocher le hub du dongle, éloigner Wi-Fi et téléphone |
| Débit < 1 000 Hz | limite du Bluetooth sur 4 voies | noter le débit réel et le signaler en phase 4 |
| Une voie plate | électrode décollée, câble ou port | recoller, échanger les câbles pour isoler le défaut |
| Fort parasite 50 Hz | référence mal placée, câbles près du secteur | référence sur zone osseuse, éloigner chargeurs et multiprises |
| Signal qui saute quand le bras bouge | câbles qui tirent | fixer les câbles au sparadrap |
| Main 3D simplifiée (cylindres) | modèle Brunel non téléchargé | `python scripts\fetch_hand_model.py` |

## Ce qu'il faut envoyer à Claude à chaque étape

- **Phase 4** : la sortie complète de `test_musclebit.py`, et le débit mesuré.
- **Un problème de signal** : une capture de « Signal live » (mode Filtré et spectre) et la note de placement.
- **Avant l'étape 6** : rien à envoyer, les sessions sont dans `data\sessions` (jamais commitées).
