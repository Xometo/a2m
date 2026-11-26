"""Réglages modifiables de `Config`, enregistrés dans un fichier JSON (sans Qt).

Le fichier ne contient que les valeurs qui diffèrent des valeurs par défaut :
une nouvelle version de l'application peut changer ses défauts sans être
masquée par d'anciens réglages recopiés. Il est relu au démarrage ; une valeur
invalide est ignorée (valeur par défaut) et signalée, l'application démarre.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from a2m.core.config import Config

SETTINGS_PATH = Path("settings.json")  # relatif au dossier courant (racine du projet)
FORMAT_VERSION = 1

# Adresse d'un appareil PLUX : préfixe facultatif BTH (Bluetooth) ou BLE, puis adresse MAC.
PLUX_ADDRESS_RE = re.compile(r"(BTH|BLE)?([0-9A-F]{2}:){5}[0-9A-F]{2}")

Value = float | int | bool | str


@dataclass(frozen=True)
class FieldSpec:
    """Description d'un réglage modifiable dans la page Paramètres."""

    name: str  # attribut de Config
    group: str
    label: str
    kind: str  # "float", "int", "bool" ou "address" (adresse PLUX, vide permise)
    minimum: float = 0.0
    maximum: float = 0.0
    step: float = 1.0
    decimals: int = 0
    unit: str = ""
    help: str = ""
    placeholder: str = ""  # texte grisé d'un champ texte vide


FIELDS: tuple[FieldSpec, ...] = (
    # Filtres
    FieldSpec("bandpass_low", "Filtres", "Passe-bande, coupure basse", "float", 5, 100, 1, 0, "Hz",
              "Élimine les mouvements et la dérive de la ligne de base."),
    FieldSpec("bandpass_high", "Filtres", "Passe-bande, coupure haute", "float", 100, 499, 5, 0,
              "Hz", "Doit rester sous la moitié de la fréquence d'échantillonnage."),
    FieldSpec("bandpass_order", "Filtres", "Ordre du passe-bande", "int", 2, 8, 1, 0, "",
              "Butterworth ; plus élevé = coupure plus nette, plus de retard."),
    FieldSpec("notch_freq", "Filtres", "Coupe-bande secteur", "float", 40, 70, 10, 0, "Hz",
              "50 Hz en France (60 Hz en Amérique du Nord)."),
    FieldSpec("notch_q", "Filtres", "Sélectivité du coupe-bande (Q)", "float", 5, 60, 1, 0, "",
              "Plus élevé = bande retirée plus étroite."),
    # Fenêtrage
    FieldSpec("window_ms", "Fenêtrage", "Fenêtre d'analyse", "float", 150, 250, 10, 0, "ms",
              "Durée sur laquelle les features sont calculées (150 à 250 ms)."),
    FieldSpec("step_ms", "Fenêtrage", "Pas entre deux fenêtres", "float", 10, 250, 10, 0, "ms",
              "Une prédiction tous les « pas » ; au plus la durée de la fenêtre."),
    # Protocole
    FieldSpec("protocol_gesture_s", "Protocole", "Durée d'un geste", "float", 1, 30, 0.5, 1, "s"),
    FieldSpec("protocol_rest_s", "Protocole", "Repos entre deux gestes", "float", 1, 30, 0.5, 1,
              "s"),
    FieldSpec("protocol_lead_in_s", "Protocole", "Repos initial", "float", 0, 30, 0.5, 1, "s"),
    FieldSpec("protocol_countdown_s", "Protocole", "Compte à rebours", "float", 0, 10, 0.5, 1, "s",
              "Affiché pendant la fin du repos, avant chaque geste."),
    FieldSpec("protocol_reps", "Protocole", "Répétitions", "int", 1, 50, 1, 0, "",
              "Nombre de tours : chaque geste est demandé une fois par tour."),
    FieldSpec("protocol_shuffle", "Protocole", "Ordre aléatoire", "bool",
              help="Mélange les gestes à chaque tour (graine enregistrée avec la session)."),
    FieldSpec("transition_pre_s", "Protocole", "Marge avant changement", "float", 0, 2, 0.05, 2,
              "s", "Échantillons marqués non valides avant chaque changement de consigne."),
    FieldSpec("transition_post_s", "Protocole", "Marge après changement", "float", 0, 2, 0.05, 2,
              "s", "Temps de réaction : échantillons non valides après le changement."),
    # Entraînement
    FieldSpec("zc_threshold_mv", "Entraînement", "Seuil des passages par zéro", "float",
              0, 0.5, 0.005, 3, "mV",
              "Écart minimal pour compter un passage par zéro (ignore le bruit de fond)."),
    FieldSpec("svm_c", "Entraînement", "Régularisation du SVM (C)", "float", 0.01, 100, 0.1,
              2, "", "Plus petit = frontière plus souple, moins de sur-apprentissage."),
    # Prédiction
    FieldSpec("vote_size", "Prédiction", "Lissage (vote majoritaire)", "int", 1, 21, 1, 0,
              "prédictions", "Plus de votes = moins d'erreurs isolées, mais plus de retard."),
    FieldSpec("finger_travel_s", "Prédiction", "Course complète d'un doigt", "float", 0, 2,
              0.05, 2, "s", "Vitesse des doigts de la main virtuelle ; 0 = instantané."),
    # MuscleBIT
    FieldSpec("muscle_bit_address", "MuscleBIT", "Adresse du hub", "address",
              help="Ex. BTH98:D3:11:FE:39:8F (OpenSignals ou recherche). Vide : recherche "
                   "automatique à chaque connexion (~10 s).",
              placeholder="recherche automatique"),
    FieldSpec("muscle_bit_timeout_s", "MuscleBIT", "Délai de perte de connexion", "float",
              0.5, 10, 0.5, 1, "s", "Sans donnée pendant ce délai : acquisition arrêtée."),
    # Objectif
    FieldSpec("min_sessions_for_training", "Objectif avant entraînement", "Sessions minimum",
              "int", 1, 20, 1, 0, "", "Validation par session : il en faut plusieurs, variées."),
    FieldSpec("min_session_days", "Objectif avant entraînement", "Jours différents minimum",
              "int", 1, 10, 1, 0, "", "Électrodes retirées et replacées entre les jours."),
    # Affichage
    FieldSpec("display_window_s", "Affichage", "Durée affichée (signal live)", "float", 1, 30, 1,
              0, "s"),
    FieldSpec("ui_refresh_ms", "Affichage", "Rafraîchissement des courbes", "int", 15, 200, 1, 0,
              "ms", "33 ms ≈ 30 images par seconde."),
)  # fmt: skip

GROUPS: tuple[str, ...] = tuple(dict.fromkeys(f.group for f in FIELDS))
FIELDS_BY_NAME: dict[str, FieldSpec] = {f.name: f for f in FIELDS}


def field_value(cfg: Config, name: str) -> Value:
    """Valeur actuelle d'un réglage."""
    return getattr(cfg, name)


def normalize_address(text: str) -> str:
    """Adresse PLUX sans espaces, en majuscules ; une adresse MAC seule reçoit le préfixe BTH.

    OpenSignals affiche l'adresse MAC nue, l'API PLUX attend « BTH » devant.
    """
    address = text.strip().upper()
    if PLUX_ADDRESS_RE.fullmatch(address) and not address.startswith(("BTH", "BLE")):
        address = "BTH" + address
    return address


def is_valid_address(address: str) -> bool:
    """Vrai si `address` (normalisée) est vide ou au format PLUX."""
    return address == "" or PLUX_ADDRESS_RE.fullmatch(address) is not None


def _coerce(spec: FieldSpec, value: Any) -> Value:
    """Convertit et vérifie une valeur lue ; lève ValueError si elle est invalide."""
    if spec.kind == "address":
        if not isinstance(value, str):
            raise ValueError("texte attendu")
        value = normalize_address(value)
        if not is_valid_address(value):
            raise ValueError("adresse invalide (ex. BTH98:D3:11:FE:39:8F)")
        return value
    if spec.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError("booléen attendu")
        return value
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("nombre attendu")
    if spec.kind == "int":
        if float(value) != int(value):
            raise ValueError("entier attendu")
        value = int(value)
    else:
        value = float(value)
    if not spec.minimum <= value <= spec.maximum:
        raise ValueError(f"hors de l'intervalle [{spec.minimum:g}, {spec.maximum:g}]")
    return value


def validate(cfg: Config) -> list[str]:
    """Incohérences entre réglages (chaque champ étant déjà dans ses bornes)."""
    errors = []
    nyquist = cfg.fs / 2
    if cfg.bandpass_low >= cfg.bandpass_high:
        errors.append("La coupure basse doit être inférieure à la coupure haute.")
    if cfg.bandpass_high >= nyquist:
        errors.append(f"La coupure haute doit rester sous {nyquist:g} Hz (fs/2).")
    if cfg.notch_freq >= nyquist:
        errors.append(f"Le coupe-bande doit rester sous {nyquist:g} Hz (fs/2).")
    if cfg.step_ms > cfg.window_ms:
        errors.append("Le pas ne peut pas dépasser la durée de la fenêtre.")
    margin = cfg.transition_pre_s + cfg.transition_post_s
    if cfg.protocol_gesture_s <= margin or cfg.protocol_rest_s <= margin:
        errors.append(
            f"Geste et repos doivent durer plus que les marges de transition ({margin:g} s)."
        )
    if cfg.protocol_countdown_s > cfg.protocol_rest_s:
        errors.append("Le compte à rebours ne peut pas dépasser la durée du repos.")
    if not is_valid_address(cfg.muscle_bit_address):
        errors.append(
            "Adresse du MuscleBIT invalide : BTH suivi de six paires hexadécimales "
            "(ex. BTH98:D3:11:FE:39:8F), ou vide."
        )
    return errors


def changed_values(cfg: Config, base: Config | None = None) -> dict[str, Any]:
    """Réglages modifiables qui diffèrent des valeurs par défaut."""
    base = base or Config()
    return {
        f.name: field_value(cfg, f.name)
        for f in FIELDS
        if field_value(cfg, f.name) != field_value(base, f.name)
    }


def load_config(path: Path = SETTINGS_PATH, base: Config | None = None) -> tuple[Config, list[str]]:
    """Configuration par défaut + réglages du fichier ; renvoie (config, avertissements).

    Un fichier absent n'est pas une erreur. Toute valeur invalide est ignorée et
    signalée ; si l'ensemble est incohérent, les valeurs par défaut sont gardées.
    """
    base = base or Config()
    path = Path(path)
    if not path.exists():
        return base, []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return base, [f"{path.name} illisible ({exc}) : réglages par défaut."]
    if not isinstance(data, dict) or not isinstance(data.get("settings"), dict):
        return base, [f"{path.name} : format inattendu, réglages par défaut."]
    warnings: list[str] = []
    values: dict[str, Any] = {}
    for name, raw in data["settings"].items():
        spec = FIELDS_BY_NAME.get(name)
        if spec is None:
            warnings.append(f"Réglage inconnu ignoré : {name}.")
            continue
        try:
            values[name] = _coerce(spec, raw)
        except ValueError as exc:
            warnings.append(f"{spec.label} : {exc} ; valeur par défaut utilisée.")
    cfg = replace(base, **values)
    errors = validate(cfg)
    if errors:
        return base, [*warnings, *errors, "Réglages incohérents : valeurs par défaut utilisées."]
    return cfg, warnings


def save_config(cfg: Config, path: Path = SETTINGS_PATH) -> None:
    """Enregistre les réglages modifiés (écriture atomique) ; lève ValueError si incohérent."""
    errors = validate(cfg)
    if errors:
        raise ValueError(" ".join(errors))
    data = {"format_version": FORMAT_VERSION, "settings": changed_values(cfg)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def with_value(cfg: Config, name: str, value: Value) -> Config:
    """Copie de la configuration avec un réglage modifié (valeur vérifiée)."""
    return replace(cfg, **{name: _coerce(FIELDS_BY_NAME[name], value)})


assert all(f.name in {x.name for x in fields(Config)} for f in FIELDS)
