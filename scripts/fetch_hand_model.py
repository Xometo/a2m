"""Télécharge la Brunel Hand (Open Bionics) et prépare le modèle 3D articulé.

Le STL assemblé de la main droite est téléchargé depuis le dépôt GitHub
d'Open Bionics, découpé en pièces articulées (`a2m.ui.hand_asset`) et
enregistré en `.npz` dans `assets/hand/` (ignoré par git : les fichiers
d'Open Bionics ne sont pas redistribués avec ce projet).

Licence : le dépôt Brunel ne contient pas de fichier de licence. Open Bionics
publie ses autres conceptions sous CC BY-SA 4.0. Usage local uniquement ;
vérifier auprès d'Open Bionics avant toute diffusion.

Usage :
    python scripts/fetch_hand_model.py
    python scripts/fetch_hand_model.py --stl chemin/BrunelRightHand.stl   # sans téléchargement
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

from a2m.core.config import Config
from a2m.ui.hand_asset import build_brunel_rig, read_stl

SOURCE_URL = (
    "https://raw.githubusercontent.com/Open-Bionics/Brunel/master/"
    "STLs/BrunelRightHand/BrunelRightHand.stl"
)
ATTRIBUTION = "Brunel Hand 2.0, Open Bionics (github.com/Open-Bionics/Brunel)"
MAX_BYTES = 100_000_000  # garde-fou : le fichier attendu fait ~29 Mo


def download(url: str, dest: Path) -> None:
    """Télécharge `url` dans `dest` (via un fichier temporaire)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "a2m-fetch-hand-model"})
    with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
        total = 0
        while chunk := response.read(1 << 20):
            total += len(chunk)
            if total > MAX_BYTES:
                raise RuntimeError(f"Fichier anormalement gros (> {MAX_BYTES} octets)")
            out.write(chunk)
            print(f"\r  {total / 1e6:5.1f} Mo", end="", flush=True)
    print()
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée."""
    cfg = Config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stl", type=Path, help="STL assemblé déjà téléchargé")
    parser.add_argument("--out", type=Path, default=cfg.hand_model_path, help="fichier .npz")
    parser.add_argument("--keep-stl", action="store_true", help="garder le STL téléchargé")
    args = parser.parse_args(argv)

    stl = args.stl
    if stl is None:
        stl = args.out.with_name("BrunelRightHand.stl")
        print(f"Téléchargement de {SOURCE_URL}")
        try:
            download(SOURCE_URL, stl)
        except (OSError, RuntimeError) as exc:
            print(f"Échec du téléchargement : {exc}", file=sys.stderr)
            return 2

    print("Préparation du modèle articulé...")
    t0 = time.monotonic()
    try:
        rig = build_brunel_rig(read_stl(stl), source=ATTRIBUTION)
    except ValueError as exc:
        print(f"Modèle inutilisable : {exc}", file=sys.stderr)
        return 2
    rig.save(args.out)
    print(
        f"{len(rig.parts)} pièces, {rig.n_triangles} triangles, "
        f"{time.monotonic() - t0:.1f} s -> {args.out}"
    )
    if args.stl is None and not args.keep_stl:
        stl.unlink(missing_ok=True)
    print(f"Source : {ATTRIBUTION}. Usage local ; voir la licence dans l'en-tête du script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
