"""Couverture des gestes × sessions : répétitions enregistrées et objectif d'entraînement.

Sans Qt. La validation par session (leave-one-session-out) n'a de sens qu'avec
plusieurs sessions variées : l'objectif par défaut (`Config`) est d'au moins
3 sessions sur 2 jours différents, chaque geste présent dans chacune.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd

from a2m.core.sessions import SessionSummary


def label_reps(summary: SessionSummary) -> dict[str, int]:
    """Répétitions de chaque geste dans une session.

    Tirées du protocole (JSON) : une session n'est enregistrée que complète.
    Sans métadonnées, comptées dans le CSV (tours distincts par étiquette).
    """
    if summary.gestures and summary.reps:
        return {g: summary.reps for g in summary.gestures}
    try:
        df = pd.read_csv(summary.csv_path, usecols=["label", "rep"], dtype={"label": str})
    except (OSError, ValueError):
        return {}
    df = df[df["rep"] > 0]
    return {str(k): int(v) for k, v in df.groupby("label")["rep"].nunique().items()}


@dataclass(frozen=True)
class Coverage:
    """Tableau gestes × sessions (sessions de la plus récente à la plus ancienne)."""

    gestures: tuple[str, ...]
    sessions: tuple[SessionSummary, ...]
    counts: tuple[tuple[int, ...], ...]  # counts[g][s] : répétitions du geste g dans la session s
    min_sessions: int
    min_days: int

    @property
    def totals(self) -> tuple[int, ...]:
        """Répétitions totales par geste."""
        return tuple(sum(row) for row in self.counts)

    @property
    def days(self) -> set[date]:
        """Jours distincts d'enregistrement."""
        return {s.created_at.date() for s in self.sessions if s.created_at is not None}

    def sessions_with(self, gesture: str) -> int:
        """Nombre de sessions où le geste est présent."""
        row = self.counts[self.gestures.index(gesture)]
        return sum(1 for n in row if n > 0)

    @property
    def missing(self) -> list[str]:
        """Gestes présents dans moins de `min_sessions` sessions."""
        return [g for g in self.gestures if self.sessions_with(g) < self.min_sessions]

    @property
    def ready(self) -> bool:
        """Objectif atteint : assez de sessions, de jours, chaque geste dans assez de sessions."""
        return (
            len(self.sessions) >= self.min_sessions
            and len(self.days) >= self.min_days
            and not self.missing
        )


def compute_coverage(
    sessions: Sequence[SessionSummary],
    gestures: Sequence[str],
    min_sessions: int,
    min_days: int,
) -> Coverage:
    """Construit la couverture ; les gestes inattendus trouvés dans les sessions sont ajoutés."""
    per_session = [label_reps(s) for s in sessions]
    rows = list(dict.fromkeys(gestures))
    for reps in per_session:
        rows += [g for g in reps if g not in rows]
    counts = tuple(tuple(reps.get(g, 0) for reps in per_session) for g in rows)
    return Coverage(tuple(rows), tuple(sessions), counts, min_sessions, min_days)
