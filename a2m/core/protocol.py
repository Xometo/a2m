"""Protocole d'enregistrement guidé : calendrier des consignes et machine à états.

L'horloge du protocole est l'**index d'échantillon**, pas l'horloge système :
la machine avance du nombre d'échantillons reçus. Chaque échantillon reçoit
donc exactement l'étiquette de la consigne affichée à son instant, même si
l'interface prend du retard, et les tests n'ont qu'à « nourrir » la machine
avec des tailles de blocs.

Déroulé : repos initial, puis pour chaque essai un geste suivi d'un repos.
Un tour présente chaque geste une fois ; il y a `reps` tours. Le compte à
rebours est affiché par l'interface pendant la fin du repos précédent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt

from a2m.core.config import Config


class Phase(StrEnum):
    """Type de segment du protocole."""

    REST = "rest"
    GESTURE = "gesture"


class RunnerState(StrEnum):
    """État de la machine à états."""

    IDLE = "idle"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class ProtocolSettings:
    """Paramètres d'une séance (copiés dans le JSON de la session)."""

    gestures: tuple[str, ...]
    gesture_s: float
    rest_s: float
    lead_in_s: float
    reps: int
    shuffle: bool
    seed: int | None
    transition_pre_s: float
    transition_post_s: float
    rest_label: str

    def __post_init__(self) -> None:
        if not self.gestures:
            raise ValueError("Choisir au moins un geste.")
        if len(set(self.gestures)) != len(self.gestures):
            raise ValueError("Un geste apparaît plusieurs fois dans la séquence.")
        if self.reps < 1:
            raise ValueError("Le nombre de répétitions doit être au moins 1.")
        if self.lead_in_s < 0 or self.transition_pre_s < 0 or self.transition_post_s < 0:
            raise ValueError("Les durées ne peuvent pas être négatives.")
        margin = self.transition_pre_s + self.transition_post_s
        if self.gesture_s <= margin or self.rest_s <= margin:
            raise ValueError(
                f"Geste et repos doivent durer plus que les marges de transition ({margin:g} s)."
            )
        if self.shuffle and self.seed is None:
            raise ValueError("Un ordre aléatoire exige une graine (pour la reproductibilité).")

    @classmethod
    def from_config(cls, cfg: Config, **overrides: Any) -> ProtocolSettings:
        """Construit les paramètres depuis la configuration, avec surcharges éventuelles.

        Si l'ordre est aléatoire sans graine fournie, une graine est tirée
        ici pour pouvoir être enregistrée avec la session.
        """
        values: dict[str, Any] = {
            "gestures": tuple(cfg.gestures),
            "gesture_s": cfg.protocol_gesture_s,
            "rest_s": cfg.protocol_rest_s,
            "lead_in_s": cfg.protocol_lead_in_s,
            "reps": cfg.protocol_reps,
            "shuffle": cfg.protocol_shuffle,
            "seed": None,
            "transition_pre_s": cfg.transition_pre_s,
            "transition_post_s": cfg.transition_post_s,
            "rest_label": cfg.rest_label,
        }
        values.update(overrides)
        values["gestures"] = tuple(values["gestures"])
        if values["shuffle"] and values["seed"] is None:
            values["seed"] = int(np.random.default_rng().integers(2**31))
        return cls(**values)

    @property
    def n_trials(self) -> int:
        """Nombre total d'essais (gestes présentés)."""
        return self.reps * len(self.gestures)

    @property
    def total_s(self) -> float:
        """Durée totale de la séance en secondes."""
        return self.lead_in_s + self.n_trials * (self.gesture_s + self.rest_s)

    def to_dict(self) -> dict[str, Any]:
        """Représentation sérialisable en JSON."""
        data = asdict(self)
        data["gestures"] = list(self.gestures)
        return data


@dataclass(frozen=True)
class Segment:
    """Intervalle d'échantillons [start, stop) avec une consigne constante."""

    phase: Phase
    label: str
    rep: int  # tour (1..reps) ; 0 pour le repos initial
    trial: int  # essai (1..n_trials) ; le repos suivant un geste garde son numéro
    start: int
    stop: int


@dataclass(frozen=True)
class BlockAnnotation:
    """Étiquettes d'un bloc d'échantillons consécutifs."""

    start: int  # index du premier échantillon depuis le début de la séance
    labels: npt.NDArray[np.object_]
    reps: npt.NDArray[np.int32]
    valid: npt.NDArray[np.uint8]

    def __len__(self) -> int:
        return len(self.labels)


@dataclass(frozen=True)
class Cue:
    """Ce que l'interface doit afficher à un instant donné."""

    phase: Phase
    label: str
    rep: int
    trial: int
    n_trials: int
    segment_remaining_s: float
    segment_progress: float  # 0..1 dans le segment courant
    next_gesture: str | None
    seconds_to_next_gesture: float | None
    elapsed_s: float
    total_s: float

    @property
    def progress(self) -> float:
        """Avancement global 0..1."""
        return min(self.elapsed_s / self.total_s, 1.0) if self.total_s > 0 else 1.0


class ProtocolPlan:
    """Calendrier complet d'une séance, calculé d'avance en échantillons.

    Les étiquettes, numéros de tour et validité de chaque échantillon sont
    précalculés (quelques centaines de milliers d'entiers pour une séance
    de quelques minutes à 1 kHz).
    """

    def __init__(self, settings: ProtocolSettings, fs: float) -> None:
        if fs <= 0:
            raise ValueError(f"fs invalide : {fs}")
        self.settings = settings
        self.fs = fs
        self.segments: tuple[Segment, ...] = tuple(self._build_segments())
        self.total_samples = self.segments[-1].stop
        self.label_table: tuple[str, ...] = tuple(
            dict.fromkeys([settings.rest_label, *settings.gestures])
        )
        self._starts = np.array([s.start for s in self.segments], dtype=np.int64)
        gesture_segs = [s for s in self.segments if s.phase is Phase.GESTURE]
        self._gesture_starts = np.array([s.start for s in gesture_segs], dtype=np.int64)
        self._gesture_labels = [s.label for s in gesture_segs]
        self._codes, self._reps, self._valid = self._build_arrays()

    @property
    def n_trials(self) -> int:
        """Nombre d'essais."""
        return self.settings.n_trials

    def _samples(self, seconds: float) -> int:
        return int(round(seconds * self.fs))

    def _build_segments(self) -> list[Segment]:
        s = self.settings
        rng = np.random.default_rng(s.seed)
        n_gesture = self._samples(s.gesture_s)
        n_rest = self._samples(s.rest_s)
        segments: list[Segment] = []
        pos = self._samples(s.lead_in_s)
        if pos > 0:
            segments.append(Segment(Phase.REST, s.rest_label, 0, 0, 0, pos))
        trial = 0
        for rep in range(1, s.reps + 1):
            order = list(s.gestures)
            if s.shuffle:
                rng.shuffle(order)
            for gesture in order:
                trial += 1
                segments.append(Segment(Phase.GESTURE, gesture, rep, trial, pos, pos + n_gesture))
                pos += n_gesture
                segments.append(Segment(Phase.REST, s.rest_label, rep, trial, pos, pos + n_rest))
                pos += n_rest
        return segments

    def _build_arrays(
        self,
    ) -> tuple[npt.NDArray[np.int16], npt.NDArray[np.int32], npt.NDArray[np.uint8]]:
        codes = np.empty(self.total_samples, dtype=np.int16)
        reps = np.empty(self.total_samples, dtype=np.int32)
        valid = np.ones(self.total_samples, dtype=np.uint8)
        index = {label: i for i, label in enumerate(self.label_table)}
        for seg in self.segments:
            codes[seg.start : seg.stop] = index[seg.label]
            reps[seg.start : seg.stop] = seg.rep
        pre = self._samples(self.settings.transition_pre_s)
        post = self._samples(self.settings.transition_post_s)
        for prev, nxt in zip(self.segments, self.segments[1:]):
            if prev.label != nxt.label:  # repos → geste « repos » : pas de transition
                b = nxt.start
                valid[max(b - pre, 0) : min(b + post, self.total_samples)] = 0
        return codes, reps, valid

    def segment_at(self, sample: int) -> Segment:
        """Segment contenant l'échantillon `sample` (borné à la séance)."""
        sample = min(max(sample, 0), self.total_samples - 1)
        i = int(np.searchsorted(self._starts, sample, side="right")) - 1
        return self.segments[i]

    def annotate(self, start: int, n: int) -> BlockAnnotation:
        """Étiquettes des échantillons [start, start + n) (doit rester dans la séance)."""
        if start < 0 or n < 0 or start + n > self.total_samples:
            raise ValueError(f"Intervalle [{start}, {start + n}) hors séance")
        sl = slice(start, start + n)
        labels = np.asarray(self.label_table, dtype=object)[self._codes[sl]]
        return BlockAnnotation(start, labels, self._reps[sl].copy(), self._valid[sl].copy())

    def next_gesture_after(self, sample: int) -> tuple[str, int] | None:
        """Prochain geste commençant strictement après `sample` : (étiquette, début)."""
        i = int(np.searchsorted(self._gesture_starts, sample, side="right"))
        if i >= len(self._gesture_starts):
            return None
        return self._gesture_labels[i], int(self._gesture_starts[i])


class ProtocolRunner:
    """Machine à états d'une séance, avancée par blocs d'échantillons.

    IDLE → start() → RUNNING → (fin du calendrier) → FINISHED
                             → cancel()           → CANCELLED
    """

    def __init__(self, plan: ProtocolPlan) -> None:
        self.plan = plan
        self._state = RunnerState.IDLE
        self._position = 0

    @property
    def state(self) -> RunnerState:
        """État courant."""
        return self._state

    @property
    def position(self) -> int:
        """Nombre d'échantillons consommés depuis le début de la séance."""
        return self._position

    @property
    def is_running(self) -> bool:
        """Vrai pendant la séance."""
        return self._state is RunnerState.RUNNING

    def start(self) -> None:
        """Démarre la séance (une seule fois)."""
        if self._state is not RunnerState.IDLE:
            raise RuntimeError(f"Impossible de démarrer depuis l'état {self._state}")
        self._state = RunnerState.RUNNING

    def cancel(self) -> None:
        """Annule la séance en cours (sans effet si elle n'est pas en cours)."""
        if self._state is RunnerState.RUNNING:
            self._state = RunnerState.CANCELLED

    def feed(self, n: int) -> BlockAnnotation:
        """Consomme `n` échantillons et renvoie leurs étiquettes.

        Si le bloc dépasse la fin de la séance, seuls les échantillons
        restants sont annotés (l'annotation est alors plus courte que `n`)
        et la machine passe à FINISHED.
        """
        if self._state is not RunnerState.RUNNING:
            raise RuntimeError(f"feed() hors séance (état {self._state})")
        take = min(n, self.plan.total_samples - self._position)
        annotation = self.plan.annotate(self._position, take)
        self._position += take
        if self._position >= self.plan.total_samples:
            self._state = RunnerState.FINISHED
        return annotation

    def cue(self) -> Cue:
        """Consigne à afficher pour la position courante."""
        plan = self.plan
        fs = plan.fs
        pos = self._position
        seg = plan.segment_at(pos)
        done = pos >= plan.total_samples
        remaining = 0 if done else seg.stop - pos
        nxt = None if done else plan.next_gesture_after(pos)
        return Cue(
            phase=seg.phase,
            label=seg.label,
            rep=seg.rep,
            trial=seg.trial,
            n_trials=plan.n_trials,
            segment_remaining_s=remaining / fs,
            segment_progress=1.0 - remaining / (seg.stop - seg.start),
            next_gesture=nxt[0] if nxt else None,
            seconds_to_next_gesture=(nxt[1] - pos) / fs if nxt else None,
            elapsed_s=pos / fs,
            total_s=plan.total_samples / fs,
        )
