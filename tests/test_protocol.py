"""Tests de la machine à états du protocole (horloge simulée = blocs d'échantillons)."""

import numpy as np
import pytest

from a2m.core.config import Config
from a2m.core.protocol import (
    Phase,
    ProtocolPlan,
    ProtocolRunner,
    ProtocolSettings,
    RunnerState,
)

FS = 100.0  # fréquence réduite : calendriers courts et lisibles


def _settings(**overrides: object) -> ProtocolSettings:
    values: dict[str, object] = {
        "gestures": ("main_fermee", "pince"),
        "gesture_s": 1.0,
        "rest_s": 0.5,
        "lead_in_s": 0.3,
        "reps": 2,
        "shuffle": False,
        "transition_pre_s": 0.1,
        "transition_post_s": 0.2,
    }
    values.update(overrides)
    return ProtocolSettings.from_config(Config(), **values)


def test_defaults_from_config() -> None:
    s = ProtocolSettings.from_config(Config())
    assert s.gestures == ("main_ouverte", "main_fermee", "pince", "pointer")
    assert s.rest_label == "repos"
    assert (s.gesture_s, s.rest_s, s.reps) == (4.0, 3.0, 5)
    assert s.n_trials == 20
    assert s.total_s == pytest.approx(3.0 + 20 * 7.0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"gestures": ()},
        {"gestures": ("pince", "pince")},
        {"reps": 0},
        {"gesture_s": 0.3},  # ≤ marges (0,1 + 0,2)
        {"rest_s": 0.2},
        {"lead_in_s": -1.0},
    ],
)
def test_invalid_settings(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _settings(**overrides)


def test_shuffle_without_seed_draws_one() -> None:
    s = _settings(shuffle=True)
    assert s.seed is not None


def test_plan_segments_fixed_order() -> None:
    plan = ProtocolPlan(_settings(), FS)
    phases = [(seg.phase, seg.label, seg.rep, seg.trial) for seg in plan.segments]
    assert phases == [
        (Phase.REST, "repos", 0, 0),
        (Phase.GESTURE, "main_fermee", 1, 1),
        (Phase.REST, "repos", 1, 1),
        (Phase.GESTURE, "pince", 1, 2),
        (Phase.REST, "repos", 1, 2),
        (Phase.GESTURE, "main_fermee", 2, 3),
        (Phase.REST, "repos", 2, 3),
        (Phase.GESTURE, "pince", 2, 4),
        (Phase.REST, "repos", 2, 4),
    ]
    # Segments contigus, durées en échantillons.
    for a, b in zip(plan.segments, plan.segments[1:]):
        assert a.stop == b.start
    assert plan.segments[1].stop - plan.segments[1].start == 100
    assert plan.total_samples == 30 + 4 * 150


def test_shuffle_is_reproducible_and_covers_each_round() -> None:
    gestures = ("repos", "main_ouverte", "main_fermee", "pince", "pointer")
    a = ProtocolPlan(_settings(gestures=gestures, reps=4, shuffle=True, seed=7), FS)
    b = ProtocolPlan(_settings(gestures=gestures, reps=4, shuffle=True, seed=7), FS)
    order_a = [s.label for s in a.segments if s.phase is Phase.GESTURE]
    order_b = [s.label for s in b.segments if s.phase is Phase.GESTURE]
    assert order_a == order_b
    for r in range(4):  # chaque tour présente chaque geste une fois
        assert sorted(order_a[r * 5 : (r + 1) * 5]) == sorted(gestures)
    assert order_a != list(gestures) * 4  # mélangé (graine 7)


def test_labels_and_valid_margins() -> None:
    plan = ProtocolPlan(_settings(), FS)
    ann = plan.annotate(0, plan.total_samples)
    # Premier geste : échantillons 30 à 129.
    assert ann.labels[29] == "repos" and ann.labels[30] == "main_fermee"
    assert ann.labels[129] == "main_fermee" and ann.labels[130] == "repos"
    assert ann.reps[0] == 0 and ann.reps[30] == 1 and ann.reps[130] == 1
    # Marges : 0,1 s avant (10 éch.) et 0,2 s après (20 éch.) chaque transition.
    assert ann.valid[19] == 1
    assert not ann.valid[20:50].any()
    assert ann.valid[50] == 1
    assert ann.valid[119] == 1 and not ann.valid[120:150].any() and ann.valid[150] == 1
    # Tout le reste est valide.
    n_transitions = sum(a.label != b.label for a, b in zip(plan.segments, plan.segments[1:]))
    assert int((ann.valid == 0).sum()) == n_transitions * 30


def test_no_margin_between_rest_and_rest_gesture() -> None:
    plan = ProtocolPlan(_settings(gestures=("repos", "pince"), reps=1), FS)
    ann = plan.annotate(0, plan.total_samples)
    # Repos initial → geste « repos » : même étiquette, pas de transition.
    assert ann.valid[25:35].all()


def test_runner_irregular_blocks_match_plan() -> None:
    plan = ProtocolPlan(_settings(), FS)
    runner = ProtocolRunner(plan)
    runner.start()
    rng = np.random.default_rng(0)
    labels: list[str] = []
    starts: list[int] = []
    while runner.is_running:
        ann = runner.feed(int(rng.integers(1, 37)))
        starts.append(ann.start)
        labels.extend(ann.labels)
    assert runner.state is RunnerState.FINISHED
    assert runner.position == plan.total_samples
    assert labels == list(plan.annotate(0, plan.total_samples).labels)
    assert starts == sorted(starts)


def test_runner_last_block_is_truncated() -> None:
    plan = ProtocolPlan(_settings(), FS)
    runner = ProtocolRunner(plan)
    runner.start()
    runner.feed(plan.total_samples - 5)
    ann = runner.feed(50)
    assert len(ann) == 5
    assert runner.state is RunnerState.FINISHED
    with pytest.raises(RuntimeError):
        runner.feed(1)


def test_runner_states() -> None:
    runner = ProtocolRunner(ProtocolPlan(_settings(), FS))
    with pytest.raises(RuntimeError):
        runner.feed(10)
    runner.start()
    with pytest.raises(RuntimeError):
        runner.start()
    runner.feed(10)
    runner.cancel()
    assert runner.state is RunnerState.CANCELLED
    runner.cancel()  # sans effet
    with pytest.raises(RuntimeError):
        runner.feed(10)


def test_cue_countdown_and_progress() -> None:
    plan = ProtocolPlan(_settings(), FS)
    runner = ProtocolRunner(plan)
    runner.start()

    cue = runner.cue()
    assert cue.phase is Phase.REST and cue.trial == 0 and cue.n_trials == 4
    assert cue.next_gesture == "main_fermee"
    assert cue.seconds_to_next_gesture == pytest.approx(0.3)

    runner.feed(55)  # au milieu du premier geste
    cue = runner.cue()
    assert (cue.phase, cue.label, cue.trial, cue.rep) == (Phase.GESTURE, "main_fermee", 1, 1)
    assert cue.segment_remaining_s == pytest.approx(0.75)
    assert cue.segment_progress == pytest.approx(0.25)
    assert cue.next_gesture == "pince"
    assert cue.seconds_to_next_gesture == pytest.approx(1.25)

    runner.feed(plan.total_samples)
    cue = runner.cue()
    assert cue.progress == 1.0 and cue.next_gesture is None
