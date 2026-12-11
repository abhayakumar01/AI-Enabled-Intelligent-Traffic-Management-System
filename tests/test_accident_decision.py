from accident_decision import ALERT, COOLDOWN, CONFIRMED, NORMAL, AccidentDecision, DecisionConfig

FPS = 30


def run(decision, frames, probability, detector=None, stopped=0, classifier_every=3, start=0):
    results = []
    for index in range(start, start + frames):
        reading = probability if index % classifier_every == 0 else None
        results.append(decision.update(reading, detector, stopped))
    return results


def test_normal_traffic_never_alerts() -> None:
    decision = AccidentDecision(FPS)
    results = run(decision, 600, probability=0.1, detector=None, stopped=0)
    assert all(r.state == NORMAL and not r.alert and not r.confirmed for r in results)


def test_single_noisy_classifier_frame_does_not_alert() -> None:
    decision = AccidentDecision(FPS)
    results = run(decision, 30, 0.1) + [decision.update(0.99, None, 0)] + run(decision, 30, 0.1, start=31)
    assert not any(r.alert or r.confirmed for r in results)


def test_detector_and_motion_alone_never_alert_or_confirm() -> None:
    decision = AccidentDecision(FPS)
    results = run(decision, 600, probability=0.05, detector=0.9, stopped=4)
    assert not any(r.alert or r.confirmed for r in results)


def test_classifier_alone_alerts_but_does_not_confirm() -> None:
    decision = AccidentDecision(FPS)
    results = run(decision, 300, probability=0.97, detector=None, stopped=0)
    assert any(r.alert for r in results)
    assert not any(r.confirmed for r in results)


def test_classifier_with_detector_support_confirms_once_after_window() -> None:
    decision = AccidentDecision(FPS)
    results = run(decision, 600, probability=0.97, detector=0.6, stopped=0)
    events = [i for i, r in enumerate(results) if r.confirmed]
    assert len(events) == 1
    assert events[0] >= decision.confirm_frames - 1  # never earlier than the confirm window


def test_classifier_with_motion_support_confirms() -> None:
    decision = AccidentDecision(FPS)
    results = run(decision, 300, probability=0.95, detector=None, stopped=2)
    assert sum(r.confirmed for r in results) == 1


def test_no_second_event_during_cooldown_or_same_long_scene() -> None:
    cfg = DecisionConfig(cooldown_seconds=5.0)
    decision = AccidentDecision(FPS, cfg)
    results = run(decision, 30 * 60, probability=0.97, detector=0.7)
    assert sum(r.confirmed for r in results) == 1
    assert COOLDOWN in {r.state for r in results} or CONFIRMED in {r.state for r in results}


def test_second_accident_after_gate_drops_is_a_new_event() -> None:
    cfg = DecisionConfig(cooldown_seconds=5.0)
    decision = AccidentDecision(FPS, cfg)
    first = run(decision, 300, 0.97, detector=0.7)
    quiet = run(decision, 400, 0.05, start=300)
    second = run(decision, 300, 0.97, detector=0.7, start=700)
    assert sum(r.confirmed for r in first + quiet + second) == 2


def test_without_classifier_requires_motion_and_high_detector_confidence() -> None:
    decision = AccidentDecision(FPS, has_classifier=False)
    only_detector = run(decision, 400, probability=None, detector=0.95, stopped=0)
    assert not any(r.confirmed for r in only_detector)
    decision = AccidentDecision(FPS, has_classifier=False)
    with_motion = run(decision, 400, probability=None, detector=0.95, stopped=2)
    assert sum(r.confirmed for r in with_motion) == 1