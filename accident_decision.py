"""Accident decision logic: the classifier decides, the detector and motion only support.

Rules
-----
* The smoothed classifier probability (EMA) is the GATE. Without it nothing alerts or confirms.
* The detector (accident boxes) and motion (vehicles that stopped after moving) are SUPPORT.
  Support alone can never raise an alert or a confirmation.
* ALERT     : gate >= alert_threshold for most of the last alert_seconds.
* CONFIRMED : gate >= confirm_threshold for most of the last confirm_seconds
              AND at least one support signal was present in the recent window.
* After a confirmation the system holds, then stays in COOLDOWN, so one event = one snapshot/email.
* All timing is in seconds and converted with the video's fps.
* A single noisy frame cannot create or erase an alert (sliding window, not a hard reset).

If no classifier is loaded (has_classifier=False) the smoothed detector confidence is used as
the gate instead, with a higher threshold, and motion support becomes mandatory.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

NORMAL, CANDIDATE, ALERT, CONFIRMED, COOLDOWN = "NORMAL", "CANDIDATE", "ALERT", "CONFIRMED", "COOLDOWN"


@dataclass
class DecisionConfig:
    ema_alpha: float = 0.5            # weight of the newest classifier reading
    candidate_threshold: float = 0.50
    alert_threshold: float = 0.70
    confirm_threshold: float = 0.80
    alert_seconds: float = 1.0
    confirm_seconds: float = 2.5
    window_seconds: float = 3.0       # support signals are looked for in this window
    min_fraction: float = 0.70        # share of frames in the span that must be positive
    detector_min_conf: float = 0.25   # a detector box counts as support above this confidence
    support_min_fraction: float = 0.30
    min_stopped_vehicles: int = 1     # vehicles stopped after moving, for motion support
    hold_seconds: float = 5.0         # CONFIRMED stays visible this long
    cooldown_seconds: float = 45.0    # no new confirmation after an event
    no_classifier_threshold_boost: float = 0.10


@dataclass
class DecisionResult:
    state: str
    alert: bool
    confirmed: bool          # True only on the frame a NEW confirmed event starts (save snapshot / send email once)
    confirmed_active: bool   # True while the confirmed event is being held (for the on-screen banner)
    gate_score: float
    detector_support: bool
    motion_support: bool
    reasons: list[str] = field(default_factory=list)


class AccidentDecision:
    def __init__(self, fps: float, config: DecisionConfig | None = None, has_classifier: bool = True) -> None:
        self.cfg = config or DecisionConfig()
        self.fps = fps if fps and fps > 0 else 30.0
        self.has_classifier = has_classifier
        cfg = self.cfg
        self.alert_frames = max(1, math.ceil(cfg.alert_seconds * self.fps))
        self.confirm_frames = max(1, math.ceil(cfg.confirm_seconds * self.fps))
        self.window_frames = max(self.confirm_frames, math.ceil(cfg.window_seconds * self.fps))
        self.hold_frames = math.ceil(cfg.hold_seconds * self.fps)
        self.cooldown_frames = math.ceil(cfg.cooldown_seconds * self.fps)
        boost = 0.0 if has_classifier else cfg.no_classifier_threshold_boost
        self.alert_threshold = min(0.99, cfg.alert_threshold + boost)
        self.confirm_threshold = min(0.99, cfg.confirm_threshold + boost)
        self.ema = 0.0
        self._alert_hist: deque[bool] = deque(maxlen=self.window_frames)
        self._confirm_hist: deque[bool] = deque(maxlen=self.window_frames)
        self._detector_hist: deque[bool] = deque(maxlen=self.window_frames)
        self._motion_hist: deque[bool] = deque(maxlen=self.window_frames)
        self._since_confirm: int | None = None
        self._armed = True  # re-arms only after the gate has dropped, so one long scene = one event

    @staticmethod
    def _fraction(history: deque[bool], span: int) -> float | None:
        """Share of True in the last `span` entries, or None until `span` entries exist."""
        if len(history) < span:
            return None
        recent = list(history)[-span:]
        return sum(recent) / span

    def update(self, classifier_probability: float | None, detector_confidence: float | None, stopped_vehicles: int) -> DecisionResult:
        """Call once per frame.

        classifier_probability: accident probability when the classifier ran on THIS frame, else None
        detector_confidence   : best accident-box confidence on this frame, or None if no box
        stopped_vehicles      : tracked vehicles that stopped after having moved
        """
        cfg = self.cfg
        detector_present = detector_confidence is not None and detector_confidence >= cfg.detector_min_conf

        # Gate score
        if self.has_classifier:
            if classifier_probability is not None:
                self.ema = cfg.ema_alpha * classifier_probability + (1 - cfg.ema_alpha) * self.ema
        else:
            reading = detector_confidence if detector_confidence is not None else 0.0
            self.ema = cfg.ema_alpha * reading + (1 - cfg.ema_alpha) * self.ema

        if self.ema < cfg.candidate_threshold:
            self._armed = True
        motion_present = stopped_vehicles >= cfg.min_stopped_vehicles
        self._alert_hist.append(self.ema >= self.alert_threshold)
        self._confirm_hist.append(self.ema >= self.confirm_threshold)
        self._detector_hist.append(detector_present)
        self._motion_hist.append(motion_present)

        alert_fraction = self._fraction(self._alert_hist, self.alert_frames)
        confirm_fraction = self._fraction(self._confirm_hist, self.confirm_frames)
        alert_ok = alert_fraction is not None and alert_fraction >= cfg.min_fraction and self.ema >= self.alert_threshold
        confirm_ok = confirm_fraction is not None and confirm_fraction >= cfg.min_fraction and self.ema >= self.confirm_threshold

        detector_support = sum(self._detector_hist) / max(1, len(self._detector_hist)) >= cfg.support_min_fraction
        motion_support = sum(self._motion_hist) / max(1, len(self._motion_hist)) >= cfg.support_min_fraction
        # With a classifier either support signal is enough; without one, motion is mandatory.
        support = (detector_support or motion_support) if self.has_classifier else motion_support

        reasons: list[str] = []
        new_event = False
        if self._since_confirm is not None:
            self._since_confirm += 1
            if self._since_confirm >= self.cooldown_frames:
                self._since_confirm = None

        in_cooldown = self._since_confirm is not None
        if in_cooldown:
            state = CONFIRMED if self._since_confirm < self.hold_frames else COOLDOWN
            alert = False
            reasons.append("cooldown after a confirmed event")
        else:
            if confirm_ok and support and self._armed:
                new_event = True
                self._armed = False
                self._since_confirm = 0
                state = CONFIRMED
                alert = False
                reasons.append(f"gate {self.ema:.2f} sustained; support: detector={detector_support} motion={motion_support}")
            elif alert_ok and self._armed:
                state = ALERT
                alert = True
                if confirm_ok and not support:
                    reasons.append("gate is high but no detector/motion support yet")
                else:
                    reasons.append("gate sustained, waiting for confirmation")
            elif self.ema >= cfg.candidate_threshold:
                state = CANDIDATE
                alert = False
                reasons.append("possible accident, not sustained")
            else:
                state = NORMAL
                alert = False

        confirmed_active = self._since_confirm is not None and self._since_confirm < self.hold_frames
        return DecisionResult(state, alert, new_event, confirmed_active, self.ema, detector_support, motion_support, reasons)