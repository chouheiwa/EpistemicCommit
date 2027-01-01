"""Layer 1: Monotonic-Epoch Auto-Director Voice Gate & S0-NaiveFIFO Baseline.

Every speech task carries `(eed, seq, clip_id, persona)`.
Any EED mutation or clip advance fences stale in-flight audio BEFORE playback
(zero stale-clip audio plays, zero抢话/overlap), while bounded phase watchdogs
(default 12 s commentary / 25 s TTS synth / 75 s playback) eliminate deadlocks
under slow RTF=1.44 local neural TTS.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class WatchdogConfig:
    post_voice_pause_ms: float = 1000.0
    fallback_cadence_pause_ms: float = 1400.0
    fallback_subtitle_read_ms: float = 2200.0
    max_commentary_wait_ms: float = 12_000.0
    max_tts_synth_wait_ms: float = 25_000.0
    max_tts_playback_wait_ms: float = 75_000.0


@dataclass(frozen=True)
class SpeechToken:
    eed: str
    seq: int
    clip_id: str
    persona: str


@dataclass(frozen=True)
class GateDecision:
    action: str  # "continue_clip" | "hold_for_voice" | "schedule_advance"
    reason: str
    delay_ms: Optional[float] = None
    watchdog_triggered: bool = False


@dataclass
class PlaybackHandle:
    """Explicit handle representing an active physical audio stream that can be cancelled/stopped."""

    token: SpeechToken
    _cancelled_event: threading.Event = field(default_factory=threading.Event, repr=False)
    cancelled_at_ms: Optional[float] = None

    def cancel(self, now_ms: Optional[float] = None) -> float:
        if not self._cancelled_event.is_set():
            self.cancelled_at_ms = float(now_ms if now_ms is not None else time.perf_counter() * 1000.0)
            self._cancelled_event.set()
        return float(self.cancelled_at_ms if self.cancelled_at_ms is not None else time.perf_counter() * 1000.0)

    @property
    def cancelled(self) -> bool:
        return self._cancelled_event.is_set()

    @property
    def is_active(self) -> bool:
        return not self._cancelled_event.is_set()


class EpochDirectorVoiceGate:
    """Thread-safe monotonic-epoch Auto-Director Voice Gate with explicit physical stream cancellation."""

    def __init__(self, config: WatchdogConfig = WatchdogConfig()) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._seq = 0
        self._active_clip_id: str = ""
        self._active_eed: str = ""
        self._active_persona: str = ""
        self._voice_phase: str = "idle"  # idle | synthesizing | playing | ended | blocked | error | stopped
        self._playing_token: Optional[SpeechToken] = None
        self._active_handle: Optional[PlaybackHandle] = None
        self.fenced_stale_audio_count = 0
        self.overlap_prevented_count = 0
        self.physical_cancellations = 0
        self.watchdog_escapes = 0
        self.played_tokens: list[SpeechToken] = []

    def _cancel_active_playback_locked(self, now_ms: Optional[float] = None) -> bool:
        did_cancel = False
        if self._active_handle is not None and self._active_handle.is_active:
            self._active_handle.cancel(now_ms=now_ms)
            self.physical_cancellations += 1
            did_cancel = True
        self._active_handle = None
        self._playing_token = None
        return did_cancel

    def cancel_active_playback(self, now_ms: Optional[float] = None) -> bool:
        """Deterministically cancel any currently playing physical PlaybackHandle."""
        with self._lock:
            did_cancel = self._cancel_active_playback_locked(now_ms=now_ms)
            if did_cancel:
                self._voice_phase = "stopped"
            return did_cancel

    def activate_clip(self, clip_id: str, eed: str, persona: str) -> SpeechToken:
        """Advance to a new clip or new EED, stopping any playing stream & fencing older tokens."""
        with self._lock:
            self._cancel_active_playback_locked()
            self._seq += 1
            self._active_clip_id = str(clip_id)
            self._active_eed = str(eed)
            self._active_persona = str(persona)
            self._voice_phase = "synthesizing"
            return SpeechToken(
                eed=self._active_eed,
                seq=self._seq,
                clip_id=self._active_clip_id,
                persona=self._active_persona,
            )

    def notify_eed_mutation(self, new_eed: str) -> SpeechToken:
        """Stop physical playback & fence all in-flight audio immediately when EED mutates mid-clip."""
        with self._lock:
            self._cancel_active_playback_locked()
            self._seq += 1
            self._active_eed = str(new_eed)
            self._voice_phase = "stopped"
            return SpeechToken(
                eed=self._active_eed,
                seq=self._seq,
                clip_id=self._active_clip_id,
                persona=self._active_persona,
            )

    def try_begin_playback(self, token: SpeechToken, handle: Optional[PlaybackHandle] = None) -> bool:
        """Attempt to begin audio playback. Fails closed if token is stale or another valid stream is speaking."""
        with self._lock:
            if (
                token.seq != self._seq
                or token.eed != self._active_eed
                or token.clip_id != self._active_clip_id
                or token.persona != self._active_persona
            ):
                self.fenced_stale_audio_count += 1
                if handle is not None:
                    handle.cancel()
                return False
            if self._voice_phase == "playing" and self._active_handle is not None and self._active_handle.is_active:
                self.overlap_prevented_count += 1
                if handle is not None:
                    handle.cancel()
                return False
            self._voice_phase = "playing"
            self._playing_token = token
            self._active_handle = handle or PlaybackHandle(token=token)
            self.played_tokens.append(token)
            return True

    def finish_playback(self, token: SpeechToken, status: str = "ended") -> bool:
        """Mark playback complete only if token still matches active (seq, eed, clip_id, persona)."""
        with self._lock:
            if (
                token.seq != self._seq
                or token.eed != self._active_eed
                or token.clip_id != self._active_clip_id
                or token.persona != self._active_persona
            ):
                self.fenced_stale_audio_count += 1
                return False
            self._voice_phase = status
            if self._active_handle is not None:
                self._active_handle.cancel()
            self._active_handle = None
            self._playing_token = None
            return True

    def evaluate_advance(
        self,
        *,
        video_completed_pass: bool,
        voice_enabled: bool,
        commentary_ready: bool,
        commentary_error: bool,
        has_commentary_text: bool,
        waiting_since_end_ms: float,
        voice_phase_elapsed_ms: float,
        token: Optional[SpeechToken] = None,
    ) -> GateDecision:
        """Decide whether to hold the clip for voice or advance safely (never deadlocks)."""
        if not video_completed_pass:
            return GateDecision("continue_clip", "clip_in_progress", None)
        if not voice_enabled:
            return GateDecision("schedule_advance", "voice_disabled", self.config.fallback_cadence_pause_ms)

        with self._lock:
            if not commentary_ready:
                if commentary_error:
                    return GateDecision("schedule_advance", "commentary_error", self.config.fallback_subtitle_read_ms)
                if waiting_since_end_ms >= self.config.max_commentary_wait_ms:
                    self.watchdog_escapes += 1
                    return GateDecision(
                        "schedule_advance",
                        "commentary_timeout",
                        self.config.post_voice_pause_ms,
                        watchdog_triggered=True,
                    )
                return GateDecision("hold_for_voice", "loading_commentary", None)

            if not has_commentary_text:
                return GateDecision("schedule_advance", "no_commentary", self.config.fallback_cadence_pause_ms)

            # Resolve effective phase fenced by (seq, eed, clip_id, persona)
            if token is not None and (
                token.seq != self._seq
                or token.eed != self._active_eed
                or token.clip_id != self._active_clip_id
            ):
                eff_phase = "synthesizing"
            else:
                eff_phase = self._voice_phase

            if eff_phase == "ended":
                return GateDecision("schedule_advance", "voice_ended", self.config.post_voice_pause_ms)
            if eff_phase in ("blocked", "error", "stopped"):
                return GateDecision(
                    "schedule_advance",
                    f"voice_{eff_phase}",
                    self.config.fallback_subtitle_read_ms,
                )
            if eff_phase in ("idle", "synthesizing"):
                if voice_phase_elapsed_ms >= self.config.max_tts_synth_wait_ms:
                    self._cancel_active_playback_locked()
                    self.watchdog_escapes += 1
                    return GateDecision(
                        "schedule_advance",
                        "synthesis_timeout",
                        self.config.fallback_subtitle_read_ms,
                        watchdog_triggered=True,
                    )
                return GateDecision("hold_for_voice", "synthesizing_voice", None)

            # eff_phase == "playing"
            if voice_phase_elapsed_ms >= self.config.max_tts_playback_wait_ms:
                self._cancel_active_playback_locked()
                self.watchdog_escapes += 1
                return GateDecision(
                    "schedule_advance",
                    "playback_timeout",
                    self.config.fallback_subtitle_read_ms,
                    watchdog_triggered=True,
                )
            return GateDecision("hold_for_voice", "speaking_voice", None)


class NaiveFIFODirector:
    """S0-NaiveFIFO baseline: no epoch fence, no overlap lock, unbounded wait under TTS stall."""

    def __init__(self) -> None:
        self._active_clip_id = ""
        self._active_eed = ""
        self._playing = False
        self.stale_plays = 0
        self.overlap_plays = 0
        self.deadlocks = 0
        self.played_tokens: list[SpeechToken] = []

    def activate_clip(self, clip_id: str, eed: str, persona: str) -> SpeechToken:
        self._active_clip_id = clip_id
        self._active_eed = eed
        return SpeechToken(eed=eed, seq=0, clip_id=clip_id, persona=persona)

    def notify_eed_mutation(self, new_eed: str) -> None:
        self._active_eed = new_eed

    def try_begin_playback(self, token: SpeechToken) -> bool:
        # Naive FIFO blindly plays whatever finishes synthesizing!
        if token.clip_id != self._active_clip_id or token.eed != self._active_eed:
            self.stale_plays += 1
        if self._playing:
            self.overlap_plays += 1
        self._playing = True
        self.played_tokens.append(token)
        return True

    def finish_playback(self, token: SpeechToken) -> None:
        self._playing = False

    def evaluate_advance(self, *, video_completed_pass: bool, voice_ended: bool, stalled: bool) -> GateDecision:
        if not video_completed_pass:
            return GateDecision("continue_clip", "clip_in_progress", None)
        if voice_ended:
            return GateDecision("schedule_advance", "voice_ended", 1000.0)
        if stalled:
            self.deadlocks += 1
        return GateDecision("hold_for_voice", "unbounded_wait", None)
