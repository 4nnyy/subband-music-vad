"""
Pure-NumPy 16-Band Spectral Music-Proof Voice Activity Detector & Berouti/Wiener Denoiser.
Designed for real desktop voice agents where speakers play Spotify/YouTube while the user talks.
Author: Aniket Kumar Gupta (Annyy). License: MIT.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np

# 16 logarithmic sub-bands spanning 120 Hz -> 7800 Hz (bands 2..11 cover 300-3420 Hz human formants)
BAND_EDGES_HZ: tuple[float, ...] = (
    120.0, 200.0, 300.0, 420.0, 560.0, 740.0, 960.0, 1220.0,
    1540.0, 1920.0, 2360.0, 2860.0, 3420.0, 4100.0, 5000.0, 6400.0, 7800.0,
)


@dataclass(frozen=True)
class VadFrame:
    """Per-frame acoustic decision and diagnostic metrics."""

    is_speech: bool
    rms: float
    noise_floor: float
    vocal_ratio: float
    spectral_novelty: float
    score: float


def compute_subband_energies(pcm16: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Compute 16-band logarithmic FFT power energies for a PCM-16 mono chunk."""
    x = np.asarray(pcm16, dtype=np.float32).ravel()
    if x.size < 128:
        return np.zeros(len(BAND_EDGES_HZ) - 1, dtype=np.float32)
    win = x * np.hanning(x.size).astype(np.float32)
    power = (np.abs(np.fft.rfft(win)) ** 2).astype(np.float32)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / float(sample_rate))
    out = np.zeros(len(BAND_EDGES_HZ) - 1, dtype=np.float32)
    for i in range(len(BAND_EDGES_HZ) - 1):
        mask = (freqs >= BAND_EDGES_HZ[i]) & (freqs < BAND_EDGES_HZ[i + 1])
        if np.any(mask):
            out[i] = float(np.mean(power[mask]))
    return out


class SubbandMusicVAD:
    """
    Adaptive 16-band spectral Voice Activity Detector resilient to laptop speaker music & fan hum.

    Combines three orthogonal cues:
    1. Adaptive RMS floor tracking (handles quiet room vs loud music bed seamlessly)
    2. Vocal formant concentration (300-3420 Hz vs sub-bass/high-hat energy)
    3. 16-band Top-4 formant spectral novelty above the learned stationary background profile
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        min_rms: float = 160.0,
        rms_margin: float = 1.65,
        min_vocal_ratio: float = 0.24,
        novelty_threshold: float = 1.85,
        bg_alpha: float = 0.10,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.min_rms = float(min_rms)
        self.rms_margin = float(rms_margin)
        self.min_vocal_ratio = float(min_vocal_ratio)
        self.novelty_threshold = float(novelty_threshold)
        self.bg_alpha = max(0.02, min(0.35, float(bg_alpha)))

        self._profile: Optional[np.ndarray] = None
        self._noise_rms: float = float(min_rms) * 0.6
        self._frames_learned: int = 0

    def reset(self) -> None:
        self._profile = None
        self._noise_rms = self.min_rms * 0.6
        self._frames_learned = 0

    def warm_background(self, pcm16: np.ndarray) -> None:
        """Explicitly feed a known non-speech music/noise chunk into the background model."""
        x = np.asarray(pcm16, dtype=np.float32).ravel()
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        bands = compute_subband_energies(x, self.sample_rate)
        self._update_bg(rms, bands, alpha=max(self.bg_alpha, 0.20))

    def _update_bg(self, rms: float, bands: np.ndarray, alpha: Optional[float] = None) -> None:
        a = self.bg_alpha if alpha is None else float(alpha)
        if self._profile is None:
            self._profile = bands.copy()
            self._noise_rms = max(25.0, rms)
        else:
            self._profile = (1.0 - a) * self._profile + a * bands
            self._noise_rms = (1.0 - a) * self._noise_rms + a * max(25.0, rms)
        self._frames_learned += 1

    def analyze_frame(self, pcm16: np.ndarray) -> VadFrame:
        """Classify one PCM-16 mono chunk (recommended 30-50ms) and update background model on non-speech."""
        x = np.asarray(pcm16, dtype=np.float32).ravel()
        if x.size < 128:
            return VadFrame(False, 0.0, self._noise_rms, 0.0, 0.0, 0.0)

        rms = float(np.sqrt(np.mean(x * x)))
        bands = compute_subband_energies(x, self.sample_rate)

        total_e = float(np.sum(bands)) + 1e-6
        vocal_e = float(np.sum(bands[2:12]))
        vocal_ratio = vocal_e / total_e

        if self._profile is None or self._frames_learned < 3:
            novelty = 1.0 if rms < self.min_rms else 2.2
        else:
            v_cur = bands[2:12]
            bg_floor = max(1e-4, float(np.mean(self._profile)) * 1e-3)
            v_bg = np.maximum(self._profile[2:12], bg_floor)
            top4 = np.sort(v_cur / v_bg)[-4:]
            novelty = float(min(999.0, np.mean(top4)))

        rms_gate = max(self.min_rms, self._noise_rms * self.rms_margin)
        loud_enough = rms >= rms_gate
        is_vocal = vocal_ratio >= self.min_vocal_ratio
        novel_enough = novelty >= self.novelty_threshold

        # Strong novelty (>3.2x) in vocal formants can break through loud music even at slightly lower RMS margin
        is_speech = (loud_enough and is_vocal and novel_enough) or (
            rms >= max(self.min_rms, self._noise_rms * 1.18) and is_vocal and novelty >= 3.2
        )

        # Normalized confidence score in [0.0, 1.0]
        score = float(
            min(
                1.0,
                0.35 * min(1.5, rms / max(1.0, rms_gate))
                + 0.30 * min(1.5, vocal_ratio / max(0.05, self.min_vocal_ratio))
                + 0.35 * min(1.5, novelty / max(0.2, self.novelty_threshold)),
            )
            / 1.25
        )
        score = max(0.0, min(1.0, round(score, 3)))

        if not is_speech:
            self._update_bg(rms, bands)

        return VadFrame(
            is_speech=bool(is_speech),
            rms=round(rms, 2),
            noise_floor=round(self._noise_rms, 2),
            vocal_ratio=round(vocal_ratio, 3),
            spectral_novelty=round(novelty, 3),
            score=score,
        )


def denoise_pcm16(
    pcm16: np.ndarray,
    sample_rate: int = 16000,
    *,
    over_subtraction: float = 1.65,
    spectral_floor: float = 0.18,
    min_noise_rms: float = 35.0,
) -> np.ndarray:
    """
    Smooth STFT Berouti/Wiener stationary noise & music-hum denoiser for PCM-16 mono audio.
    Estimates noise spectrum from the quietest 18% of STFT frames and applies 3-frame temporally
    smoothed Wiener gain. Skips processing if ambient noise < `min_noise_rms` so quiet-room
    consonants stay 100% untouched.
    """
    samples = np.asarray(pcm16, dtype=np.float32).ravel()
    n_total = samples.size
    frame_len = 512
    hop = 256
    if n_total < frame_len * 4 or sample_rate <= 0:
        return np.asarray(pcm16, dtype=np.int16).ravel()

    window = np.hanning(frame_len).astype(np.float32)
    n_frames = 1 + (n_total - frame_len) // hop
    frames = np.lib.stride_tricks.as_strided(
        samples,
        shape=(n_frames, frame_len),
        strides=(samples.strides[0] * hop, samples.strides[0]),
    ).copy()

    spec = np.fft.rfft(frames * window[None, :], axis=1)
    mag = np.abs(spec)
    phase = np.angle(spec)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))

    k_quiet = max(2, int(round(n_frames * 0.18)))
    quiet_idx = np.argsort(frame_rms)[:k_quiet]
    noise_pow = np.mean(mag[quiet_idx] ** 2, axis=0)

    if float(np.mean(frame_rms[quiet_idx])) < float(min_noise_rms):
        return np.asarray(pcm16, dtype=np.int16).ravel()

    pow_spec = mag ** 2
    clean_pow = np.maximum(0.0, pow_spec - (float(over_subtraction) * noise_pow[None, :]))
    gain = np.sqrt(clean_pow / (pow_spec + 1e-6))
    gain = np.maximum(float(spectral_floor), np.minimum(1.0, gain))
    if n_frames >= 3:
        smooth = gain.copy()
        smooth[1:-1] = 0.25 * gain[:-2] + 0.50 * gain[1:-1] + 0.25 * gain[2:]
        gain = smooth

    clean_spec = (mag * gain) * np.exp(1j * phase)
    clean_frames = np.fft.irfft(clean_spec, n=frame_len, axis=1) * window[None, :]

    out = np.zeros(n_total, dtype=np.float32)
    wsum = np.zeros(n_total, dtype=np.float32)
    w2 = window ** 2
    for i in range(n_frames):
        st = i * hop
        out[st : st + frame_len] += clean_frames[i]
        wsum[st : st + frame_len] += w2
    out = np.where(wsum > 1e-5, out / np.maximum(wsum, 1e-5), samples)
    return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def denoise_wav_bytes(
    wav_bytes: bytes,
    *,
    over_subtraction: float = 1.65,
    spectral_floor: float = 0.18,
    min_noise_rms: float = 35.0,
) -> bytes:
    """Denoise a 16-bit mono WAV byte buffer in-memory and return cleaned WAV bytes."""
    if not wav_bytes or len(wav_bytes) < 2048:
        return wav_bytes
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            return wav_bytes
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    cleaned = denoise_pcm16(
        pcm,
        sample_rate=sr,
        over_subtraction=over_subtraction,
        spectral_floor=spectral_floor,
        min_noise_rms=min_noise_rms,
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(sr)
        wf_out.writeframes(cleaned.tobytes())
    return buf.getvalue()
