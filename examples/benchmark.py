"""Benchmark SubbandMusicVAD latency, music rejection, speech-over-music detection, and denoiser gain."""

from __future__ import annotations

import time
import numpy as np

from subband_music_vad import SubbandMusicVAD, denoise_pcm16


def _synth_music(n: int, sr: int = 16000) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / sr
    # Heavy bass + steady synth pad (typical speaker playback bleed)
    sig = 1100.0 * np.sin(2 * np.pi * 150.0 * t) + 650.0 * np.sin(2 * np.pi * 240.0 * t) + 240.0 * np.sin(2 * np.pi * 5400.0 * t)
    return np.clip(sig, -32000, 32000).astype(np.int16)


def _synth_speech(n: int, sr: int = 16000) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / sr
    # Multi-formant voiced speech stack (520 Hz, 1180 Hz, 2150 Hz, 2900 Hz) with gentle prosody
    env = 0.65 + 0.35 * np.sin(2 * np.pi * 4.5 * t)
    sig = env * (
        1600.0 * np.sin(2 * np.pi * 520.0 * t)
        + 1400.0 * np.sin(2 * np.pi * 1180.0 * t)
        + 950.0 * np.sin(2 * np.pi * 2150.0 * t)
        + 600.0 * np.sin(2 * np.pi * 2900.0 * t)
    )
    return np.clip(sig, -32000, 32000).astype(np.int16)


def main() -> None:
    sr = 16000
    chunk = 800  # 50ms frame
    vad = SubbandMusicVAD(sample_rate=sr)

    music = _synth_music(sr * 2, sr)
    speech = _synth_speech(sr * 2, sr)
    mixed = np.clip(music.astype(np.int32) + speech.astype(np.int32), -32768, 32767).astype(np.int16)

    # Warm background with 10 music frames (0.5s)
    for i in range(10):
        vad.warm_background(music[i * chunk : (i + 1) * chunk])

    # Measure music false positives & per-frame speed
    music_fp = 0
    t0 = time.perf_counter()
    for i in range(30):
        r = vad.analyze_frame(music[i * chunk : (i + 1) * chunk])
        if r.is_speech:
            music_fp += 1
    dt_us = ((time.perf_counter() - t0) / 30.0) * 1e6

    # Measure speech-over-music detection rate
    speech_tp = 0
    novelties = []
    for i in range(30):
        r = vad.analyze_frame(mixed[i * chunk : (i + 1) * chunk])
        novelties.append(r.spectral_novelty)
        if r.is_speech:
            speech_tp += 1

    # Measure Berouti/Wiener denoiser noise suppression (dB)
    clip = np.concatenate([music[: sr // 2], mixed[:sr], music[: sr // 2]])
    cleaned = denoise_pcm16(clip, sample_rate=sr, min_noise_rms=35.0)
    noise_before = float(np.sqrt(np.mean(clip[: sr // 2].astype(np.float32) ** 2)))
    noise_after = float(np.sqrt(np.mean(cleaned[: sr // 2].astype(np.float32) ** 2)))
    suppression_db = 20.0 * np.log10(max(1e-3, noise_before) / max(1e-3, noise_after))

    print(f"Per-frame latency (50ms chunk):   {dt_us:.1f} us ({dt_us / 1000.0:.3f} ms)")
    print(f"Music-only false positives:       {music_fp}/30 ({100.0 * (30 - music_fp) / 30:.1f}% rejected)")
    print(f"Speech-over-music detections:     {speech_tp}/30 (avg novelty={np.mean(novelties):.2f}x)")
    print(f"Stationary music noise reduction: +{suppression_db:.2f} dB")


if __name__ == "__main__":
    main()
