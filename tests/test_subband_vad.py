"""Unit tests for subband-music-vad."""

from __future__ import annotations

import io
import unittest
import wave
import numpy as np

from subband_music_vad import SubbandMusicVAD, denoise_pcm16, denoise_wav_bytes


def _tone(freqs: list[tuple[float, float]], n: int, sr: int = 16000) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / sr
    y = np.zeros(n, dtype=np.float32)
    for f, amp in freqs:
        y += amp * np.sin(2.0 * np.pi * f * t)
    return np.clip(y, -32768, 32767).astype(np.int16)


class TestSubbandMusicVAD(unittest.TestCase):
    def test_silence_rejected(self) -> None:
        vad = SubbandMusicVAD()
        silence = np.zeros(800, dtype=np.int16)
        res = vad.analyze_frame(silence)
        self.assertFalse(res.is_speech)
        self.assertLess(res.rms, 1.0)

    def test_steady_music_rejected_after_warmup(self) -> None:
        vad = SubbandMusicVAD()
        music = _tone([(150.0, 1200.0), (240.0, 700.0), (5200.0, 250.0)], 800)
        for _ in range(8):
            vad.warm_background(music)
        res = vad.analyze_frame(music)
        self.assertFalse(res.is_speech)

    def test_speech_over_music_detected(self) -> None:
        vad = SubbandMusicVAD()
        music = _tone([(150.0, 1100.0), (240.0, 650.0)], 800)
        for _ in range(8):
            vad.warm_background(music)
        speech = _tone([(520.0, 1500.0), (1180.0, 1300.0), (2150.0, 900.0), (2900.0, 600.0)], 800)
        mixed = np.clip(music.astype(np.int32) + speech.astype(np.int32), -32768, 32767).astype(np.int16)
        res = vad.analyze_frame(mixed)
        self.assertTrue(res.is_speech)
        self.assertGreater(res.spectral_novelty, 3.0)

    def test_denoiser_reduces_stationary_noise(self) -> None:
        sr = 16000
        noise = _tone([(180.0, 900.0), (360.0, 500.0)], sr // 2, sr)
        speech = _tone([(750.0, 1800.0), (1450.0, 1400.0)], sr // 2, sr)
        clip = np.concatenate([noise, np.clip(noise.astype(np.int32) + speech.astype(np.int32), -32768, 32767).astype(np.int16), noise])
        cleaned = denoise_pcm16(clip, sample_rate=sr, min_noise_rms=35.0)
        rms_before = float(np.sqrt(np.mean(clip[: sr // 2].astype(np.float32) ** 2)))
        rms_after = float(np.sqrt(np.mean(cleaned[: sr // 2].astype(np.float32) ** 2)))
        self.assertLess(rms_after, rms_before * 0.45)

    def test_quiet_room_passthrough_preserved(self) -> None:
        sr = 16000
        quiet = np.zeros(sr // 2, dtype=np.int16)
        speech = _tone([(750.0, 1600.0), (1450.0, 1200.0)], sr // 2, sr)
        clip = np.concatenate([quiet, speech, quiet])
        cleaned = denoise_pcm16(clip, sample_rate=sr, min_noise_rms=240.0)
        self.assertTrue(np.array_equal(clip, cleaned))

    def test_wav_roundtrip(self) -> None:
        sr = 16000
        clip = _tone([(180.0, 600.0), (1200.0, 900.0)], sr, sr)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(clip.tobytes())
        out = denoise_wav_bytes(buf.getvalue(), min_noise_rms=35.0)
        self.assertGreater(len(out), 2048)


if __name__ == "__main__":
    unittest.main()
