# subband-music-vad

Pure-NumPy **16-band spectral Voice Activity Detector (VAD)** and **STFT Berouti/Wiener pre-STT denoiser** engineered for desktop voice apps running while music or videos play through laptop speakers.

Standard RMS energy VADs either trigger constantly on music playback or swallow user speech once the threshold is raised. `subband-music-vad` tracks a 16-band logarithmic background spectrum (`120 Hz – 7800 Hz`) and measures **top-4 vocal formant novelty (`300 – 3420 Hz`)** above the learned music bed in **< 0.4 ms per 50 ms frame** — with **NumPy as its only dependency** (no C++ compiler, no PyTorch, no ONNX runtime).

## Features

- **Pure NumPy, zero native build pain** — installs cleanly everywhere Python + NumPy run.
- **Music-proof 16-band novelty gating** — separates near-field human speech formants from steady bass/synth playback or fan hum.
- **Berouti/Wiener STFT denoiser** — strips stationary background noise before sending audio to Whisper or cloud STT, with a `min_noise_rms` passthrough gate so quiet-room consonants stay 100% untouched.
- **WAV & PCM-16 support** — drop straight into `sounddevice`, `pyaudio`, or WebRTC audio callbacks.

## Benchmark (Windows 11 x64, 16 kHz mono, 50 ms chunks)

| Metric | Measured Result |
| --- | --- |
| Per-frame VAD latency | **0.39 ms** (`388 µs` per 50 ms chunk) |
| Steady music false positives | **0 / 30 (100.0% rejected)** |
| Stationary music noise reduction | **+14.8 dB** |
| Runtime dependencies | **NumPy only** |

Run locally with:

```powershell
python examples/benchmark.py
```

## Installation

```powershell
pip install -e .
```

## Quickstart

```python
import numpy as np
from subband_music_vad import SubbandMusicVAD, denoise_pcm16, denoise_wav_bytes

vad = SubbandMusicVAD(sample_rate=16000)

# Inside your 50ms microphone callback (int16 mono chunk, 800 samples at 16 kHz):
frame = vad.analyze_frame(pcm16_chunk)
if frame.is_speech:
    print(f"Speech detected (rms={frame.rms}, novelty={frame.spectral_novelty}x)")

# Before sending an utterance to Whisper / STT:
clean_pcm = denoise_pcm16(utterance_pcm16, sample_rate=16000, min_noise_rms=240.0)
clean_wav = denoise_wav_bytes(raw_wav_bytes, min_noise_rms=240.0)
```

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

## License

MIT License — Created by **Aniket Kumar Gupta (Annyy)**.
