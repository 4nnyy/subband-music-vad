"""
subband-music-vad — Pure-NumPy 16-Band Music-Proof VAD & Berouti/Wiener Pre-STT Denoiser.
Zero C++ build dependencies, <0.4ms per 50ms frame.
Author: Aniket Kumar Gupta (Annyy). License: MIT.
"""

from .vad import (
    SubbandMusicVAD,
    VadFrame,
    denoise_pcm16,
    denoise_wav_bytes,
)

__all__ = [
    "SubbandMusicVAD",
    "VadFrame",
    "denoise_pcm16",
    "denoise_wav_bytes",
]
__version__ = "0.1.0"
