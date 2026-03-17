from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import torch
import torchaudio


def _load_audio_from_video_torchaudio(video_path: str | Path) -> tuple[torch.Tensor, int]:
    waveform, sample_rate = torchaudio.load(str(video_path))
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    return waveform, sample_rate


def _extract_wav_with_ffmpeg(video_path: str | Path, sample_rate: int = 16000) -> tuple[torch.Tensor, int]:
    with tempfile.TemporaryDirectory(prefix="iibalance_ffmpeg_") as tmpdir:
        tmp_wav = Path(tmpdir) / "audio.wav"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            str(tmp_wav),
        ]
        subprocess.run(command, check=True)
        waveform, extracted_sr = torchaudio.load(str(tmp_wav))
        return waveform, extracted_sr


def load_audio_from_video(video_path: str | Path, sample_rate: int = 16000) -> torch.Tensor:
    try:
        waveform, original_sr = _load_audio_from_video_torchaudio(video_path)
    except Exception:
        waveform, original_sr = _extract_wav_with_ffmpeg(video_path, sample_rate=sample_rate)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if original_sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, orig_freq=original_sr, new_freq=sample_rate)
    return waveform


def compute_log_mel(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    n_mels: int = 64,
    win_length: int = 400,
    hop_length: int = 160,
    n_fft: int = 400,
) -> torch.Tensor:
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    mel = mel_transform(waveform)
    log_mel = torch.log(mel + 1e-6)
    mean = log_mel.mean()
    std = log_mel.std().clamp_min(1e-6)
    normalized = (log_mel - mean) / std
    return normalized.squeeze(0)


def preprocess_audio_feature(
    video_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 16000,
    n_mels: int = 64,
    win_length_ms: float = 25.0,
    hop_length_ms: float = 10.0,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    waveform = load_audio_from_video(video_path, sample_rate=sample_rate)
    win_length = int(sample_rate * win_length_ms / 1000.0)
    hop_length = int(sample_rate * hop_length_ms / 1000.0)
    feature = compute_log_mel(
        waveform,
        sample_rate=sample_rate,
        n_mels=n_mels,
        win_length=win_length,
        hop_length=hop_length,
        n_fft=win_length,
    )
    torch.save(feature.float(), output_path)
    return output_path
