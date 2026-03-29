import os
import static_ffmpeg
static_ffmpeg.add_paths()  # make ffmpeg available for .m4a decoding

import numpy as np
import librosa
import torch
from demucs.pretrained import get_model
from demucs.apply import apply_model
import matplotlib.pyplot as plt

# List of songs in the songs folder
SONGS_FOLDER = "songs"
song_files = [
    os.path.join(SONGS_FOLDER, "01 Suffering from Loving You.m4a"),
    os.path.join(SONGS_FOLDER, "02 Disconnection.m4a"),
    os.path.join(SONGS_FOLDER, "05 Express Love Letter (Live).m4a"),
    os.path.join(SONGS_FOLDER, "07 Wall of Heart.m4a"),
    os.path.join(SONGS_FOLDER, "09 The Horizon.m4a"),
]

HIGHLIGHT = "05 Express Love Letter (Live)"


def separate_vocals(filepath, model):
    """Load audio and return the vocals stem as a numpy array with sample rate."""
    # Use librosa (ffmpeg backend) to load .m4a, resample to model rate
    y, _ = librosa.load(filepath, sr=model.samplerate, mono=False)
    sr = model.samplerate

    # librosa returns (samples,) for mono or (channels, samples) for stereo
    if y.ndim == 1:
        y = np.stack([y, y])  # make stereo
    elif y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)

    waveform = torch.from_numpy(y).unsqueeze(0)  # (1, 2, samples)

    with torch.no_grad():
        sources = apply_model(model, waveform, progress=False)
    # sources shape: (batch, stems, channels, samples)
    # stems order for htdemucs: drums, bass, other, vocals
    vocals_idx = model.sources.index("vocals")
    vocals = sources[0, vocals_idx]  # (channels, samples)

    # Mix to mono
    vocals_mono = vocals.mean(dim=0).numpy()
    return vocals_mono, sr


def compute_rms_over_time(signal, sr, frame_length=2048, hop_length=512):
    """Compute RMS energy over time in dBFS."""
    rms = librosa.feature.rms(y=signal, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    rms_db = librosa.amplitude_to_db(rms, ref=np.max(rms))
    return times, rms_db


def main():
    print("Loading Demucs model (htdemucs)...")
    model = get_model("htdemucs")
    model.eval()

    print("Separating vocals and computing volume...\n")
    results = []
    for path in song_files:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"  Processing: {name}")
        vocals, sr = separate_vocals(path, model)
        times, rms_db = compute_rms_over_time(vocals, sr)
        results.append((name, times, rms_db))

    # Plot
    fig, ax = plt.subplots(figsize=(14, 7))

    for name, times, rms_db in results:
        if name == HIGHLIGHT:
            ax.plot(times, rms_db, label=name, color="crimson", linewidth=2.2, alpha=1.0, zorder=5)
        else:
            ax.plot(times, rms_db, label=name, color="grey", linewidth=0.8, alpha=0.5)

    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Vocal Volume (dBFS)", fontsize=12)
    ax.set_title("Vocal Volume Comparison of Songs Over Time", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = "volume_comparison.png"
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved chart to: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
