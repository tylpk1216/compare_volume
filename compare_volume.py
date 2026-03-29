import os
import static_ffmpeg
static_ffmpeg.add_paths()  # make ffmpeg available for .m4a decoding

import numpy as np
import librosa
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# List of songs in the songs folder
SONGS_FOLDER = "songs"
song_files = [
    os.path.join(SONGS_FOLDER, "01 Suffering from Loving You.m4a"),
    os.path.join(SONGS_FOLDER, "02 Disconnection.m4a"),
    os.path.join(SONGS_FOLDER, "05 Express Love Letter (Live).m4a"),
    os.path.join(SONGS_FOLDER, "07 Wall of Heart.m4a"),
    os.path.join(SONGS_FOLDER, "09 The Horizon.m4a"),
]


def compute_rms_over_time(filepath, frame_length=2048, hop_length=512):
    """Load audio and compute RMS energy per frame."""
    y, sr = librosa.load(filepath, sr=None, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    # Convert RMS to dBFS (decibels relative to full scale)
    rms_db = librosa.amplitude_to_db(rms, ref=np.max(rms))
    return times, rms_db


def main():
    print("Loading songs and computing volume...")
    results = []
    for path in song_files:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"  Processing: {name}")
        times, rms_db = compute_rms_over_time(path)
        results.append((name, times, rms_db))

    HIGHLIGHT = "05 Express Love Letter (Live)"

    # Plot
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = ["#aaaaaa", "#bbbbbb", None, "#cccccc", "#dddddd"]  # grey for others

    for (name, times, rms_db), color in zip(results, colors):
        if name == HIGHLIGHT:
            ax.plot(times, rms_db, label=name, color="crimson", linewidth=2.2, alpha=1.0, zorder=5)
        else:
            ax.plot(times, rms_db, label=name, color=color, linewidth=0.8, alpha=0.5)

    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Volume (dBFS)", fontsize=12)
    ax.set_title("Volume Comparison of Songs Over Time", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = "volume_comparison.png"
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved chart to: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
