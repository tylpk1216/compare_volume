import os
import static_ffmpeg
static_ffmpeg.add_paths()  # make ffmpeg available for .m4a decoding

import numpy as np
import librosa
import torch
from demucs.pretrained import get_model
from demucs.apply import apply_model
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm

# Register and apply Chinese font (Microsoft JhengHei) if available
_CHINESE_FONT_PATH = os.path.join(os.path.dirname(__file__), "msjh.ttc")
if os.path.exists(_CHINESE_FONT_PATH):
    fm.fontManager.addfont(_CHINESE_FONT_PATH)
    _font_prop = fm.FontProperties(fname=_CHINESE_FONT_PATH)
    plt.rcParams["font.family"] = _font_prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False  # prevent minus sign rendering issues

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
SILENCE_THRESHOLD_DB = -40  # frames quieter than this are considered pauses


def separate_vocals(filepath, model):
    """Load audio and return the vocals stem as a numpy array with sample rate."""
    y, _ = librosa.load(filepath, sr=model.samplerate, mono=False)
    sr = model.samplerate

    if y.ndim == 1:
        y = np.stack([y, y])
    elif y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)

    waveform = torch.from_numpy(y).unsqueeze(0)  # (1, 2, samples)

    with torch.no_grad():
        sources = apply_model(model, waveform, progress=False)

    vocals_idx = model.sources.index("vocals")
    vocals_mono = sources[0, vocals_idx].mean(dim=0).numpy()
    return vocals_mono, sr


def compute_active_rms_db(signal, sr, frame_length=2048, hop_length=512):
    """Return only the non-silent RMS frames in dBFS."""
    rms = librosa.feature.rms(y=signal, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    rms_db = librosa.amplitude_to_db(rms, ref=np.max(rms))

    # Keep only frames above silence threshold (active singing frames)
    active_mask = rms_db > SILENCE_THRESHOLD_DB
    return times, rms_db, active_mask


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
        times, rms_db, active_mask = compute_active_rms_db(vocals, sr)
        active_db = rms_db[active_mask]
        results.append((name, times, rms_db, active_mask, active_db))

    fig, (ax_violin, ax_time) = plt.subplots(
        2, 1, figsize=(14, 12),
        gridspec_kw={"height_ratios": [1, 1.2]}
    )

    # ── Top panel: violin + box plot (distribution, silence excluded) ────────
    names = [r[0] for r in results]
    data = [r[4] for r in results]  # active_db only
    short_names = [n.split(" ", 1)[0] + "\n" + " ".join(n.split(" ")[1:]) for n in names]

    colors = ["#aaaaaa", "#aaaaaa", "crimson", "#aaaaaa", "#aaaaaa"]

    parts = ax_violin.violinplot(data, positions=range(len(data)),
                                 showmedians=False, showextrema=False)
    for pc, color in zip(parts["bodies"], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.55)

    # Overlay box plot
    bp = ax_violin.boxplot(data, positions=range(len(data)),
                           widths=0.15, patch_artist=True,
                           medianprops=dict(color="white", linewidth=2),
                           whiskerprops=dict(linewidth=1.2),
                           capprops=dict(linewidth=1.2),
                           flierprops=dict(marker=".", markersize=2, alpha=0.3))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    ax_violin.set_xticks(range(len(names)))
    ax_violin.set_xticklabels(short_names, fontsize=9)
    ax_violin.set_ylabel("Vocal Volume (dBFS)", fontsize=11)
    ax_violin.set_title("Vocal Loudness Distribution (silence excluded)", fontsize=13)
    ax_violin.grid(True, axis="y", alpha=0.3)
    ax_violin.axhline(y=np.median(data[2]), color="crimson",
                      linestyle="--", linewidth=0.8, alpha=0.5,
                      label=f"{HIGHLIGHT} median")
    ax_violin.legend(fontsize=9)

    # ── Bottom panel: time-series for reference ──────────────────────────────
    for name, times, rms_db, active_mask, _ in results:
        if name == HIGHLIGHT:
            # Show active frames in crimson, silent frames faded
            ax_time.plot(times, rms_db, color="crimson", linewidth=1.5,
                         alpha=0.9, zorder=5, label=name)
        else:
            ax_time.plot(times, rms_db, color="grey", linewidth=0.7, alpha=0.4)

    ax_time.axhline(y=SILENCE_THRESHOLD_DB, color="black", linestyle=":",
                    linewidth=0.8, alpha=0.5, label=f"Silence threshold ({SILENCE_THRESHOLD_DB} dBFS)")
    ax_time.set_xlabel("Time (seconds)", fontsize=11)
    ax_time.set_ylabel("Vocal Volume (dBFS)", fontsize=11)
    ax_time.set_title("Vocal Volume Over Time (for reference)", fontsize=13)
    ax_time.legend(loc="lower right", fontsize=9)
    ax_time.grid(True, alpha=0.3)

    plt.tight_layout(pad=3.0)

    output_path = "volume_comparison.png"
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved chart to: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
