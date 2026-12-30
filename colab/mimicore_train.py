"""Mimicore RVC v2 trainer. Runs INSIDE the Training Pack's own Python (PyTorch CUDA + patched Applio); started by
the Mimicore app (src-tauri/src/trainer.rs) with cwd = <pack>/applio.

    python mimicore_train.py --name=NAME --dataset DIR --runs DIR --out DIR --epochs 250 --batch 8 [--tools DIR] [--fresh]
                             [--owner "exact voice name"] [--no-gpu-cache]

Steps (same as Mimicore's TrainJob): slice/clean audio -> ContentVec + RMVPE features -> train from the TITAN 48 kHz
base model -> faiss index -> export voice.onnx / index.npy / meta.json into --out (Mimicore's RVC voice format).
Progress for the app: lines starting with "@@" + JSON ({"step": n, "of": 5, "label": ...}, {"epoch": n}, {"done": dir}).
Re-running with the same --name continues from the last checkpoint; --fresh deletes that run folder first and starts
again from the base model (what a brand-new training of an existing name should pass). With --owner the run folder
remembers which voice it belongs to, and a folder that belongs to another voice is never continued or deleted.
Recordings that contain no clear speech (silence, noise, hum) are refused after slicing, before any GPU time is spent.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"  # Force headless matplotlib backend (prevents Colab inline backend ValueError)

NO_WINDOW = 0x08000000 if os.name == "nt" else 0  # Windows: no console window; Linux (Colab cloud training): unused
SR = 48000
TITAN = Path("rvc/models/pretraineds/custom/TITAN_Medium_recommended_for_speech")
# Official RVC v2 pretrained base (IAHispano/Applio Resources, public): the TITAN medium base is fine-tuned from it,
# so the run stays compatible (same architecture, same 48 kHz). ~220 MB in total, downloaded once and cached.
# Pinned to ONE commit of the Hugging Face repo (never `main`) with exact sizes and SHA-256: these are PyTorch checkpoints (pickles), so a
# swapped file would be code execution. Same values as `SINGING_FILES` in src-tauri/src/trainer.rs.
RVC_V2_COMMIT = "3ff370b7023086f57e200ef86a9a251ddf4da472"
RVC_V2 = ("f0G48k.pth", "f0D48k.pth",
          "https://huggingface.co/IAHispano/Applio/resolve/" + RVC_V2_COMMIT + "/Resources/pretrained_v2/{}?download=true",
          [75465569, 142875703],
          ["b5d51f589cc3632d4eae36a315b4179397695042edc01d15312e1bddc2b764a4", "2269b73c7a4cf34da09aea99274dabf99b2ddb8a42cbfb065fb3c0aa9a2fc748"])
STEPS = ["Cleaning & slicing audio", "Extracting voice features", "Training", "Building voice index", "Exporting voice"]


def verified_base(path, size, sha256):
    """True when `path` is exactly the pinned file (size and SHA-256)."""
    try:
        if path.stat().st_size != size:
            return False
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        return h.hexdigest() == sha256
    except OSError:
        return False


def say(**kw):
    print("@@" + json.dumps(kw), flush=True)


def step(n):
    say(step=n, of=len(STEPS), label=STEPS[n - 1])


# Real out-of-memory texts only. A bare "cudnn"/"cublas" also matched harmless warnings and unrelated cuDNN errors, and failed runs
# that had finished (the check below comes before the exit code, because Applio exits 0 even when its worker died).
OOM = ("out of memory", "bad allocation", "memory allocation failure", "cublas_status_alloc_failed", "cudnn_status_alloc_failed")
# Disk full (errno 28 / WinError 112), not VRAM: Applio's trainer exits 0 anyway, so it would look like an early stop.
DISK_FULL = ("no space left on device", "errno 28", "not enough space on the disk")


def is_valid_checkpoint(path):
    """True when a PyTorch checkpoint zip file exists and its central directory is intact."""
    import zipfile

    try:
        return path.is_file() and path.stat().st_size > 0 and zipfile.is_zipfile(path)
    except Exception:
        return False


def _copy_atomic(src, dst):
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def backup_checkpoint_pair(run_dir):
    """Keep one verified backup of G_2333333.pth and D_2333333.pth so a Stop mid-save never restarts from epoch 1."""
    g = run_dir / "G_2333333.pth"
    d = run_dir / "D_2333333.pth"
    if not (is_valid_checkpoint(g) and is_valid_checkpoint(d)):
        return False
    bak = run_dir / "last_good"
    bak.mkdir(parents=True, exist_ok=True)
    _copy_atomic(g, bak / g.name)
    _copy_atomic(d, bak / d.name)
    meta = {
        "G_2333333.pth": g.stat().st_size,
        "D_2333333.pth": d.stat().st_size,
    }
    meta_tmp = bak / "pair.json.tmp"
    meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(meta_tmp, bak / "pair.json")
    return True


def restore_checkpoint_pair(run_dir):
    """If either G_2333333.pth or D_2333333.pth is missing or torn, restore the last verified pair if intact."""
    g = run_dir / "G_2333333.pth"
    d = run_dir / "D_2333333.pth"
    if is_valid_checkpoint(g) and is_valid_checkpoint(d):
        return False
    bak = run_dir / "last_good"
    bg, bd, meta_path = bak / g.name, bak / d.name, bak / "pair.json"
    if not (is_valid_checkpoint(bg) and is_valid_checkpoint(bd)):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if bg.stat().st_size != meta.get(g.name) or bd.stat().st_size != meta.get(d.name):
            return False
    except Exception:
        return False
    _copy_atomic(bg, g)
    _copy_atomic(bd, d)
    print("Restored the last complete checkpoint pair after an interrupted save.", flush=True)
    return True


def run(args, on_line=None):
    oom = disk_full = False
    env = dict(os.environ, MPLBACKEND="Agg")
    p = subprocess.Popen([sys.executable, *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         creationflags=NO_WINDOW, env=env)
    buf = b""
    last_reported_epoch = None
    for ch in iter(lambda: p.stdout.read(1), b""):
        if ch not in (b"\n", b"\r"):
            buf += ch
            continue
        line = buf.decode("utf-8", "replace").strip()
        buf = b""
        if not line or "it/s]" in line or "s/it]" in line:
            continue
        low = line.lower()
        oom = oom or any(k in low for k in OOM)
        disk_full = disk_full or any(k in low for k in DISK_FULL)
        m = re.search(r"\| epoch=(\d+) \|", line)
        if m:
            ep = int(m.group(1))
            if ep != last_reported_epoch:
                last_reported_epoch = ep
                say(epoch=ep)
        print(line, flush=True)
        if on_line is not None:
            on_line(line)
    tail = buf.decode("utf-8", "replace").strip()  # a final line with no trailing newline still gets classified
    if tail and "it/s]" not in tail and "s/it]" not in tail:
        low = tail.lower()
        oom = oom or any(k in low for k in OOM)
        disk_full = disk_full or any(k in low for k in DISK_FULL)
        print(tail, flush=True)
        if on_line is not None:
            on_line(tail)
    p.wait()
    if disk_full:
        if os.name != "nt":
            raise SystemExit("Training ran out of disk space on the cloud machine. Free up space and start again.")
        raise SystemExit("Training ran out of disk space. Mimicore keeps checkpoints and logs in "
                         "%LOCALAPPDATA%\\Mimicore\\training on the system drive (C:). Free up at least 10 GB there, then "
                         "start again. With the same recordings it continues from the last saved epoch.")
    if oom:
        if os.name != "nt":
            raise SystemExit("Ran out of graphics memory on the cloud GPU. Start again: the next run uses a smaller batch.")
        raise SystemExit("Ran out of memory. Close other programs (games, browsers, the live voice), and make sure the "
                         "system drive has at least 10 GB free so Windows can grow its page file, then start again.")
    if p.returncode != 0:
        raise SystemExit(f"{args[0]} failed (exit {p.returncode})")


def checkpoints(run_dir, name):
    out = []
    for p in run_dir.glob(f"{name}_*e_*s.pth"):
        m = re.search(r"_(\d+)e_(\d+)s\.pth$", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)

# --- speech gate -------------------------------------------------------------------------------------------------
# Duration alone lets a silent or noise-only dataset through. After slicing we measure how much of the audio is
# VOICED speech: loud enough and periodic in the 70-400 Hz pitch range (white noise, hiss, rumble and silence are not).
MIN_VOICED_S = 30.0       # seconds of voiced speech needed (3 minutes of normal speech has about 70-90 s)
MIN_VOICED_FRACTION = 0.08  # ... and at least this share of the audio
MAX_ANALYSE_S = 1800.0    # look at the first 30 minutes only: enough to decide, quick on any PC
NOT_ENOUGH_SPEECH = ("We could not find enough clear speech in these recordings. Please record in a quiet room, "
                     "speak close to the microphone, and add more of your voice (about 3 minutes or more), then try again.")


def read_audio(path):
    """(mono float32 samples, sample rate). soundfile ships with the pack; scipy / plain 16-bit WAV are fallbacks."""
    import numpy as np

    try:
        import soundfile as sf

        x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except ImportError:
        try:
            from scipy.io import wavfile

            sr, x = wavfile.read(str(path))
            x = x.astype("float32") / (32768.0 if x.dtype.kind == "i" else 1.0)
        except ImportError:
            import wave

            with wave.open(str(path), "rb") as w:
                sr, ch = w.getframerate(), w.getnchannels()
                x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768.0
                x = x.reshape(-1, ch) if ch > 1 else x
    x = np.asarray(x, dtype="float32")
    return (x.mean(axis=1) if x.ndim > 1 else x), int(sr)


def voiced_stats(x, sr):
    """(voiced seconds, total seconds, pitch of each voiced frame in Hz) for a mono signal."""
    import numpy as np

    f = max(1, int(sr) // 16000)  # 16 kHz is plenty for pitch; cheap integer decimation of 32/48 kHz audio
    if f > 1:
        x = x[: len(x) // f * f].reshape(-1, f).mean(axis=1)
    sr = sr / f
    total = len(x) / sr
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    if len(x) < frame * 2:
        return 0.0, total, np.zeros(0)
    x = np.asarray(x, dtype="float64") - float(np.mean(x))
    win = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    db = 20 * np.log10(np.sqrt(np.mean(win ** 2, axis=1)) + 1e-9)
    active = db > max(-55.0, float(np.percentile(db, 95)) - 30.0)
    y = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis: low-frequency rumble is not speech
    w = np.lib.stride_tricks.sliding_window_view(y, frame)[::hop] * np.hanning(frame)
    n = 1 << (2 * frame - 1).bit_length()
    r = np.fft.irfft(np.abs(np.fft.rfft(w, n, axis=1)) ** 2, n, axis=1)
    lo, hi = max(2, int(sr / 400)), min(frame - 2, int(sr / 70))
    wr = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(frame), n)) ** 2, n)  # the window's own autocorrelation (bias)
    nr = r[:, lo - 1: hi + 2] / (r[:, :1] + 1e-12) / wr[lo - 1: hi + 2] * wr[0]  # normalised, bias-corrected, pitch lags
    mid = nr[:, 1:-1]
    k = np.argmax(mid, axis=1)
    peak = mid[np.arange(len(mid)), k]
    local = (peak > nr[np.arange(len(nr)), k]) & (peak >= nr[np.arange(len(nr)), k + 2])  # a real peak, not a slope
    voiced = active & local & (peak > 0.4)
    return float(voiced.sum()) * hop / sr, total, sr / (k[voiced] + lo)


def speech_check(files):
    """(ok, voiced seconds, analysed seconds). Never raises on unreadable files: those simply count as no speech."""
    import numpy as np

    voiced = total = 0.0
    pitch = []
    for p in files:
        if total >= MAX_ANALYSE_S:
            break
        try:
            x, sr = read_audio(p)
            v, t, f0 = voiced_stats(x, sr)
        except Exception as e:
            print(f"could not analyse {Path(p).name}: {e}", flush=True)
            continue
        voiced, total = voiced + v, total + t
        pitch.append(f0)
    f0 = np.concatenate(pitch) if pitch else np.zeros(0)
    # a single steady tone / hum is periodic but is not a voice: real speech moves around (> a quarter of a semitone)
    varied = len(f0) > 10 and float(np.std(np.log2(f0))) > 0.02
    ok = varied and voiced >= MIN_VOICED_S and voiced >= MIN_VOICED_FRACTION * max(total, 1e-9)
    return ok, voiced, total


def write_audio(path, x, sr):
    """Write mono 16-bit PCM audio. Tries soundfile, then scipy.io.wavfile, then wave."""
    import numpy as np

    x = np.clip(x, -1.0, 1.0)
    try:
        import soundfile as sf

        sf.write(str(path), x, sr, subtype="PCM_16")
        return
    except ImportError:
        pass
    try:
        from scipy.io import wavfile

        pcm = (x * 32767.0).astype(np.int16)
        wavfile.write(str(path), sr, pcm)
        return
    except ImportError:
        pass
    import wave

    pcm = (x * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def prune_clutter_slices(files, min_snr_db=15.0):
    """Prune low-SNR noise/silence clutter slices before training.

    Filters out background hum, keyboard clatter, breathing pops, and low-SNR takes (<15 dB)
    before RMVPE pitch and ContentVec feature extraction.
    """
    try:
        import numpy as np
    except Exception:
        return files
    retained = []
    pruned_count = 0
    for p in files:
        try:
            x, sr = read_audio(p)
            if x.ndim > 1:
                x = x.mean(axis=1)
            # Remove DC offset
            x = x - float(np.mean(x))
            peak = float(np.max(np.abs(x)))
            if peak < 0.005:  # essentially silent or mic pop
                p.unlink(missing_ok=True)
                pruned_count += 1
                continue

            frame_len = max(128, int(sr * 0.02))
            n_frames = len(x) // frame_len
            if n_frames >= 4:
                frames = x[:n_frames * frame_len].reshape(n_frames, frame_len)
                frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)
                noise_floor = float(np.percentile(frame_rms, 10))
                signal_level = float(np.percentile(frame_rms, 90))
                snr_db = 20.0 * np.log10((signal_level + 1e-6) / (noise_floor + 1e-6))
                if snr_db < min_snr_db and signal_level < 0.02:
                    p.unlink(missing_ok=True)
                    pruned_count += 1
                    continue
            retained.append(p)
        except Exception:
            retained.append(p)
            continue
    if pruned_count > 0:
        print(f"dataset SNR pruner: retained {len(retained)} of {len(files)} slices (pruned {pruned_count} noisy/silent takes)", flush=True)
    return retained


def normalize_slices(files):
    """Normalize gain, remove DC offset, and tame peak amplitudes across sliced audio chunks.

    The slices keep their length: pitch and content features are taken from Applio's 16 kHz copies (sliced_audios_16k), which this
    does not touch, and are paired with these slices from the start. Trimming leading silence here (until round 7) shifted every
    trimmed slice's features up to half a second behind its audio."""
    try:
        import numpy as np
    except Exception:
        return
    for p in files:
        try:
            x, sr = read_audio(p)
            if x.ndim > 1:
                x = x.mean(axis=1)
            # Remove DC offset
            x = x - float(np.mean(x))
            peak = float(np.max(np.abs(x)))
            if peak < 1e-4:
                continue
            # Peak normalize to -1.0 dBFS (approx 0.89125) with up to +12 dB (4x) boost cap
            target_peak = 0.89125
            gain = min(target_peak / peak, 4.0)
            x_norm = np.clip(x * gain, -0.999, 0.999)
            write_audio(p, x_norm, sr)
        except Exception:
            continue


# The most feature rows Live searches per block (rvc.rs MAX_INDEX_ROWS). Applio's own index step collapses anything above 200,000 rows (about 33 minutes
# of speech) into 10,000 k-means centers, so a long recording ended up with about 13 times fewer retrieval points than the engine can use.
# Between the two limits Applio keeps every row, and the engine then thins them evenly at load to that many, so anything
# above INDEX_MAX_ROWS is thinned here, evenly, to exactly that many.
INDEX_MAX_ROWS = 131072
APPLIO_KMEANS_ABOVE = 200000


def write_full_index(run_dir, name):
    """Writes <name>.index (which Applio's extract_index.py leaves alone when it exists) as a flat index of the recordings' own feature rows, thinned
    evenly in time to INDEX_MAX_ROWS, when the recordings have more rows than Applio would keep. Returns the rows kept, or 0 when Applio's own index is fine."""
    import numpy as np

    feats = sorted((run_dir / "extracted").glob("*.npy"))
    total = sum(np.load(f, mmap_mode="r").shape[0] for f in feats)
    if total <= INDEX_MAX_ROWS:
        return 0
    import faiss

    big = np.concatenate([np.load(f) for f in feats], axis=0).astype("float32")
    keep = np.unique(np.linspace(0, big.shape[0] - 1, INDEX_MAX_ROWS).round().astype(np.int64))
    big = np.ascontiguousarray(big[keep])
    ix = faiss.IndexFlatL2(big.shape[1])
    ix.add(big)
    with open(run_dir / f"{name}.index", "wb") as f:  # unicode-safe (faiss uses a narrow fopen)
        f.write(faiss.serialize_index(ix).tobytes())
    instead = "reduced them to 10000 centers" if total > APPLIO_KMEANS_ABOVE else "kept them all, and Live would then thin them to the same number"
    print(f"index: {total} feature rows in the recordings, kept {big.shape[0]} evenly spaced (Applio would have {instead})", flush=True)
    return int(big.shape[0])


def best_checkpoint(run_dir, cps):
    """Checkpoint with the lowest smoothed generator mel loss of the training run (RVC has no validation split, so this tracks fit, not over-training; it mostly picks late epochs). Falls back to the last."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        ea = EventAccumulator(str(run_dir / "eval"), size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        tag = next((t for t in ("loss/g/mel", "loss_avg_50/g/mel") if t in tags), None)
        if not tag or len(cps) < 2:
            return cps[-1]
        m = re.search(r"_(\d+)e_(\d+)s\.pth$", cps[-1][1].name)
        steps_per_epoch = int(m.group(2)) / max(1, int(m.group(1)))
        pts = [(e.step / steps_per_epoch, e.value) for e in ea.Scalars(tag)]
        if len(pts) < 5:
            return cps[-1]
        last = cps[-1][0]
        w = max(2.0, last * 0.04)  # smooth over ~4% of the run so single noisy epochs do not decide
        def score(ep):
            vals = [v for x, v in pts if ep - w <= x <= ep + w]
            return sum(vals) / len(vals) if vals else float("inf")
        # ignore the first fifth: the voice is still forming even if the loss dips
        cands = [c for c in cps if c[0] >= last * 0.2] or cps
        best = min(cands, key=lambda c: score(c[0]))
        print(f"best checkpoint: epoch {best[0]} (smoothed mel loss {score(best[0]):.3f}; last epoch {last}: {score(last):.3f})",
              flush=True)
        return best
    except Exception as e:
        print(f"checkpoint selection skipped: {e}", flush=True)
        return cps[-1]


OWNER_FILE = "mimicore_owner.json"
# {} is the other voice's exact name (a locale pattern key, the same sentence as trainer.rs other_owner_message). It names that voice
# because "use a different name" cannot help when names share an id: every name without Latin letters becomes "voice".
OTHER_OWNER = ("The voice \u201c{}\u201d has an unfinished training that uses the same folder. Train that voice again to finish it "
               "first, or add a few Latin letters (A\u2013Z) to this voice's name.")


def run_owner(run_dir):
    """The exact voice name recorded in a run folder, or None when it has none (runs made before 3.0.0, or unreadable)."""
    try:
        name = json.loads((run_dir / OWNER_FILE).read_text(encoding="utf-8")).get("name")
        return name if isinstance(name, str) else None
    except (OSError, ValueError, AttributeError):
        return None


def run_finished(run_dir):
    """True when the run in this folder completed (the owner file is kept then, marked finished)."""
    try:
        return json.loads((run_dir / OWNER_FILE).read_text(encoding="utf-8")).get("finished") is True
    except (OSError, ValueError, AttributeError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=0)  # 0 = about 20 checkpoints per run
    ap.add_argument("--fresh", action="store_true")  # forget any earlier run of this name and start from the base model
    ap.add_argument("--basis", choices=["titan", "rvcv2"], default="titan")  # base model to fine-tune from
    ap.add_argument("--bases-dir", default=str(Path.cwd() / "rvc" / "models" / "pretraineds" / "custom"))
    ap.add_argument("--tools", default=str(Path(sys.executable).resolve().parent.parent / "tools"))
    # The exact voice name. Folder names are a reduced form of it (non-Latin names all become "voice"), so two voices can share one.
    ap.add_argument("--owner", default="")
    ap.add_argument("--no-gpu-cache", action="store_true")  # keep the dataset off the GPU (the cloud notebook's out-of-memory retries)
    a = ap.parse_args()
    if a.save_every <= 0:
        a.save_every = max(5, a.epochs // 20)

    if not a.name or a.name in (".", "..") or Path(a.name).name != a.name:
        raise SystemExit("The voice name is not valid for a training folder.")
    runs = Path(a.runs).resolve()
    run_dir = runs / a.name
    # Where Applio reads/writes. APPLIO_LOGS_ROOT covers Applio up to 3.6.5 (train.py patch); 3.6.6+ moved to
    # APPLIO_LOGS_DIR (per-user config), APPLIO_CODE_ROOT tells it where the shipped logs/mute templates live, and
    # APPLIO_CONFIG_FILE keeps it out of the user's %APPDATA% (read-only/packed install): all four coords, only.
    applio = Path.cwd()
    os.environ["APPLIO_LOGS_ROOT"] = str(runs)
    os.environ["APPLIO_LOGS_DIR"] = str(runs)
    os.environ["APPLIO_CODE_ROOT"] = str(applio)
    os.environ["APPLIO_CONFIG_FILE"] = str(applio / "assets" / "config.json")
    cfg = applio / "assets" / "config.json"
    if not cfg.exists():  # else training falls back to fp32 precision (twice as slow); same as the Colab notebook
        tpl = applio / "assets" / "config_template.json"
        if tpl.exists():
            cfg.write_text(tpl.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
            print(f"wrote {cfg.name} from the template")
    bases = Path(a.bases_dir).resolve()
    if a.basis == "rvcv2":
        g, d = bases / RVC_V2[0], bases / RVC_V2[1]
        if not (verified_base(g, RVC_V2[3][0], RVC_V2[4][0]) and verified_base(d, RVC_V2[3][1], RVC_V2[4][1])):  # also re-checks cached files
            bases.mkdir(parents=True, exist_ok=True)
            import urllib.request

            print("Downloading the official RVC v2 base (about 220 MB, once)...", flush=True)
            for f, size, want in zip(RVC_V2[:2], RVC_V2[3], RVC_V2[4]):
                dst = bases / f
                if dst.exists() and not verified_base(dst, size, want):
                    print(f"{f} is not the expected file; downloading it again.", flush=True)
                    dst.unlink()
                if not dst.exists():
                    url = RVC_V2[2].format(f)
                    part = dst.with_name(dst.name + ".part")
                    last_err = None
                    for attempt in range(3):
                        h = hashlib.sha256()
                        try:
                            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as out:
                                got, total = 0, int(r.headers.get("Content-Length") or size)
                                while True:
                                    chunk = r.read(1 << 20)
                                    if not chunk:
                                        break
                                    got += len(chunk)
                                    out.write(chunk)
                                    h.update(chunk)
                                    print(f"@@ {{\"label\": \"Downloading {f}: {got / 1e6:.0f} of {total / 1e6:.0f} MB\"}}", flush=True)
                            last_err = None
                            break
                        except OSError as e:
                            last_err = e
                            part.unlink(missing_ok=True)
                            if attempt < 2:
                                print(f"Download of {f} interrupted ({e}); retrying...", flush=True)
                    if last_err is not None:
                        raise SystemExit(f"Download of {f} failed ({last_err}); try again.")
                    if part.stat().st_size != size:
                        part.unlink()
                        raise SystemExit(f"Download of {f} is incomplete; try again.")
                    if h.hexdigest() != want:
                        part.unlink()
                        raise SystemExit(f"Download of {f} failed its integrity check (not the expected file); nothing was kept.")
                    part.rename(dst)
    else:
        g, d = TITAN / "G-f048k-TITAN-Medium.pth", TITAN / "D-f048k-TITAN-Medium.pth"
        if not (g.exists() and d.exists()):
            raise SystemExit("The base model files are missing from the Training Pack - reinstall it.")
    owner = a.owner.strip()
    if owner and run_dir.is_dir() and run_owner(run_dir) not in (None, owner):
        if not run_finished(run_dir):
            # Another voice's unfinished run: never deleted (--fresh) and never continued with this voice's recordings.
            raise SystemExit(OTHER_OWNER.format(run_owner(run_dir)))
        a.fresh = True  # another voice's finished run: nothing to protect, and its checkpoints are never adopted
    if a.fresh and run_dir.exists() and run_dir != runs and runs in run_dir.parents:
        shutil.rmtree(run_dir, ignore_errors=True)
        if run_dir.exists():
            raise SystemExit("Could not clear the previous training of this voice (a file is in use). Close other "
                             "programs and try again.")
        print("Starting fresh: the earlier run of this name was cleared.", flush=True)
    if run_dir.exists():
        restored = restore_checkpoint_pair(run_dir)
        if not restored and not (run_dir / "last_good" / "pair.json").exists():
            try:
                backup_checkpoint_pair(run_dir)
            except Exception as exc:
                print(f"Could not back up existing checkpoint pair: {exc}", flush=True)
        if any(run_dir.glob("G_*.pth")) or any(run_dir.glob("*_*e_*s.pth")):
            print("Continuing the earlier run of this name (pass --fresh to start over).", flush=True)
        # Continuing: keep learned weights (G_/D_, checkpoints) but rebuild everything derived from the recordings.
        for sub in ("sliced_audios", "sliced_audios_16k", "f0", "f0_voiced", "extracted"):
            shutil.rmtree(run_dir / sub, ignore_errors=True)
        for f in [run_dir / "filelist.txt", *run_dir.glob("*.index")]:
            f.unlink(missing_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    if owner:
        run_dir.mkdir(exist_ok=True)
        (run_dir / OWNER_FILE).write_text(json.dumps({"name": owner}, ensure_ascii=False), encoding="utf-8")
    cores = str(max(1, (os.cpu_count() or 4) // 2))

    step(1)
    run(["rvc/train/preprocess/preprocess.py", run_dir, Path(a.dataset).resolve(), SR, cores, "Automatic", True, False,
         0.5, 3.0, 0.3, "pre"])
    sliced_dir = run_dir / "sliced_audios"
    sliced_files = list(sliced_dir.glob("*.wav")) if sliced_dir.is_dir() else []
    if not sliced_files:
        raise SystemExit("Preprocessing produced no sliced audio files. Make sure the dataset audio recordings are valid, "
                         "contain audible speech, and are not locked by another program.")
    sliced_files = prune_clutter_slices(sliced_files)
    normalize_slices(sliced_files)
    ok, voiced, total = speech_check(sorted(sliced_files))
    print(f"speech check: {voiced:.0f} s of voiced speech in {total:.0f} s of audio", flush=True)
    if not ok:
        raise SystemExit(NOT_ENOUGH_SPEECH)
    step(2)
    run(["rvc/train/extract/extract.py", run_dir, "rmvpe", cores, "0", SR, "contentvec", "None", "2"])
    step(3)
    cache_gpu = False
    # The batch is the caller's (the app's trainer.rs, the notebook's train()): it is never raised here. Raising it undid the notebook's
    # halving after an out-of-memory failure, so every retry ran the same batch and failed the same way.
    batch_size = str(a.batch)
    try:
        import torch
        if torch.cuda.is_available() and not a.no_gpu_cache:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb >= 6.0:
                cache_gpu = True
    except Exception:
        pass
    def _maybe_backup(line):
        if "Saved model" in line and "D_2333333.pth" in line:
            try:
                backup_checkpoint_pair(run_dir)
            except Exception as e:
                print(f"checkpoint backup skipped: {e}", flush=True)

    run(["rvc/train/train.py", a.name, a.save_every, a.epochs, g, d, "0", batch_size, SR, True, True, cache_gpu, False,
         "HiFi-GAN", False], on_line=_maybe_backup)
    cps = checkpoints(run_dir, a.name)
    if not cps or cps[-1][0] < a.epochs - a.save_every:  # Applio exits 0 even when its worker died; tolerate save_every not dividing epochs
        last = cps[-1][0] if cps else 0
        raise SystemExit(f"Training stopped early (last saved epoch {last} of {a.epochs}). Common causes: not enough "
                         "video memory, or too little audio.")
    step(4)
    try:
        write_full_index(run_dir, a.name)
    except Exception as e:  # Applio's own index step then runs as before
        print(f"full index skipped: {e}", flush=True)
    run(["rvc/train/process/extract_index.py", run_dir, "Auto"])
    step(5)
    shutil.rmtree(run_dir / "last_good", ignore_errors=True)
    out = Path(a.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    best_epoch, pth = best_checkpoint(run_dir, cps)
    shutil.copy2(pth, out / pth.name)
    idx = next(iter(sorted(run_dir.glob("*.index"))), None)
    if idx:
        shutil.copy2(idx, out / idx.name)
    sys.path.insert(0, a.tools)
    import onnx_export

    onnx_export.export_voice(out, "fp16", out / pth.name)
    meta = json.loads((out / "meta.json").read_text())
    meta.update(source="mimicore-trainer", version="v2", epochs=best_epoch, trained_epochs=cps[-1][0],
                base="rvc_v2_official" if a.basis == "rvcv2" else "titan_medium",
                # The faiss index holds the ContentVec features of the recordings (extract_index reads the extracted
                # features, never a checkpoint), so it is identical whichever epoch voice.onnx was exported from.
                index_source="recording_features", onnx_epoch=best_epoch)
    try:  # median pitch of the recordings: lets the app pitch-match text-to-speech for this voice
        import numpy as np

        f0 = np.concatenate([np.load(f).ravel() for f in (run_dir / "f0_voiced").glob("*.npy")])
        median_hz = round(float(np.median(f0[f0 > 1])), 1)
        meta["f0_median"] = median_hz
        if median_hz < 115.0:
            reg = "Bass"
        elif median_hz < 145.0:
            reg = "Baritone"
        elif median_hz < 185.0:
            reg = "Tenor"
        elif median_hz < 260.0:
            reg = "Alto"
        else:
            reg = "Soprano"
        meta["register"] = reg
        print(f"voice profile: median {median_hz} Hz ({reg})", flush=True)
    except Exception as e:
        print(f"pitch statistics skipped: {e}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    for f in out.glob("*.pth"):  # the app needs only the ONNX export (+ index.npy)
        f.unlink()
    for f in out.glob("*.index"):
        f.unlink()
    # Finished: keep the owner (marked finished) so another voice with the same folder name never adopts these checkpoints.
    if owner:
        (run_dir / OWNER_FILE).write_text(json.dumps({"name": owner, "finished": True}, ensure_ascii=False), encoding="utf-8")
    say(done=str(out))


if __name__ == "__main__":
    main()
