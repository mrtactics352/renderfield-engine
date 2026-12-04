"""runner.py - executed as a subprocess inside a per-job copy of the engine bundle.

Usage: python3 runner.py <job_dir>

Reads <job_dir>/payload.json (the validated render contract), applies the data
overrides onto the engine modules, renders every requested (layout, language)
combination frame by frame, then encodes each output with ffmpeg (two-pass).
Writes <job_dir>/result.json with the output file list or an error.

Why a subprocess: a render takes minutes and uses Pillow/numpy/ffmpeg heavily;
isolating it keeps the API process small and lets the worker enforce one render
at a time with a plain process handle.
"""
import json, math, os, re, shutil, subprocess, sys, time, urllib.request

JOB = sys.argv[1]
with open(os.path.join(JOB, "payload.json")) as f:
    P = json.load(f)

ONLY = os.environ.get("RENDER_LAYOUT_ONLY")

def fetch_cutouts(job, payload):
    """Download entity cutouts (transparent PNG). Never raises: a missing or bad photo
    just means the engine keeps its built-in look for that side."""
    import io, urllib.request
    from PIL import Image
    for key, name in (("entity_a", "cutout_a.png"), ("entity_b", "cutout_b.png")):
        dest = os.path.join(job, name)
        if os.path.exists(dest):
            os.remove(dest)
        url = (payload.get("scene", {}).get(key) or {}).get("cutout_url")
        if not url:
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "renderfield-engine"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read(25 * 1024 * 1024 + 1)
            if len(raw) > 25 * 1024 * 1024:
                raise ValueError("file over 25 MB")
            im = Image.open(io.BytesIO(raw)).convert("RGBA")
            if im.getchannel("A").getbbox() is None:
                raise ValueError("image is fully transparent")
            if max(im.size) > 2000:
                k = 2000.0 / max(im.size)
                im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
            try:   # strip background haze: keep the main solid blob, fill holes, soften the edge
                import numpy as np
                from scipy import ndimage
                from PIL import ImageFilter
                m = np.asarray(im.getchannel("A")) > 128
                m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=3))
                lab, n = ndimage.label(m)
                if n > 1:
                    sizes = ndimage.sum(m, lab, range(1, n + 1))
                    m = lab == (1 + int(np.argmax(sizes)))
                if m.sum() > 0.02 * m.size:
                    im.putalpha(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.3)))
            except Exception as e:
                print("cutout cleanup skipped: %s" % e, flush=True)
            im.save(dest)
            print("cutout %s ok %sx%s" % (key, im.width, im.height), flush=True)
        except Exception as e:
            print("cutout %s skipped: %s: %s" % (key, type(e).__name__, str(e)[:120]), flush=True)

if ONLY is None:
    fetch_cutouts(JOB, P)
    # lib.W/H is process-global state (video6p sets the portrait canvas at import),
    # so each layout renders in its own process. Merge the partial results.
    merged = {"outputs": [], "error": None, "warnings": []}
    for lay in P["output"]["layouts"]:
        env = dict(os.environ, RENDER_LAYOUT_ONLY=lay)
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), JOB], env=env).returncode
        part = os.path.join(JOB, "result_%s.json" % lay)
        if os.path.exists(part):
            r = json.load(open(part))
            merged["outputs"] += r["outputs"]
            for w_ in r.get("warnings", []):
                if w_ not in merged["warnings"]:
                    merged["warnings"].append(w_)
            if r["error"] and not merged["error"]:
                merged["error"] = r["error"]
        elif rc != 0 and not merged["error"]:
            merged["error"] = "layout %s subprocess failed (exit %s)" % (lay, rc)
    with open(os.path.join(JOB, "result.json"), "w") as f:
        json.dump(merged, f, indent=2)
    sys.exit(0 if merged["error"] is None else 1)

ENG = os.path.join(JOB, "engine")          # per-job copy of the bundle
OUT = os.path.join(JOB, "outputs")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ENG)
os.chdir(ENG)

TOTAL_FRAMES = 900
FPS = 30

# ---- source-level patch: the radar count-up stamp animates to a hardcoded 91.
# Retarget it to the actual first-axis value for entity A so custom data is honest.
v4src = open("video4.py").read()
target = str(int(P["radar"]["axes"][0]["a"]))
v4src, n = re.subn(r"min\(91,int\(91\*ease", "min(%s,int(%s*ease" % (target, target), v4src)
if n:
    open("video4.py", "w").write(v4src)

import lib
if ONLY == "9x16":
    lib.W, lib.H = 1080, 1920
import pages, video4, video6
if ONLY == "9x16":
    import video6p   # sets the portrait canvas at import: never import it in the 16x9 process
else:
    video6p = None

# ---- cutouts: swap the built-in character busts for the supplied photos -------
def _load_cutout(name):
    from PIL import Image
    p = os.path.join(JOB, name)
    try:
        return Image.open(p).convert("RGBA") if os.path.exists(p) else None
    except Exception:
        return None
CUT = {"pedri": _load_cutout("cutout_a.png"), "bellingham": _load_cutout("cutout_b.png")}

def _install_cutouts():
    import numpy as np
    from PIL import Image
    mods = [x for x in (lib, pages, video4, video6, video6p) if x is not None]
    orig = lib.bust
    def bust2(path, crop, height, fadefrac=0.18, poly=None):
        who = "pedri" if "pedri" in path else ("bellingham" if "bellingham" in path else None)
        src = CUT.get(who) if who else None
        if src is None:
            return orig(path, crop, height, fadefrac=fadefrac, poly=poly)
        try:
            im = src.copy()
            bb = im.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox()
            if bb:
                im = im.crop(bb)
            # head-and-shoulders: keep the top part of tall photos so the face stays big
            if im.height > im.width * 1.05:
                im = im.crop((0, 0, im.width, int(im.width * 1.05)))
            s = height / float(im.height)
            im = im.resize((max(1, int(im.width * s)), height), Image.LANCZOS)
            a = np.asarray(im.split()[3]).astype(np.float32)
            fh = max(2, int(height * max(fadefrac, 0.18)))
            ramp = np.ones(height, np.float32); ramp[-fh:] = np.linspace(1, 0, fh)
            sw = max(2, int(im.width * 0.12))   # soften the cut-off sides of tightly cropped photos
            cx = np.ones(im.width, np.float32); cx[:sw] = np.linspace(0, 1, sw); cx[-sw:] = np.minimum(cx[-sw:], np.linspace(1, 0, sw))
            im.putalpha(Image.fromarray((a * ramp[:, None] * cx[None, :]).astype(np.uint8)))
            return im
        except Exception as e:
            print("cutout render fallback:", e, flush=True)
            return orig(path, crop, height, fadefrac=fadefrac, poly=poly)
    for m in mods:
        if hasattr(m, "bust"):
            m.bust = bust2
if any(v is not None for v in CUT.values()):
    _install_cutouts()

# ---- apply data overrides ---------------------------------------------------
scene = P["scene"]
rows = P["stats_rows"]           # contract order: a is entity_a, b is entity_b
axes = P["radar"]["axes"]

for lang in ("en", "ar"):
    t = pages.T[lang]
    t["pedri"] = scene["entity_a"]["name"]   # engine's internal left player slot
    t["bel"]   = scene["entity_b"]["name"]
    if scene.get("subtitle"):
        t["sub"] = scene["subtitle"]
    t["rows"] = [r["label"] for r in rows]
# DATA/RAD were star-imported into video4/video6/video6p at import time, so a plain
# pages.DATA = ... would leave the rendering modules pointing at the old list.
# Assign on every module that holds a binding.
DATA = [(float(r["b"]), float(r["a"])) for r in rows]   # engine order is (bel, ped)
RAD = [(int(ax["a"]), int(ax["b"])) for ax in axes]    # engine order is (ped, bel)
for m in [x for x in (pages, video4, video6, video6p) if x is not None]:
    if hasattr(m, "DATA"):
        m.DATA = DATA
    if hasattr(m, "RAD"):
        m.RAD = RAD
    if hasattr(m, "AX"):
        for lang in ("en", "ar"):
            m.AX[lang] = [ax["label"] for ax in axes]
# TODO: per-language axis labels - the contract supplies one label set,
# applied to both EN and AR for now (patched onto every module above).

# sample-data label: engine always prints it on data pages; to suppress it we
# blank the strings (kept simple and honest - the label is part of the layout)
if not scene.get("sample_data_label", True):
    pages.T["en"]["sm"] = ""
    pages.T["ar"]["sm"] = ""


# ---- voice-over: text-to-speech (en) or uploaded clips (any language) ----------
WARN = []
SR_V = 44100
N_V = int(SR_V * 30.0)
ATEMPO_CAP = 1.25        # never speed a line up more than this
LINE_GAP = 0.10          # silence kept before the next line starts
LAST_END = 29.95
TARGET_LINE_LUFS = -16.0
TARGET_MIX_LUFS = -15.0
TP_CEILING = -1.5
DUCK = 0.33
DEFAULT_STARTS = {"en": [0.30, 3.30, 5.80, 8.30, 14.90, 21.40, 26.90],
                  "ar": [0.25, 3.30, 5.75, 8.10, 14.90, 21.30, 26.60]}
PIPER_VOICES = [("en_US-ryan-high", "en/en_US/ryan/high"), ("en_US-ryan-medium", "en/en_US/ryan/medium")]
HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
_piper = {"voice": None, "tried": False}

def vwarn(msg):
    print("VOICE:", msg, flush=True)
    if msg not in WARN:
        WARN.append(msg)

def _ff(args):
    return subprocess.run(["ffmpeg", "-y", "-v", "error"] + args, check=True, capture_output=True, text=True)

def _lufs(path):
    r = subprocess.run(["ffmpeg", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = re.findall(r"I:\s*(-?[\d.]+) LUFS", r.stderr)
    return float(m[-1]) if m else None

def _dur(path):
    import wave
    with wave.open(path) as w:
        return w.getnframes() / float(w.getframerate())

_TRIM = ("silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.03,"
         "areverse,silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.03,areverse")

def _trim_to_wav(src, dst):
    """Decode any audio (wav/mp3/m4a/...), mono 44.1k, silence trimmed at both ends."""
    _ff(["-i", src, "-vn", "-af", _TRIM, "-ar", str(SR_V), "-ac", "1", dst])
    if _dur(dst) < 0.15:
        raise ValueError("clip is silent or shorter than 0.15 s")

def _fit_and_level(raw, dst, slot):
    """Speed up (capped) to fit the slot, cut with a fade only if it still does not fit, level to -16 LUFS.
    Returns (tempo, truncated)."""
    L = _dur(raw)
    tempo = 1.0
    chain = []
    if L > slot:
        tempo = min(ATEMPO_CAP, L / slot * 1.005)
        chain.append("atempo=%.4f" % tempo)
    truncated = (L / tempo) > slot + 0.02
    tmp = dst + ".tmp.wav"
    if truncated:
        chain.append("afade=t=out:st=%.3f:d=0.2" % max(0.0, slot - 0.2))
        _ff(["-i", raw, "-af", ",".join(chain), "-t", "%.3f" % slot, "-ar", str(SR_V), "-ac", "1", tmp])
    elif chain:
        _ff(["-i", raw, "-af", ",".join(chain), "-ar", str(SR_V), "-ac", "1", tmp])
    else:
        shutil.copy(raw, tmp)
    lu = _lufs(tmp)
    gain = 0.0 if lu is None else max(-30.0, min(30.0, TARGET_LINE_LUFS - lu))
    _ff(["-i", tmp, "-af", "volume=%.2fdB" % gain, "-ar", str(SR_V), "-ac", "1", dst])
    os.remove(tmp)
    return tempo, truncated

# --- numbers and names -> words, for the speech engine
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

def _int_words(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" " + _int_words(n % 100) if n % 100 else "")
    for div, nm in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= div:
            return _int_words(n // div) + " " + nm + (" " + _int_words(n % div) if n % div else "")
    return str(n)

def spell_numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    def dec(m):
        ip, fp = m.group(1), m.group(2)
        w = _int_words(int(ip)) if len(ip) < 13 else ip
        if fp is not None:
            w += " point " + " ".join(_ONES[int(c)] for c in fp)
        if m.group(3):
            w += " percent"
        return w
    return re.sub(r"(\d+)(?:\.(\d+))?\s?(%)?", dec, text)

def prep_text(text):
    t = spell_numbers(text)
    t = re.sub(r"\b[A-Z]{4,}\b", lambda m: m.group(0).capitalize(), t)   # HAALAND -> Haaland
    return re.sub(r"\s+", " ", t).strip()

# --- Piper
def _download(url, dest, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "renderfield-engine"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest + ".part", "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(dest + ".part", dest)

def get_piper():
    if _piper["tried"]:
        return _piper["voice"]
    _piper["tried"] = True
    try:
        from piper import PiperVoice
    except Exception as e:
        vwarn("English voice unavailable (speech engine not installed: %s)" % type(e).__name__)
        return None
    mdir = os.path.join(JOB, "models"); os.makedirs(mdir, exist_ok=True)
    for name, path in PIPER_VOICES:
        try:
            onnx = os.path.join(mdir, name + ".onnx")
            for ext in (".onnx", ".onnx.json"):
                dest = os.path.join(mdir, name + ext)
                if not os.path.exists(dest):
                    for attempt in range(3):
                        try:
                            _download(HF_BASE + path + "/" + name + ext + "?download=true", dest); break
                        except Exception:
                            if attempt == 2:
                                raise
                            time.sleep(3)
            _piper["voice"] = PiperVoice.load(onnx)
            print("VOICE: loaded speech voice", name, flush=True)
            return _piper["voice"]
        except Exception as e:
            print("VOICE: voice %s failed: %s: %s" % (name, type(e).__name__, str(e)[:100]), flush=True)
    vwarn("English voice model could not be downloaded; rendered with music only")
    return None

def synth(text, dst_raw):
    import wave
    pv = get_piper()
    with wave.open(dst_raw + ".w.wav", "wb") as wf:
        pv.synthesize_wav(text, wf)
    _trim_to_wav(dst_raw + ".w.wav", dst_raw)

def shorten_candidates(text):
    """Yield progressively shorter versions: drop trailing sentences, then trailing words."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?:;])\s+", text) if p.strip()]
    for k in range(len(parts) - 1, 0, -1):
        yield " ".join(parts[:k])
    words = (parts[0] if parts else text).split()
    for k in range(len(words) - 1, 0, -1):
        yield " ".join(words[:k])

def valid_starts(lines, lang):
    try:
        ts = [float(l["t"]) for l in lines[:7]]
        if len(ts) == 7 and all(0 <= t <= 29.5 for t in ts) and all(b > a for a, b in zip(ts, ts[1:])):
            return ts
    except Exception:
        pass
    return DEFAULT_STARTS[lang]

def build_voice_clips(lang):
    """Returns (clips, starts) or (None, None) for music only. Cached per job so each layout process reuses it."""
    cdir = os.path.join(JOB, "voice_" + lang)
    meta = os.path.join(cdir, "meta.json")
    if os.path.exists(meta):
        m = json.load(open(meta))
        for w_ in m.get("warnings", []):
            vwarn(w_)
        return m["clips"], m["starts"]
    os.makedirs(cdir, exist_ok=True)
    before = len(WARN)
    clips, starts = None, None
    try:
        lines = (P.get("voiceover") or {}).get(lang) or []
        if len(lines) < 7:
            vwarn("%s voice-over: %d of 7 lines supplied; rendered with music only" % (lang, len(lines)))
        else:
            lines = lines[:7]
            starts = valid_starts(lines, lang)
            ends = [min(starts[i + 1] - LINE_GAP, LAST_END) for i in range(6)] + [LAST_END]
            ups = [(l.get("audio_url") or "").strip() for l in lines]
            if all(ups):
                clips = build_uploaded(lang, ups, starts, ends, cdir)
            elif lang == "en" and all((l.get("text") or "").strip() for l in lines):
                if any(ups):
                    vwarn("en: not all 7 uploads present, using text-to-speech for every line")
                clips = build_tts(lang, [l["text"] for l in lines], starts, ends, cdir)
            else:
                missing = [str(i + 1) for i, u in enumerate(ups) if not u]
                if lang == "en":
                    vwarn("en voice-over: lines without text or upload; rendered with music only")
                else:
                    vwarn("%s voice-over: no uploaded audio for line(s) %s; rendered with music only" % (lang, ", ".join(missing)))
    except Exception as e:
        vwarn("%s voice-over failed (%s: %s); rendered with music only" % (lang, type(e).__name__, str(e)[:100]))
        clips = None
    json.dump({"clips": clips, "starts": starts if clips else None, "warnings": WARN[before:]}, open(meta, "w"))
    return clips, (starts if clips else None)

def build_uploaded(lang, urls, starts, ends, cdir):
    out = []
    for i, url in enumerate(urls):
        slot = ends[i] - starts[i]
        src = os.path.join(cdir, "up%d.bin" % (i + 1))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "renderfield-engine"})
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read(30 * 1024 * 1024 + 1)
            if len(raw) > 30 * 1024 * 1024:
                raise ValueError("file over 30 MB")
            open(src, "wb").write(raw)
            rawwav = os.path.join(cdir, "r%d.wav" % (i + 1)); dst = os.path.join(cdir, "c%d.wav" % (i + 1))
            _trim_to_wav(src, rawwav)
            L = _dur(rawwav)
            tempo, trunc = _fit_and_level(rawwav, dst, slot)
            print("VOICE: %s line %d upload %.2fs slot %.2fs tempo %.2f%s" % (lang, i + 1, L, slot, tempo, " CUT" if trunc else ""), flush=True)
            if trunc:
                vwarn("%s line %d: your recording is %.1f s but only %.1f s fit before the next line; it was sped up %.2fx and cut off at the end" % (lang, i + 1, L, slot, tempo))
            out.append(dst)
        except Exception as e:
            vwarn("%s line %d: audio could not be used (%s: %s); rendered with music only" % (lang, i + 1, type(e).__name__, str(e)[:100]))
            return None
    return out

def build_tts(lang, texts, starts, ends, cdir):
    if get_piper() is None:
        return None
    out = []
    for i, text in enumerate(texts):
        slot = ends[i] - starts[i]
        spoken = prep_text(text)
        cands = [spoken] + list(shorten_candidates(spoken))
        rawwav = os.path.join(cdir, "r%d.wav" % (i + 1)); dst = os.path.join(cdir, "c%d.wav" % (i + 1))
        used = None
        for c in cands:
            synth(c, rawwav)
            if _dur(rawwav) / slot <= ATEMPO_CAP:
                used = c; break
            used = c
        L = _dur(rawwav)
        tempo, trunc = _fit_and_level(rawwav, dst, slot)
        print("VOICE: en line %d tts %.2fs slot %.2fs tempo %.2f%s text=%r" % (i + 1, L, slot, tempo, " CUT" if trunc else "", used), flush=True)
        if used != spoken:
            vwarn("en line %d was too long for its %.1f s slot, shortened to: \"%s\"" % (i + 1, slot, used))
        if trunc:
            vwarn("en line %d still too long after shortening; cut off at the end" % (i + 1))
        out.append(dst)
    return out

def mix_voice(lang, clips, starts):
    import numpy as np, wave
    def load(p):
        w = wave.open(p); n = w.getnframes()
        d = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
        w.close(); return d
    def write_wav(path, data):
        pcm = (np.clip(data, -1, 1) * 32767).astype(np.int16)
        w = wave.open(path, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR_V)
        w.writeframes(pcm.tobytes()); w.close()
    bed = load("out/v6_audio.wav")[:N_V]
    mix = bed.copy(); duck = np.ones(N_V, np.float32)
    for path, t0 in zip(clips, starts):
        c = load(path)
        t0 = min(t0, LAST_END - len(c) / float(SR_V))
        i = int(t0 * SR_V); j = min(N_V, i + len(c)); Ln = j - i
        mix[i:j] += c[:Ln]
        a = max(0, int((t0 - 0.12) * SR_V)); b = min(N_V, int((t0 + Ln / float(SR_V) + 0.25) * SR_V))
        r = int(0.15 * SR_V)
        duck[a:b] = np.minimum(duck[a:b], DUCK)
        if a - r > 0: duck[a - r:a] = np.minimum(duck[a - r:a], np.linspace(1, DUCK, r))
        if b + r < N_V: duck[b:b + r] = np.minimum(duck[b:b + r], np.linspace(DUCK, 1, r))
    mix = bed * duck + (mix - bed)
    mix = np.tanh(mix * 1.05)
    tmp = os.path.join(JOB, "vo_tmp_%s.wav" % lang)
    write_wav(tmp, mix)
    lu = _lufs(tmp)
    r = subprocess.run(["ffmpeg", "-i", tmp, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    tpm = re.findall(r"Peak:\s*(-?[\d.]+) dBFS", r.stderr)
    tp = float(tpm[-1]) if tpm else -3.0
    gain = TARGET_MIX_LUFS - lu
    if 10 ** (gain / 20) * (10 ** (tp / 20)) > 10 ** (TP_CEILING / 20):
        gain = TP_CEILING - tp
    mix *= 10 ** (gain / 20)
    dst = "out/v6_vo_%s.wav" % lang
    write_wav(dst, mix)
    return dst

VOICE_MIX = {}

if os.environ.get("RENDER_STILLS"):   # test hook: render a few frames and stop
    S = (video6p.ScenesP if ONLY == "9x16" else video6.Scenes6)(P["output"]["languages"][0])
    fr_at = video6.frame_at6
    os.makedirs(os.path.join(JOB, "stills"), exist_ok=True)
    for f in os.environ["RENDER_STILLS"].split(","):
        fr_at(S, int(f)).convert("RGB").save(os.path.join(JOB, "stills", "%s_%s.png" % (ONLY, f)))
    sys.exit(0)

# ---- render + encode ---------------------------------------------------------
layouts = [ONLY]
langs = P["output"]["languages"]           # ["en","ar"]
quality = P["output"].get("quality", "master")
vo_on = P["output"].get("voiceover", True)

bitrate = "10.5M" if quality == "master" else "5000k"
abrate = "192k"

# audio bed
if not os.path.exists("out/v6_audio.wav"):
    subprocess.run([sys.executable, "gen_audio.py"], check=True)
if vo_on:
    for lang_ in langs:
        try:
            clips_, starts_ = build_voice_clips(lang_)
            if clips_:
                VOICE_MIX[lang_] = mix_voice(lang_, clips_, starts_)
        except Exception as e:
            vwarn("%s voice-over mix failed (%s: %s); rendered with music only" % (lang_, type(e).__name__, str(e)[:100]))

if os.environ.get("RENDER_VOICE_ONLY"):   # test hook: build the voice mixes and stop
    for k_, v_ in VOICE_MIX.items():
        shutil.copy(v_, os.path.join(JOB, "voicetest_%s.wav" % k_))
    json.dump({"warnings": WARN, "mixes": list(VOICE_MIX)}, open(os.path.join(JOB, "voicetest.json"), "w"), indent=1)
    sys.exit(0)

result = {"outputs": [], "error": None}
try:
    for lang in langs:
        for layout in layouts:
            script = "video6p" if layout == "9x16" else "video6"
            mod = video6p if layout == "9x16" else video6
            fdir = os.path.join(JOB, "frames_%s_%s" % (layout, lang))
            os.makedirs(fdir, exist_ok=True)
            frames_fn = mod.frames6p if layout == "9x16" else mod.frames6
            frames_fn(lang, 0, TOTAL_FRAMES, fdir)

            if lang in VOICE_MIX:
                audio = VOICE_MIX[lang]
                af = []
            else:
                audio = "out/v6_audio.wav"
                af = ["-af", "volume=-3dB"]

            outname = "%s_%s.mp4" % (layout, lang)
            passlog = os.path.join(JOB, "pass_%s_%s" % (layout, lang))
            base = ["ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(fdir, "f%05d.jpg")]
            subprocess.run(base + ["-c:v", "libx264", "-preset", "medium", "-b:v", bitrate,
                                   "-pix_fmt", "yuv420p", "-pass", "1", "-passlogfile", passlog,
                                   "-an", "-f", "mp4", "/dev/null"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(base + ["-i", audio, "-c:v", "libx264", "-preset", "medium",
                                   "-b:v", bitrate, "-pix_fmt", "yuv420p", "-pass", "2",
                                   "-passlogfile", passlog, "-map", "0:v", "-map", "1:a"] + af +
                                  ["-c:a", "aac", "-b:a", abrate, "-aac_tns", "0", "-aac_pns", "0",
                                   "-shortest", "-movflags", "+faststart",
                                   os.path.join(OUT, outname)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            result["outputs"].append({
                "layout": layout, "language": lang, "file": outname,
                "bytes": os.path.getsize(os.path.join(OUT, outname)),
                "duration_s": 30.0,
            })
            shutil.rmtree(fdir, ignore_errors=True)   # frames are intermediates
except Exception as e:
    result["error"] = "%s: %s" % (type(e).__name__, e)

result["warnings"] = WARN
with open(os.path.join(JOB, "result_%s.json" % ONLY), "w") as f:
    json.dump(result, f, indent=2)
sys.exit(0 if result["error"] is None else 1)
