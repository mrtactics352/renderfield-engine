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
import json, math, os, re, shutil, subprocess, sys

JOB = sys.argv[1]
with open(os.path.join(JOB, "payload.json")) as f:
    P = json.load(f)

ONLY = os.environ.get("RENDER_LAYOUT_ONLY")
if ONLY is None:
    # lib.W/H is process-global state (video6p sets the portrait canvas at import),
    # so each layout renders in its own process. Merge the partial results.
    merged = {"outputs": [], "error": None}
    for lay in P["output"]["layouts"]:
        env = dict(os.environ, RENDER_LAYOUT_ONLY=lay)
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), JOB], env=env).returncode
        part = os.path.join(JOB, "result_%s.json" % lay)
        if os.path.exists(part):
            r = json.load(open(part))
            merged["outputs"] += r["outputs"]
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

if ONLY == "9x16":
    import lib
    lib.W, lib.H = 1080, 1920
import pages, video4, video6
if ONLY == "9x16":
    import video6p   # sets the portrait canvas at import: never import it in the 16x9 process
else:
    video6p = None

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
    # NOTE: dynamic VO text from the contract is validated upstream but the engine
    # ships pre-recorded TTS clips (vo/en1..7, ar1..7). Generating new speech from
    # contract text needs a TTS integration - see README "Known limitations".
    # If the contract text matches the built-in script, the built-in mix is exact.
    subprocess.run([sys.executable, "mix_vo.py"], check=True)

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

            if vo_on:
                audio = "out/v6_vo_%s.wav" % lang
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

with open(os.path.join(JOB, "result_%s.json" % ONLY), "w") as f:
    json.dump(result, f, indent=2)
sys.exit(0 if result["error"] is None else 1)
