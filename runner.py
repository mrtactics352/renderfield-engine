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
