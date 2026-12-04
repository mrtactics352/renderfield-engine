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
import json, math, os, re, shutil, subprocess, sys, time, urllib.parse, urllib.request

JOB = sys.argv[1]
with open(os.path.join(JOB, "payload.json")) as f:
    P = json.load(f)

ONLY = os.environ.get("RENDER_LAYOUT_ONLY")

def _read_url(url, limit, timeout=60):
    """Bytes from an http(s) URL or from a base64 data: URI (the app may inline small files)."""
    mb = limit // (1024 * 1024)
    if url.startswith("data:"):
        head, _, payload = url.partition(",")
        if ";base64" not in head:
            raise ValueError("inline file must be base64-encoded")
        import base64
        raw = base64.b64decode(payload, validate=False)
        if len(raw) > limit:
            raise ValueError("inline file over %d MB" % mb)
        return raw
    req = urllib.request.Request(url, headers={"User-Agent": "renderfield-engine"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("file over %d MB" % mb)
    return raw

CUTOUT_DIAG = {}
SPORTSDB = "https://www.thesportsdb.com/api/v1/json/123/searchplayers.php?p=%s"
PLAYER_LOOKUP = {}          # per-run cache: normalised name -> lookup result


def _player_name_variants(name):
    """TheSportsDB free tier matches loosely; try the name as given, underscored, then title case."""
    n = " ".join((name or "").split())
    if not n:
        return []
    out = [n]
    if " " in n:
        out.append(n.replace(" ", "_"))
    tc = n.title()
    if tc not in out:
        out.append(tc)
    return out


def lookup_player(name):
    """Search TheSportsDB for a player by name. Never raises; one request per name per run."""
    key = " ".join((name or "").split()).lower()
    if key in PLAYER_LOOKUP:
        return PLAYER_LOOKUP[key]
    info = {"name": name, "tried": [], "result": "not found"}
    for v in _player_name_variants(name):
        info["tried"].append(v)
        try:
            raw = _read_url(SPORTSDB % urllib.parse.quote(v), 2 * 1024 * 1024, 20)
        except Exception as e:
            msg = "%s: %s" % (type(e).__name__, str(e)[:120])
            info["result"] = "rate limited (429)" if "429" in msg else "lookup failed"
            info["reason"] = msg
            print("cutout lookup %r: %s: %s" % (name, info["result"], msg), flush=True)
            if "429" in msg:
                break
            continue
        try:
            players = (json.loads(raw.decode("utf-8", "replace")) or {}).get("player") or []
        except Exception as e:
            info.update(result="lookup failed", reason="unreadable answer: %s" % str(e)[:80])
            continue
        if players:
            p = players[0] or {}
            cut, ren = (p.get("strCutout") or "").strip(), (p.get("strRender") or "").strip()
            info.update(result="matched", matched=p.get("strPlayer"), id=p.get("idPlayer"),
                        team=p.get("strTeam"), image="strCutout" if cut else ("strRender" if ren else "none"),
                        image_url=cut or ren)
            break
    PLAYER_LOOKUP[key] = info
    return info


def _save_cutout(url, dest):
    """Fetch one cutout/render image and run the shared cleanup. Returns (width, height)."""
    import io
    from PIL import Image
    raw = _read_url(url, 25 * 1024 * 1024, 30)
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
    return im.width, im.height


def _host_of(url):
    if not url:
        return None
    if url.startswith("data:"):
        return "inline data: URI"
    return url.split("/")[2] if "//" in url[:12] else "unknown host"


def fetch_cutouts(job, payload):
    """Give each side a photo: the app's cutout_url if it sent one, otherwise a player
    looked up by name on TheSportsDB. Never raises: a missing or bad photo just means the
    engine keeps its built-in look for that side. Records what happened per side in
    CUTOUT_DIAG so a run can say "not sent" vs "sent and failed" vs "not found"."""
    for key, name in (("entity_a", "cutout_a.png"), ("entity_b", "cutout_b.png")):
        dest = os.path.join(job, name)
        if os.path.exists(dest):
            os.remove(dest)
        ent = (payload.get("scene") or {}).get(key) or {}
        url = (ent.get("cutout_url") or "").strip()
        if url:                                   # an explicit upload always wins
            CUTOUT_DIAG[key] = {"source": "upload", "cutout_url": "present", "host": _host_of(url), "result": "failed"}
            try:
                w, h = _save_cutout(url, dest)
                CUTOUT_DIAG[key].update(result="ok", size="%sx%s" % (w, h))
                print("cutout %s ok %sx%s" % (key, w, h), flush=True)
            except Exception as e:
                CUTOUT_DIAG[key].update(result="failed", reason="%s: %s" % (type(e).__name__, str(e)[:160]))
                print("cutout %s skipped: %s: %s" % (key, type(e).__name__, str(e)[:120]), flush=True)
            continue
        info = lookup_player(ent.get("name"))     # no upload: look the player up by name
        CUTOUT_DIAG[key] = {"source": "lookup", "cutout_url": "absent", "lookup": dict(info)}
        if info.get("result") != "matched" or not info.get("image_url"):
            print("cutout %s lookup %s for %r; built-in look kept" % (key, info.get("result"), info.get("name")), flush=True)
            continue
        CUTOUT_DIAG[key]["host"] = _host_of(info["image_url"])
        try:
            w, h = _save_cutout(info["image_url"], dest)
            CUTOUT_DIAG[key].update(result="ok", size="%sx%s" % (w, h))
            print("cutout %s lookup ok %sx%s %s (%s) via %s" % (key, w, h, info.get("matched"), info.get("id"), info.get("image")), flush=True)
        except Exception as e:
            CUTOUT_DIAG[key].update(result="failed", reason="%s: %s" % (type(e).__name__, str(e)[:160]))
            print("cutout %s lookup image skipped: %s: %s" % (key, type(e).__name__, str(e)[:120]), flush=True)


_PARTICLES = {"van", "von", "der", "den", "de", "del", "della", "da", "dos", "di",
              "le", "la", "bin", "ibn", "al", "el", "ben"}

def short_name(full):
    """Last name token, plus the particle in front of it when that token is a lowercase
    particle: Jude Bellingham -> BELLINGHAM, Virgil van Dijk -> VAN DIJK."""
    toks = [t for t in (full or "").split() if t]
    if not toks:
        return ""
    if len(toks) > 1 and toks[-2].lower() in _PARTICLES:
        return (" ".join(toks[-2:])).upper()
    return toks[-1].upper()

def resolve_display_names():
    """The short name drawn in the video. An explicit display_name wins, then the surname of
    the player the lookup matched, then the surname of the typed name."""
    out = {}
    for key in ("entity_a", "entity_b"):
        ent = (P.get("scene") or {}).get(key) or {}
        typed = (ent.get("name") or "").strip()
        explicit = (ent.get("display_name") or "").strip()
        lk = (CUTOUT_DIAG.get(key) or {}).get("lookup") or {}
        if explicit:
            disp, src = explicit.upper(), "display_name from the payload"
        elif lk.get("result") == "matched" and lk.get("matched"):
            disp, src = short_name(lk["matched"]), "surname of the matched player"
        else:
            disp, src = short_name(typed), "surname of the typed name"
        out[key] = {"typed": typed, "display": disp, "source": src,
                    "matched": lk.get("matched") if lk.get("result") == "matched" else None}
    return out

def diagnostics():
    """What the app actually sent, published next to the videos so a missing field can be
    told apart from a field that arrived and failed, without reading the run log."""
    scene = P.get("scene") or {}
    return {
        "payload_top_keys": sorted(P.keys()),
        "scene_keys": {k: (sorted(v.keys()) if isinstance(v, dict) else type(v).__name__) for k, v in scene.items()},
        "voiceover_keys": {k: (sorted({kk for line in v for kk in line}) if isinstance(v, list) else type(v).__name__)
                           for k, v in (P.get("voiceover") or {}).items()},
        "cutouts": CUTOUT_DIAG,
        "names": globals().get("NAMES") or {},
        "stats": globals().get("STATS_DIAG") or {},
    }

# ---- automatic stats: API-Football season totals -> 8 stat rows + 8 radar axes -------------
STATS_DIAG = {}
STATS_SEASON, STATS_LEAGUE = 2024, 140
STAT_METRICS = [  # key, label, fixed bar maximum
    ("goals90", "Goals/90", 1.0), ("assists90", "Assists/90", 0.6), ("shots90", "Shots/90", 4.0),
    ("key90", "Key passes/90", 3.0), ("drib90", "Dribbles won/90", 4.0), ("ti90", "Tackles+Int/90", 5.0),
    ("duel", "Duel win %", 100.0), ("pass", "Pass acc %", 100.0)]

def _metrics_of(r):
    """r: dict with minutes, goals, assists, shots, key_passes, dribbles, tackles, interceptions,
    duels_won, duels_total, passes_total, passes_acc (accurate passes). Missing -> None."""
    m = float(r.get("minutes") or 0)
    if m <= 0:
        return {k: None for k, _, _ in STAT_METRICS}
    f = lambda k: float(r.get(k) or 0)
    out = {"goals90": f("goals") * 90 / m, "assists90": f("assists") * 90 / m, "shots90": f("shots") * 90 / m,
           "key90": f("key_passes") * 90 / m, "drib90": f("dribbles") * 90 / m,
           "ti90": (f("tackles") + f("interceptions")) * 90 / m}
    out["duel"] = f("duels_won") * 100 / f("duels_total") if f("duels_total") > 0 else None
    out["pass"] = min(100.0, f("passes_acc") * 100 / f("passes_total")) if f("passes_total") > 0 and f("passes_acc") > 0 else None  # accuracy missing in the feed shows as 0
    return out

def _pos(p):
    """API-Football lists both Attacker and Forward; treat them as one bucket."""
    return "Attacker" if p == "Forward" else p

def _load_pool():
    import csv
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pool_%d_%d.csv" % (STATS_LEAGUE, STATS_SEASON))
    pool = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                r["minutes"] = float(r["minutes"])
            except Exception:
                continue
            pool.append(r)
    return pool

def _percentile(x, values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    less = sum(1 for v in vals if v < x)
    eq = sum(1 for v in vals if v == x)
    return (less + 0.5 * eq) * 100.0 / len(vals)

def _apif_id_for(key, af, diag):
    """API-Football id: from the TheSportsDB record, else /players/profiles by surname."""
    lk = (CUTOUT_DIAG.get(key) or {}).get("lookup") or {}
    tsdb_id = lk.get("id") if lk.get("result") == "matched" else None
    if tsdb_id:
        try:
            raw = _read_url("https://www.thesportsdb.com/api/v1/json/123/lookupplayer.php?id=%s" % tsdb_id, 2 * 1024 * 1024, 20)
            pl = ((json.loads(raw.decode("utf-8", "replace")) or {}).get("players") or [{}])[0] or {}
            if pl.get("idAPIfootball"):
                diag["id_source"] = "TheSportsDB record %s (%s)" % (tsdb_id, pl.get("strPlayer"))
                return int(pl["idAPIfootball"])
        except Exception as e:
            diag.setdefault("fallbacks", []).append("TheSportsDB id lookup failed: %s" % str(e)[:80])
    return None

_POS_EN = {"Defender": "defenders", "Midfielder": "midfielders", "Attacker": "forwards", "Goalkeeper": "goalkeepers"}
_POS_AR = {"Defender": "المدافعين", "Midfielder": "وسط الملعب", "Attacker": "المهاجمين", "Goalkeeper": "حراس المرمى"}

def _auto_radar_note():
    """Radar legend text from the matched players' percentile basis (en, ar)."""
    ents = [d for d in (STATS_DIAG.get("entities") or {}).values() if d.get("percentile_basis")]
    if not ents:
        return None
    yr = "%d/%02d" % (STATS_SEASON, (STATS_SEASON + 1) % 100)
    if any(d["percentile_basis"].startswith("league-wide") for d in ents):
        return {"en": "vs La Liga players %s" % yr, "ar": "مقارنة بلاعبي الدوري الإسباني %s" % yr}
    poss = {_pos(d.get("position")) for d in ents}
    if len(poss) == 1 and list(poss)[0] in _POS_EN:
        p = list(poss)[0]
        return {"en": "vs La Liga %s %s" % (_POS_EN[p], yr), "ar": "مقارنة بـ%s في الدوري الإسباني %s" % (_POS_AR[p], yr)}
    return {"en": "vs La Liga players by position %s" % yr, "ar": "مقارنة بلاعبي الدوري الإسباني حسب المركز %s" % yr}

def resolve_stats():
    """Parent process only. Fills payload stat rows / radar axes that the app left empty, using the
    prebuilt pool for percentiles and 2 API-Football requests per player. Manual values win."""
    scene = P.get("scene") or {}
    if scene.get("auto_stats") is False:
        STATS_DIAG.update(source="off (scene.auto_stats=false)")
        return
    rows_in = P.get("stats_rows") or []
    axes_in = (P.get("radar") or {}).get("axes") or []
    def _manual(lst, i, side):
        try:
            v = lst[i].get(side)
            return float(v) if v is not None and not isinstance(v, bool) else None
        except Exception:
            return None
    need = any(_manual(rows_in, i, s) is None for i in range(8) for s in "ab") or \
           any(_manual(axes_in, i, s) is None for i in range(8) for s in "ab")
    if not need:
        STATS_DIAG.update(source="manual (payload supplied every value)")
        return
    STATS_DIAG.update(source="API-Football v3 (v3.football.api-sports.io)", season=STATS_SEASON, league=STATS_LEAGUE, entities={})
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
        import apifootball as af
        pool = _load_pool()
    except Exception as e:
        STATS_DIAG["error"] = "stats unavailable: %s: %s" % (type(e).__name__, str(e)[:120])
        print("stats:", STATS_DIAG["error"], flush=True)
        return
    base = [p for p in pool if p["minutes"] >= 450]
    STATS_DIAG["pool_size"] = len(pool)
    STATS_DIAG["pool_450plus"] = len(base)
    pool_ids = {str(p["id"]): p for p in pool}
    pool_metrics = [(p, _metrics_of(p)) for p in base]
    got = {}
    for key in ("entity_a", "entity_b"):
        ent = scene.get(key) or {}
        diag = {"typed": ent.get("name")}
        STATS_DIAG["entities"][key] = diag
        try:
            aid = _apif_id_for(key, af, diag)
            if not aid:
                surname = short_name((NAMES.get(key) or {}).get("display") or ent.get("name") or "").title()
                last = surname.split()[-1] if surname.split() else ""
                diag.setdefault("fallbacks", []).append("no idAPIfootball on the TheSportsDB record; searched profiles for %r" % last)
                d = af.get("/players/profiles", search=last) if len(last) >= 3 else {}
                cands = [(pool_ids[str(e["player"]["id"])], e["player"]["id"]) for e in (d.get("response") or [])
                         if str(e["player"]["id"]) in pool_ids]
                if cands:
                    best = max(cands, key=lambda c: c[0]["minutes"])
                    aid = int(best[1])
                    diag["id_source"] = "profiles search %r, most La Liga minutes in the pool (%s)" % (last, best[0]["name"])
                else:
                    diag.setdefault("fallbacks", []).append("profiles search found nobody in the La Liga pool")
            diag["apif_id"] = aid
            if not aid:
                continue
            d = af.get("/players", id=aid, season=STATS_SEASON)
            resp = d.get("response") or []
            if not resp:
                diag.setdefault("fallbacks", []).append("no season %d data for id %s: %s" % (STATS_SEASON, aid, json.dumps(d.get("errors"))[:120]))
                continue
            tot = af.stat_totals(resp[0].get("statistics"), STATS_LEAGUE)
            if not tot or not tot["minutes"]:
                diag.setdefault("fallbacks", []).append("player has no La Liga %d minutes" % STATS_SEASON)
                continue
            diag.update(api_name=resp[0]["player"].get("name"), team=tot["team"], minutes=tot["minutes"], position=tot["pos"])
            met = _metrics_of(tot)
            tot["pos"] = _pos(tot["pos"])
            bucket = [(p, m) for p, m in pool_metrics if _pos(p.get("pos")) == tot["pos"]]
            basis = "position (%s, %d players)" % (tot["pos"], len(bucket))
            if len(bucket) < 40:
                bucket = pool_metrics
                basis = "league-wide (%s bucket has %d players with 450+ min, under 40)" % (tot["pos"], sum(1 for p, _ in pool_metrics if _pos(p.get("pos")) == tot["pos"]))
                diag.setdefault("fallbacks", []).append("percentiles " + basis)
            diag["percentile_basis"] = basis
            diag["metrics"] = {k: (None if v is None else round(v, 3)) for k, v in met.items()}
            pct = {}
            for k, _, _ in STAT_METRICS:
                pct[k] = None if met[k] is None else _percentile(met[k], [m[k] for _, m in bucket])
            diag["percentiles"] = {k: (None if v is None else round(v, 1)) for k, v in pct.items()}
            if tot["minutes"] < 450:
                diag.setdefault("fallbacks", []).append("only %d minutes: percentiles are against players with 450+" % tot["minutes"])
            got[key] = (met, pct)
        except af.Stop as e:
            diag.setdefault("fallbacks", []).append("API stopped: %s" % e)
            print("stats: stopped:", e, flush=True)
            STATS_DIAG["stopped"] = str(e)
            break
        except Exception as e:
            diag.setdefault("fallbacks", []).append("%s: %s" % (type(e).__name__, str(e)[:120]))
    STATS_DIAG["api_requests"] = af.COUNT[0]
    # build rows + axes: manual values win, auto fills the rest, null -> dash / axis 50
    new_rows, new_axes, nulls, rowmx = [], [], [], []
    for i, (k, label, fixed) in enumerate(STAT_METRICS):
        old_r = rows_in[i] if i < len(rows_in) else {}
        old_x = axes_in[i] if i < len(axes_in) else {}
        r = dict(old_r); x = dict(old_x)
        r["label"] = (old_r.get("label") or label); x["label"] = (old_x.get("label") or label)
        r["higher_wins"] = True; r["counts_in_tally"] = True
        vals = []
        for side, key in (("a", "entity_a"), ("b", "entity_b")):
            mv = _manual(rows_in, i, side)
            if mv is not None:
                r[side] = mv
            else:
                v = got.get(key, (None, None))[0]
                v = None if v is None else v[k]
                if v is None:
                    r[side] = -0.001; nulls.append("%s %s: row shows a dash" % (key, label))
                else:
                    r[side] = round(v, 2)
            ax = _manual(axes_in, i, side)
            if ax is not None:
                x[side] = int(ax)
            else:
                p = got.get(key, (None, None))[1]
                p = None if p is None else p[k]
                if p is None:
                    x[side] = 50; nulls.append("%s %s: axis set to 50" % (key, label))
                else:
                    x[side] = int(round(p))
            vals.append(r[side])
        rowmx.append(max(fixed, 1.15 * max(vals)))
        new_rows.append(r); new_axes.append(x)
    P["stats_rows"] = new_rows
    P.setdefault("radar", {})["axes"] = new_axes
    P["_auto_stats"] = True
    P["_rowmx"] = rowmx
    P["_radar_note_auto"] = _auto_radar_note()
    STATS_DIAG["null_or_flagged"] = nulls
    with open(os.path.join(JOB, "payload.json"), "w") as f:
        json.dump(P, f, ensure_ascii=False)
    print("stats: filled rows/axes (%d flagged, %d API requests)" % (len(nulls), af.COUNT[0]), flush=True)

if ONLY is None:
    fetch_cutouts(JOB, P)
    NAMES = resolve_display_names()
    with open(os.path.join(JOB, "names.json"), "w") as f:
        json.dump(NAMES, f, ensure_ascii=False, indent=1)
    for k_, v_ in NAMES.items():
        print("name %s: %r -> %r (%s)" % (k_, v_["typed"], v_["display"], v_["source"]), flush=True)
    try:
        resolve_stats()
    except Exception as e_:
        STATS_DIAG["error"] = "%s: %s" % (type(e_).__name__, str(e_)[:160])
        print("stats: failed, payload left as sent:", STATS_DIAG["error"], flush=True)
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
    merged["diagnostics"] = diagnostics()
    try:   # published next to the videos, so the run carries its own diagnosis
        odir = os.path.join(JOB, "outputs")
        os.makedirs(odir, exist_ok=True)
        with open(os.path.join(odir, "diagnostics.json"), "w") as f:
            json.dump(merged["diagnostics"], f, indent=1)
    except Exception as e:
        print("diagnostics file skipped: %s" % e, flush=True)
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

# ---- short names: shrink the drawn name until it fits its box ----------------
TEXT_FIT_SRC = """

def text_fit(img,xy,s,lang,size,fill,maxw,stroke=0,anchor='mm',weight='ExtraBold',sf=INK,rot=0):
    \"\"\"Draw text, shrinking the size until it fits maxw (floor 45% of size, 18 px).\"\"\"
    d0=ImageDraw.Draw(Image.new('RGBA',(1,1)))
    def w_at(sz):
        f=font(lang,sz,weight)
        return d0.textlength(s,font=f,language=('ar' if lang=='ar' else None))+2*stroke
    cur=int(size)
    if maxw>10 and w_at(cur)>maxw+12:
        cur=max(int(size*maxw/max(w_at(cur),1)),int(size*0.45),18)
        while cur>18 and w_at(cur)>maxw:
            cur=int(cur*0.95)
        print('name fit: %r drawn at %d instead of %d (max %d px)'%(s,cur,size,maxw),flush=True)
    return text(img,xy,s,lang,cur,fill,stroke=stroke,anchor=anchor,weight=weight,sf=sf,rot=rot)
"""

NAME_FIT = [
 ("video4.py",
  "        text(fr,(480-int((1-lk)*700),190),left,s.l,130 if s.l=='en' else 150,lc,stroke=3)",
  "        text_fit(fr,(480-int((1-lk)*700),190),left,s.l,130 if s.l=='en' else 150,lc,840,stroke=3)"),
 ("video4.py",
  "        text(fr,(1440+int((1-rk)*700),190),right,s.l,130 if s.l=='en' else 150,rc,stroke=3)",
  "        text_fit(fr,(1440+int((1-rk)*700),190),right,s.l,130 if s.l=='en' else 150,rc,840,stroke=3)"),
 ("video4.py",
  "        text(ban,(410,82 if lang=='en' else 75),name,lang,100 if lang=='en' else 84,(255,255,255),stroke=3)",
  "        text_fit(ban,(410,82 if lang=='en' else 75),name,lang,100 if lang=='en' else 84,(255,255,255),740,stroke=3)"),
 ("video6.py",
  "        text(fr,(480-int((1-lk)*700),190),left,s.l,130 if s.l=='en' else 150,lc,stroke=3)",
  "        text_fit(fr,(480-int((1-lk)*700),190),left,s.l,130 if s.l=='en' else 150,lc,840,stroke=3)"),
 ("video6.py",
  "        text(fr,(1440+int((1-rk)*700),190),right,s.l,130 if s.l=='en' else 150,rc,stroke=3)",
  "        text_fit(fr,(1440+int((1-rk)*700),190),right,s.l,130 if s.l=='en' else 150,rc,840,stroke=3)"),
 ("video6p.py",
  "        text(fr,(W//2-int((1-lk)*500),330),top,s.l,104 if s.l=='en' else 120,tc2,stroke=3)",
  "        text_fit(fr,(W//2-int((1-lk)*500),330),top,s.l,104 if s.l=='en' else 120,tc2,1000,stroke=3)"),
 ("video6p.py",
  "        text(fr,(W//2+int((1-rk)*500),1558 if s.l=='en' else 1562),bottom,s.l,86 if s.l=='en' else 100,bc,stroke=3)",
  "        text_fit(fr,(W//2+int((1-rk)*500),1558 if s.l=='en' else 1562),bottom,s.l,86 if s.l=='en' else 100,bc,1000,stroke=3)"),
 ("video6p.py",
  "        text(ban,(460,72 if s.l=='en' else 66),name,s.l,86 if s.l=='en' else 72,(255,255,255),stroke=3)",
  "        text_fit(ban,(460,72 if s.l=='en' else 66),name,s.l,86 if s.l=='en' else 72,(255,255,255),840,stroke=3)"),
 ("video6.py",
  "        text(fr,(s.fx(W-370),150),tt['pedri'],l,26,LRED,weight='Bold')",
  "        text_fit(fr,(s.fx(W-370)+70,150),tt['pedri'],l,26,LRED,300,weight='Bold',anchor='rm')"),
 ("video6.py",
  "        text(fr,(s.fx(W-210),150),tt['bel'],l,26,LBLUE,weight='Bold')",
  "        text_fit(fr,(s.fx(W-210)-70,150),tt['bel'],l,26,LBLUE,234,weight='Bold',anchor='lm')"),
 ("video6.py",
  "        text(lay,(bx,660),tt['bel'],l,54,LBLUE)",
  "        text_fit(lay,(bx,660),tt['bel'],l,54,LBLUE,560)"),
 ("video6.py",
  "        text(lay,(px,660),tt['pedri'],l,44,(200,120,110))",
  "        text_fit(lay,(px,660),tt['pedri'],l,44,(200,120,110),500)"),
 ("video6p.py",
  "        text(fr,(W//2-120,532),tt['pedri'],l,24,LRED,weight='Bold')",
  "        text_fit(fr,(W//2-120,532),tt['pedri'],l,24,LRED,230,weight='Bold')"),
 ("video6p.py",
  "        text(fr,(W//2+120,532),tt['bel'],l,24,LBLUE,weight='Bold')",
  "        text_fit(fr,(W//2+120,532),tt['bel'],l,24,LBLUE,230,weight='Bold')"),
 ("video6p.py",
  "        text(lay,(bx,955),tt['bel'],l,48,LBLUE)",
  "        text_fit(lay,(bx,955),tt['bel'],l,48,LBLUE,330)"),
 ("video6p.py",
  "        text(lay,(px,962),tt['pedri'],l,40,(200,120,110))",
  "        text_fit(lay,(px,962),tt['pedri'],l,40,(200,120,110),300)"),
 ("video4.py",
  "        if lang=='en': text(bg,(lx,y0+rh//2),tt['bel'],lang,40,(60,70,200)); text(bg,(rx,y0+rh//2),tt['pedri'],lang,40,(190,50,40))",
  "        if lang=='en': text_fit(bg,(lx,y0+rh//2),tt['bel'],lang,40,(60,70,200),500); text_fit(bg,(rx,y0+rh//2),tt['pedri'],lang,40,(190,50,40),500)"),
 ("video4.py",
  "        else: text(bg,(lx,y0+rh//2),tt['pedri'],lang,40,(190,50,40)); text(bg,(rx,y0+rh//2),tt['bel'],lang,40,(60,70,200))",
  "        else: text_fit(bg,(lx,y0+rh//2),tt['pedri'],lang,40,(190,50,40),500); text_fit(bg,(rx,y0+rh//2),tt['bel'],lang,40,(60,70,200),500)"),
 ("video4.py",
  "        text(bg,(s.fx(260),yy+14),s.t[who],lang,34,LTXT,weight='Bold',anchor='lm' if not s.ar else 'rm')",
  "        text_fit(bg,(s.fx(260),yy+14),s.t[who],lang,34,LTXT,380,weight='Bold',anchor='lm' if not s.ar else 'rm')"),
]

def _patch_name_fit():
    src = open("lib.py").read()
    if "def text_fit(" not in src:
        open("lib.py", "w").write(src + TEXT_FIT_SRC)
    for fn, old, new in NAME_FIT:
        s = open(fn).read()
        if old in s:
            open(fn, "w").write(s.replace(old, new, 1))
        elif new not in s:
            print("name fit: patch missed in %s" % fn, flush=True)

_patch_name_fit()

# ---- stat display: null cell shows a dash, per-row bar scale, row 8 is no longer "minutes" -----
def _patch_stats_display():
    src = open("lib.py").read()
    if "MINROW8" not in src:
        open("lib.py", "w").write(src + "\nMINROW8=[True]\nROWMX=[100,100,100,100,100,100,100,400]\n")
    s4 = open("video4.py").read()
    old = "def countup(v,p):\n    if v>=300: return str(int(v*p))\n    return f'{v*p:.1f}'"
    new = "def countup(v,p):\n    if v<0: return '-'\n    if v>=300: return str(int(v*p))\n    if v<10: return f'{v*p:.2f}'\n    return f'{v*p:.1f}'"
    if old in s4:
        open("video4.py", "w").write(s4.replace(old, new))
    elif new not in s4:
        print("stats display: countup patch missed", flush=True)
    for fn in ("video6.py", "video6p.py"):
        t = open(fn).read()
        t2 = (t.replace("mx=400 if gi==7 else 100", "mx=ROWMX[gi]")
               .replace("if gi==7: continue", "if gi==7 and MINROW8[0]: continue")
               .replace("if gi!=7 and lt>t0+CHECK_D", "if (gi!=7 or not MINROW8[0]) and lt>t0+CHECK_D"))
        if t2 != t:
            open(fn, "w").write(t2)
        elif "ROWMX[gi]" not in t:
            print("stats display: patch missed in %s" % fn, flush=True)

_patch_stats_display()

# ---- radar text: no "SAMPLE DATA" line; legend note comes from data or scene.radar_note ----
def _patch_radar_text():
    import re as _re
    note = (P.get("scene") or {}).get("radar_note")
    if isinstance(note, str) and note.strip():
        nt = {"en": note.strip(), "ar": note.strip()}
    elif isinstance(note, dict):
        nt = {"en": str(note.get("en") or note.get("ar") or ""), "ar": str(note.get("ar") or note.get("en") or "")}
    elif P.get("_auto_stats") and P.get("_radar_note_auto"):
        nt = P["_radar_note_auto"]
    else:
        nt = {"en": "", "ar": ""}
    src = open("lib.py").read()
    if "RADNOTE" not in src:
        open("lib.py", "w").write(src + "\nRADNOTE=%s\n" % json.dumps(nt))
    for fn in ("video4.py", "video6p.py"):
        t = open(fn).read()
        lines = t.split("\n")
        for i, ln in enumerate(lines):
            if "SAMPLE DATA - ESTIMATED" in ln:
                lines[i] = _re.match(r"\s*", ln).group(0) + "pass"
            elif "'vs midfielders'" in ln:
                lines[i] = _re.sub(r"^(\s*)text\(", r"\1if RADNOTE.get(lang): text(", ln).replace("'vs midfielders' if lang=='en' else 'مقارنة بلاعبي الوسط'", "RADNOTE.get(lang,'')")
        t2 = "\n".join(lines)
        if fn == "video4.py":
            t2 = t2.replace("(q[0]+150,q[1]-10)", "(W-300,300)").replace("(q[0]+150,q[1]+52)", "(W-300,362)")
            t2 = t2.replace("if lt>2.0 and lt<6.3:", "if False:")  # count-up callout removed
        if t2 != t:
            open(fn, "w").write(t2)
    print("radar note: %r" % nt, flush=True)

_patch_radar_text()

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

# ---- Arabic-script text: Latin words inside an Arabic render ------------------
# The Arabic font has no Latin letters and no percent sign, so Latin text in an
# Arabic render used to come out as tofu boxes. Draw a mixed string run by run:
# Arabic chunks keep the Arabic font (and its shaping), Latin and number chunks
# use the Latin display font, laid out right to left for an Arabic paragraph.
def _is_arabic_char(c):
    o = ord(c)
    return (0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF
            or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF)

_AR_SAFE = set("0123456789 ,-\u0640\u200c\u200d\u200e\u200f\u00a0")

def _needs_latin(c):
    return (not _is_arabic_char(c)) and c not in _AR_SAFE

def _mixed_runs(s):
    """Split into reading units: A = Arabic, L = Latin letters, N = digits/neutral.
    Neutral characters stick to the run they follow so a number stays one unit."""
    runs = []
    for c in s:
        if c in " \u00a0":          # spaces stand alone so a gap lands between words, not inside a run
            if runs and runs[-1][1] == "S":
                runs[-1] = (runs[-1][0] + c, "S")
            else:
                runs.append((c, "S"))
            continue
        k = "A" if _is_arabic_char(c) else ("N" if (c in _AR_SAFE or c in ".%:/()+-\u2013\u2014") else "L")
        if k == "N" and runs and runs[-1][1] != "S":
            runs[-1] = (runs[-1][0] + c, runs[-1][1])
        elif runs and runs[-1][1] == k:
            runs[-1] = (runs[-1][0] + c, k)
        else:
            runs.append((c, k))
    return runs

def _font_chunks(text):
    out = []
    for c in text:
        k = "lat" if _needs_latin(c) else "ar"
        if out and out[-1][1] == k:
            out[-1] = (out[-1][0] + c, k)
        else:
            out.append((c, k))
    return out

def _draw_mixed(img, xy, s, size, fill, stroke, anchor, weight, sf, rot):
    from PIL import Image, ImageDraw
    far = lib.font("ar", size, weight)
    flat = lib.font("en", size, weight)
    fnt = {"ar": far, "lat": flat}
    lang_kw = {"ar": "ar", "lat": None}
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))

    def tw(t, k):
        return probe.textlength(t, font=fnt[k], language=lang_kw[k])

    def tb(t, k):
        return probe.textbbox((0, 0), t, font=fnt[k], anchor="ls", stroke_width=stroke, language=lang_kw[k])

    runs = []
    for text, kind in _mixed_runs(s):
        chunks = _font_chunks(text)
        boxes = [tb(t, k) for t, k in chunks]
        runs.append((chunks, kind, sum(tw(t, k) for t, k in chunks),
                     min(b[1] for b in boxes), max(b[3] for b in boxes)))
    total = sum(r[2] for r in runs)
    top = min(r[3] for r in runs)
    bot = max(r[4] for r in runs)
    h = anchor[0] if anchor else "m"
    v = anchor[1] if anchor and len(anchor) > 1 else "m"
    base = xy[1] - (top + bot) / 2.0 if v == "m" else (xy[1] - top if v == "a" else (xy[1] - bot if v == "d" else xy[1]))
    x0 = xy[0] if h == "l" else (xy[0] - total if h == "r" else xy[0] - total / 2.0)

    placed = []          # (text, font key, left x)
    if any(_is_arabic_char(c) for c in s):      # Arabic paragraph: units run right to left
        cur = x0 + total
        for chunks, kind, w, _t, _b in runs:
            left = cur - w
            cur -= w
            px = left
            for t, k in (list(reversed(chunks)) if kind == "A" else chunks):
                placed.append((t, k, px))
                px += tw(t, k)
    else:
        px = x0
        for chunks, kind, w, _t, _b in runs:
            for t, k in chunks:
                placed.append((t, k, px))
                px += tw(t, k)

    if rot:
        pad = int(size)
        lay = Image.new("RGBA", (int(total) + 2 * pad, int(bot - top) + 2 * pad), (0, 0, 0, 0))
        dl = ImageDraw.Draw(lay)
        for t, k, px in placed:
            dl.text((px - x0 + pad, -top + pad), t, font=fnt[k], fill=fill, anchor="ls",
                    stroke_width=stroke, stroke_fill=sf, language=lang_kw[k])
        lay = lay.rotate(rot, expand=True, resample=Image.BICUBIC)
        img.alpha_composite(lay, (int(xy[0] - lay.width / 2), int(xy[1] - lay.height / 2)))
        return
    d = ImageDraw.Draw(img)
    for t, k, px in placed:
        d.text((px, base), t, font=fnt[k], fill=fill, anchor="ls",
               stroke_width=stroke, stroke_fill=sf, language=lang_kw[k])

def _install_mixed_text():
    orig = lib.text

    def text2(img, xy, s, lang, size, fill, stroke=0, anchor="mm", weight="ExtraBold", sf=None, rot=0):
        sf = lib.INK if sf is None else sf
        kw = dict(stroke=stroke, anchor=anchor, weight=weight, sf=sf, rot=rot)
        if lang != "ar" or not isinstance(s, str) or not s.strip():
            return orig(img, xy, s, lang, size, fill, **kw)
        if not any(_needs_latin(c) for c in s):      # Arabic and digits only: unchanged
            return orig(img, xy, s, lang, size, fill, **kw)
        if not any(_is_arabic_char(c) for c in s):   # no Arabic at all: draw it as Latin
            return orig(img, xy, s, "en", size, fill, **kw)
        try:
            return _draw_mixed(img, xy, s, size, fill, stroke, anchor, weight, sf, rot)
        except Exception as e:
            print("mixed text fallback:", e, flush=True)
            return orig(img, xy, s, lang, size, fill, **kw)

    for m in [x for x in (lib, pages, video4, video6, video6p) if x is not None]:
        if hasattr(m, "text"):
            m.text = text2
_install_mixed_text()

# ---- apply data overrides ---------------------------------------------------
scene = P["scene"]
rows = P["stats_rows"]           # contract order: a is entity_a, b is entity_b
axes = P["radar"]["axes"]

def _arval(obj, key, fallback):
    """Optional Arabic-script value; falls back to the Latin one when absent or blank."""
    v = (obj or {}).get(key)
    return v.strip() if isinstance(v, str) and v.strip() else fallback

_NAMES = {}
try:                                  # written by the parent process after the photo lookups
    with open(os.path.join(JOB, "names.json")) as f:
        _NAMES = json.load(f)
except Exception:
    pass

def _drawn(key):
    """Short name for the video: the resolved display name, else the surname of the typed name."""
    ent = scene[key]
    got = (_NAMES.get(key) or {}).get("display")
    return got or short_name(ent.get("name"))

NAME = {"en": {"a": _drawn("entity_a"), "b": _drawn("entity_b")},
        "ar": {"a": _arval(scene["entity_a"], "name_ar", _drawn("entity_a")),
               "b": _arval(scene["entity_b"], "name_ar", _drawn("entity_b"))}}
SUB = {"en": (scene.get("subtitle") or "").strip(),
       "ar": _arval(scene, "subtitle_ar", (scene.get("subtitle") or "").strip())}
ROWS = {"en": [r["label"] for r in rows],
        "ar": [_arval(r, "label_ar", r["label"]) for r in rows]}
AXL = {"en": [ax["label"] for ax in axes],
       "ar": [_arval(ax, "label_ar", ax["label"]) for ax in axes]}

# what the app actually sent, so a missing Arabic label set can be reported back
AR_SENT = {
    "entity_a.name_ar": bool(_arval(scene["entity_a"], "name_ar", "")),
    "entity_b.name_ar": bool(_arval(scene["entity_b"], "name_ar", "")),
    "subtitle_ar": bool(_arval(scene, "subtitle_ar", "")),
    "stats_rows[].label_ar": any(_arval(r, "label_ar", "") for r in rows),
    "radar.axes[].label_ar": any(_arval(ax, "label_ar", "") for ax in axes),
}
AR_ANY = any(AR_SENT.values())
AR_MISSING = [k for k, v in AR_SENT.items() if not v]

for lang in ("en", "ar"):
    t = pages.T[lang]
    t["pedri"] = NAME[lang]["a"]        # engine's internal left player slot
    t["bel"]   = NAME[lang]["b"]
    if SUB[lang]:
        t["sub"] = SUB[lang]
    t["rows"] = ROWS[lang]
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
            m.AX[lang] = AXL[lang]
if P.get("_auto_stats"):
    lib.MINROW8[0] = False
    lib.ROWMX[:] = P["_rowmx"]
# TODO: per-language axis labels - the contract supplies one label set,
# applied to both EN and AR for now (patched onto every module above).

# sample-data label: engine always prints it on data pages; to suppress it we
# blank the strings (kept simple and honest - the label is part of the layout)
# never print any "SAMPLE DATA" text, whatever the payload says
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

# ---- Arabic-script coverage: tell the app when an Arabic render had no Arabic text
if "ar" in P["output"]["languages"]:
    if not AR_ANY:
        vwarn("ar render: no Arabic-script text supplied (name_ar, subtitle_ar, label_ar); the Arabic render used the Latin names and labels")
    elif AR_MISSING:
        vwarn("ar render: Arabic-script fields not supplied (%s); those fell back to the Latin text" % ", ".join(AR_MISSING))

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
            raw = _read_url(url, 30 * 1024 * 1024, 60)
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
