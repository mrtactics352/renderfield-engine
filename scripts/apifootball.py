"""Small API-Football client: key from env API_FOOTBALL_KEY (never printed), paced, stops on 429."""
import json, os, time, urllib.parse, urllib.request, urllib.error

BASE = "https://v3.football.api-sports.io"
GAP = 6.5            # seconds between requests = under 10 per minute
MAX_REQ = 70         # hard cap per process (free plan: 100 per day)

class Stop(Exception):
    pass

_last = [0.0]
COUNT = [0]
LOG = []

def get(path, **params):
    key = os.environ.get("API_FOOTBALL_KEY", "").strip()
    if not key:
        raise Stop("API_FOOTBALL_KEY is not set")
    if COUNT[0] >= MAX_REQ:
        raise Stop("request cap reached (%d)" % MAX_REQ)
    wait = GAP - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={"x-apisports-key": key, "User-Agent": "renderfield-engine"})
    _last[0] = time.time()
    COUNT[0] += 1
    hdr = {}
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            body = r.read()
            hdr = {k.lower(): v for k, v in r.headers.items()}
            status = r.status
    except urllib.error.HTTPError as e:
        status = e.code
        body = e.read()
        hdr = {k.lower(): v for k, v in e.headers.items()}
    note = {"path": path, "params": params, "http": status,
            "remaining_day": hdr.get("x-ratelimit-requests-remaining"),
            "remaining_min": hdr.get("x-ratelimit-remaining")}
    if status == 429:
        LOG.append(note)
        raise Stop("HTTP 429 from API-Football on %s" % path)
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except Exception:
        LOG.append(dict(note, error="unreadable body"))
        raise Stop("unreadable answer from %s (http %s)" % (path, status))
    errs = data.get("errors")
    if errs:
        note["errors"] = errs
    note["results"] = data.get("results")
    note["paging"] = data.get("paging")
    LOG.append(note)
    print("api %s %s -> http %s results=%s paging=%s errors=%s left_today=%s" % (
        path, params, status, data.get("results"), data.get("paging"),
        json.dumps(errs) if errs else "none", hdr.get("x-ratelimit-requests-remaining")), flush=True)
    if status == 429 or (isinstance(errs, dict) and any("rate" in str(v).lower() for v in errs.values())):
        raise Stop("rate limit reported: %s" % json.dumps(errs))
    return data

def stat_totals(entries, league=140):
    """Sum the statistics blocks of one player for one league. Returns dict or None."""
    t = dict(minutes=0, apps=0, goals=0, assists=0, shots=0, key_passes=0, dribbles=0,
             tackles=0, interceptions=0, duels_won=0, duels_total=0, passes_total=0, passes_acc=0,
             pos=None, team=None)
    seen = False
    for s in entries or []:
        if (s.get("league") or {}).get("id") != league:
            continue
        seen = True
        g = s.get("games") or {}
        n = lambda d, k: (d.get(k) or 0)
        t["minutes"] += n(g, "minutes"); t["apps"] += n(g, "appearences")
        t["pos"] = t["pos"] or g.get("position")
        t["team"] = t["team"] or (s.get("team") or {}).get("name")
        t["goals"] += n(s.get("goals") or {}, "total"); t["assists"] += n(s.get("goals") or {}, "assists")
        t["shots"] += n(s.get("shots") or {}, "total")
        p = s.get("passes") or {}
        t["key_passes"] += n(p, "key"); t["passes_total"] += n(p, "total")
        # API-Football "accuracy" is the average accurate passes per appearance (Pedri 2024: 63 with
        # 2574 passes in 36 apps = 88%), so accurate passes in total = accuracy * appearances.
        try:
            t["passes_acc"] += float(p.get("accuracy") or 0) * n(g, "appearences")
        except Exception:
            pass
        t["dribbles"] += n(s.get("dribbles") or {}, "success")
        t["tackles"] += n(s.get("tackles") or {}, "total"); t["interceptions"] += n(s.get("tackles") or {}, "interceptions")
        d = s.get("duels") or {}
        t["duels_won"] += n(d, "won"); t["duels_total"] += n(d, "total")
    return t if seen else None
