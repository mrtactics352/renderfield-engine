"""Build the La Liga 2024/25 stat pool (data/pool_140_2024.csv) or run the two pre-checks.
Usage: python3 scripts/build_pool.py check|pool
Key comes from env API_FOOTBALL_KEY. Paced under 10 requests per minute; stops on any 429."""
import csv, json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
import apifootball as af

LEAGUE, SEASON = 140, 2024
OUT = "data"
os.makedirs(OUT, exist_ok=True)

def tsdb_apif_id(tsdb_id):
    req = urllib.request.Request("https://www.thesportsdb.com/api/v1/json/123/lookupplayer.php?id=%s" % tsdb_id,
                                 headers={"User-Agent": "renderfield-engine"})
    d = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
    p = (d.get("players") or [{}])[0]
    return p.get("strPlayer"), p.get("idAPIfootball")

def save(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)

def check():
    rep = {"season": SEASON, "league": LEAGUE}
    try:
        # (a) same player?  Pedri, TheSportsDB id 34172243
        nm, aid = tsdb_apif_id("34172243")
        rep["a_tsdb"] = {"name": nm, "idAPIfootball": aid}
        print("TheSportsDB record: %s idAPIfootball=%s" % (nm, aid), flush=True)
        d = af.get("/players", id=aid, season=SEASON)
        rep["a_errors"] = d.get("errors") or None
        r = (d.get("response") or [])
        if r:
            pl = r[0]["player"]
            tot = af.stat_totals(r[0].get("statistics"))
            rep["a_api"] = {"id": pl.get("id"), "name": pl.get("name"), "firstname": pl.get("firstname"),
                            "lastname": pl.get("lastname"), "birth": (pl.get("birth") or {}).get("date"),
                            "nationality": pl.get("nationality"), "la_liga_totals": tot,
                            "teams_leagues": [((s.get("team") or {}).get("name"), (s.get("league") or {}).get("name"),
                                               (s.get("games") or {}).get("minutes")) for s in r[0].get("statistics", [])]}
            rep["a_raw_passes_block"] = [s.get("passes") for s in r[0].get("statistics", []) if (s.get("league") or {}).get("id") == LEAGUE]
        else:
            rep["a_api"] = None
        # (b) squad size and paging for one team
        t = af.get("/teams", league=LEAGUE, season=SEASON)
        teams = [(x["team"]["id"], x["team"]["name"]) for x in t.get("response", [])]
        rep["teams"] = {"count": len(teams), "list": teams}
        tid = next((i for i, n in teams if "Barcelona" in n), teams[0][0] if teams else None)
        if tid:
            d = af.get("/players", team=tid, season=SEASON, page=1)
            pg = d.get("paging") or {}
            rep["b"] = {"team_id": tid, "paging": pg, "players_on_page1": len(d.get("response") or []),
                        "errors": d.get("errors") or None}
    except af.Stop as e:
        rep["stopped"] = str(e)
        print("STOPPED:", e, flush=True)
    rep["requests"] = af.COUNT[0]
    rep["log"] = af.LOG
    save("check_report.json", rep)

def pool():
    rows, seen = {}, {}
    t = af.get("/teams", league=LEAGUE, season=SEASON)
    teams = [(x["team"]["id"], x["team"]["name"]) for x in t.get("response", [])]
    if not teams:
        raise af.Stop("no teams returned: %s" % json.dumps(t.get("errors")))
    for tid, tname in teams:
        page, total = 1, 1
        while page <= total:
            d = af.get("/players", team=tid, season=SEASON, page=page)
            total = int((d.get("paging") or {}).get("total") or 1)
            for e in d.get("response") or []:
                tot = af.stat_totals(e.get("statistics"))
                if not tot or not tot["minutes"]:
                    continue
                pid = e["player"]["id"]
                if pid in rows:       # player seen for two teams: add up
                    for k in tot:
                        if isinstance(tot[k], (int, float)) and k != "pos":
                            rows[pid][k] += tot[k]
                    continue
                rows[pid] = dict(tot, id=pid, name=e["player"].get("name"), tsdb=None)
            page += 1
    cols = ["id", "name", "team", "pos", "minutes", "apps", "goals", "assists", "shots", "key_passes", "dribbles",
            "tackles", "interceptions", "duels_won", "duels_total", "passes_total", "passes_acc"]
    with open(os.path.join(OUT, "pool_%d_%d.csv" % (LEAGUE, SEASON)), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: -r["minutes"]):
            w.writerow(r)
    save("pool_report.json", {"teams": len(teams), "players": len(rows), "requests": af.COUNT[0], "log": af.LOG})
    print("pool: %d players, %d requests" % (len(rows), af.COUNT[0]), flush=True)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    try:
        check() if mode == "check" else pool()
    except af.Stop as e:
        save("pool_report.json", {"stopped": str(e), "requests": af.COUNT[0], "log": af.LOG})
        print("STOPPED:", e, flush=True)
        sys.exit(0)
