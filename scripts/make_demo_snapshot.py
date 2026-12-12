"""Save the dashboard's GET responses for one finished synthetic run as static files.

Usage (dashboard must be running locally with a finished synthetic run):
    python scripts/make_demo_snapshot.py COHORT_ID frontend/demo
Then fetch the four qc_*.png artifacts into frontend/demo/artifacts/ and replace absolute
paths in log.json (see docs/VERCEL_DEMO.md).
"""
import json, sys, re
from pathlib import Path
from urllib.request import urlopen, ProxyHandler, build_opener

BASE = "http://127.0.0.1:8765"
OUT = Path(sys.argv[2])
cohort = sys.argv[1]
opener = build_opener(ProxyHandler({}))

def get(path):
    with opener.open(BASE + path, timeout=60) as r:
        return r.read(), r.headers.get("Content-Type", "")

def save_json(rel, path, patch=None):
    raw, _ = get(path)
    data = json.loads(raw)
    if patch:
        data = patch(data)
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return data

def health_patch(d):
    d["demo_mode"] = True
    d["model_dir_available"] = False
    return d

save_json("health.json", "/api/health", health_patch)
save_json("authorization.json", "/api/authorization")
save_json("authorization_readiness.json", "/api/authorization/readiness")
save_json("pilot_readiness.json", "/api/pilot/readiness")
save_json("pipeline_verification.json", "/api/pipeline/verification")
save_json("intake_sessions.json", "/api/intake/sessions", lambda d: {"sessions": []})
save_json("runs.json", "/api/runs")
run = save_json("run.json", f"/api/runs/{cohort}")
save_json("process.json", f"/api/runs/{cohort}/process")
save_json("log.json", f"/api/runs/{cohort}/log")
subj = run["subjects"][0]["subject_id"] if "subjects" in run else None
print("subject", subj)
sid = subj
detail = save_json("subject.json", f"/api/runs/{cohort}/subjects/{sid}")
save_json("connectivity.json", f"/api/runs/{cohort}/subjects/{sid}/connectivity")
for roi in range(1, 201):
    save_json(f"timeseries/{roi}.json", f"/api/runs/{cohort}/subjects/{sid}/timeseries?roi={roi}")
names = set(re.findall(r"/artifact/([A-Za-z0-9_.\-]+)", json.dumps(detail)))
names |= set(v for v in detail.get("artifacts", {}).values() if isinstance(v, str)) if isinstance(detail.get("artifacts"), dict) else set()
print("artifact names", sorted(names))
for n in sorted(names):
    try:
        raw, ct = get(f"/api/runs/{cohort}/subjects/{sid}/artifact/{n}")
    except Exception as e:
        print("skip", n, e); continue
    p = OUT / "artifacts" / n
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(raw)
print("done")
