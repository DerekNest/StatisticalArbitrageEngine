"""Shared polite HTTP layer: curl subprocess (the sandbox proxy works with curl),
<=2 requests/sec, every response cached to predmkt/cache/ keyed by URL hash."""
import hashlib, json, os, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
_last = [0.0]
MIN_GAP = 0.55  # seconds between network calls (~1.8 req/s)


def cached_json(url, tries=4):
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:40]
    path = os.path.join(CACHE, key + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    for attempt in range(tries):
        wait = MIN_GAP - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        out = subprocess.run(["curl", "-s", "-m", "30", "-w", "\n%{http_code}", url],
                             capture_output=True, text=True).stdout
        body, _, code = out.rpartition("\n")
        if code.strip() == "200":
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                data = None
            if data is not None:
                with open(path + ".tmp", "w") as f:
                    json.dump(data, f)
                os.replace(path + ".tmp", path)
                return data
        if code.strip() == "404":
            return None
        time.sleep(2 ** attempt)
    return None  # give up; caller treats as missing (logged by caller)
