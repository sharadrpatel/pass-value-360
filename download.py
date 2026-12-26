"""Download StatsBomb open data (events + 360 freeze frames) for the competitions this project uses."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import urlopen

RAW = Path(__file__).parent / "data" / "raw"
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITIONS = {  # (competition_id, season_id): label
    (55, 43): "Euro 2020", (43, 106): "World Cup 2022", (55, 282): "Euro 2024",
    (53, 106): "Women's Euro 2022", (72, 107): "Women's World Cup 2023", (53, 315): "Women's Euro 2025",
}


def fetch(path):
    dest = RAW / path
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(6):
            try:
                body = urlopen(f"{BASE}/{path}", timeout=120).read()
                break
            except HTTPError as e:
                if e.code == 404:
                    return None
                if attempt == 5:
                    raise
            except (OSError, HTTPException):  # dropped or truncated connection
                if attempt == 5:
                    raise
        try:
            json.loads(body)
        except json.JSONDecodeError as e:  # at least one 360 file is malformed upstream
            print(f"skipping {path}: invalid JSON at source ({e})", flush=True)
            return None
        dest.write_bytes(body)
    return dest


if __name__ == "__main__":
    jobs = []
    for (comp, season), label in COMPETITIONS.items():
        matches = json.loads(fetch(f"matches/{comp}/{season}.json").read_text())
        ids = [m["match_id"] for m in matches if m.get("match_status_360") == "available"]
        print(label, len(matches), "matches,", len(ids), "with 360 data", flush=True)
        jobs += [f"{kind}/{i}.json" for i in ids for kind in ("events", "three-sixty")]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(fetch, jobs))
    print("files:", sum(g is not None for g in got), "missing:", [j for j, g in zip(jobs, got) if g is None])
