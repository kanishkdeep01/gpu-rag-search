import json
from pathlib import Path
from urllib.request import Request, urlopen

API_URL = "https://api.github.com/repos/pytorch/pytorch/contents/docs/source/notes"
OUT_DIR = Path("data/raw")


def fetch_bytes(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "gpu-rag-search"})
    with urlopen(req, timeout=30) as resp:
        return resp.read()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = json.loads(fetch_bytes(API_URL))

    downloaded = 0
    skipped = 0

    for entry in entries:
        if entry["type"]!="file" or not entry["name"].endswith((".md",".rst")):
            skipped +=1
            continue
        
           

        dest = OUT_DIR / entry["name"]

       
        if dest.exists():
            skipped += 1
            continue 

        
        content = fetch_bytes(entry["download_url"])
        dest.write_bytes(content)
        downloaded +=1
        print(f"Downloaded: {entry['name']}")

    total = len(list(OUT_DIR.iterdir()))
    print(f"Done. downloaded={downloaded}, skipped={skipped}, total_in_raw={total}")


if __name__ == "__main__":
    main()