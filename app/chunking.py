import json
from pathlib import Path

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/chunks.jsonl")


def chunk_text(text: str, chunk_size: int = 150, overlap: int = 30) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if(end >= len(words)):
            break


    return chunks


def main() -> None:
    records = []

    for path in sorted(RAW_DIR.iterdir()):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        for idx,chunk in enumerate(chunks):
            records.append({
                "chunk_id": f"{path.name}::{idx}",
                "source":path.name,
                "text": chunk,
            })

        

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    print(f"Created {len(records)} chunks -> {OUT_PATH}")


if __name__ == "__main__":
    main()