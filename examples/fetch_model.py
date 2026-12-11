import argparse
import pathlib
import sys
import urllib.error
import urllib.request

DEFAULT_MODELS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "nomic": "nomic-ai/nomic-embed-text-v1.5",
}

FILES = ("config.json", "model.safetensors", "vocab.txt")


def download_file(url: str, dest: pathlib.Path) -> None:
    print(f"Downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "EmbedRoute/0.1"})
    with urllib.request.urlopen(req) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch safetensors, config.json, and vocab.txt from HuggingFace Hub."
    )
    parser.add_argument(
        "model",
        nargs="?",
        default="bge-small",
        help="Preset (bge-small, minilm, nomic) or HuggingFace repo id (e.g. BAAI/bge-small-en-v1.5)",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Destination directory (default: models/<repo-name>)",
    )
    args = parser.parse_args()

    repo_id = DEFAULT_MODELS.get(args.model, args.model)
    folder_name = repo_id.split("/")[-1]
    out_dir = args.out_dir or pathlib.Path("models") / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        dest = out_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Already exists, skipping: {dest}")
            continue
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        try:
            download_file(url, dest)
        except urllib.error.HTTPError as err:
            print(f"Failed to download {url}: HTTP {err.code}", file=sys.stderr)
            return 1

    print(f"\nCheckpoint ready in {out_dir}")
    print(f"  EMBEDROUTE_MODEL={out_dir / 'model.safetensors'}")
    print(f"  EMBEDROUTE_VOCAB={out_dir / 'vocab.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
