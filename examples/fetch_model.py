import argparse
import pathlib
import sys
import urllib.error
import urllib.request

DEFAULT_MODELS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "nomic": "nomic-ai/nomic-embed-text-v1.5",
    "bge-reranker": "BAAI/bge-reranker-base",
    "modernbert": "answerdotai/ModernBERT-base",
    "qwen2.5": "Qwen/Qwen2.5-0.5B-Instruct",
    "smollm2": "HuggingFaceTB/SmolLM2-135M-Instruct",
}

REQUIRED_FILES = ("config.json", "model.safetensors")
TOKENIZER_CANDIDATES = ("tokenizer.json", "vocab.txt")


def download_file(url: str, dest: pathlib.Path) -> None:
    print(f"Downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "EmbedRoute/3.0"})
    with urllib.request.urlopen(req) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def ensure_file(repo_id: str, out_dir: pathlib.Path, filename: str, optional: bool = False) -> pathlib.Path | None:
    dest = out_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already exists, skipping: {dest}")
        return dest
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    try:
        download_file(url, dest)
        return dest
    except urllib.error.HTTPError as err:
        if optional and err.code == 404:
            return None
        print(f"Failed to download {url}: HTTP {err.code}", file=sys.stderr)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch safetensors, config.json, and tokenizer assets from HuggingFace Hub."
    )
    parser.add_argument(
        "model",
        nargs="?",
        default="bge-small",
        help=(
            "Preset (bge-small, minilm, nomic, bge-reranker, modernbert, qwen2.5, smollm2) "
            "or HuggingFace repo id (e.g. BAAI/bge-small-en-v1.5)"
        ),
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

    for filename in REQUIRED_FILES:
        if ensure_file(repo_id, out_dir, filename) is None:
            return 1

    tok_path = None
    for candidate in TOKENIZER_CANDIDATES:
        tok_path = ensure_file(repo_id, out_dir, candidate, optional=True)
        if tok_path is not None:
            break

    if tok_path is None:
        print("Failed to download tokenizer.json or vocab.txt", file=sys.stderr)
        return 1

    print(f"\nCheckpoint ready in {out_dir}")
    print(f"  EMBEDROUTE_MODEL={out_dir / 'model.safetensors'}")
    print(f"  EMBEDROUTE_VOCAB={tok_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
