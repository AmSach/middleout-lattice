#!/usr/bin/env python3
"""
Enhanced data preparation with multiple sources.
Downloads: Gutenberg books, Wikipedia, code datasets, diverse text files.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import tqdm


def download_file(url: str, dest: Path, desc: str = None) -> bool:
    """Download a file with error handling."""
    try:
        if desc:
            print(f"{desc}...")
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"Warning: failed to download {url}: {e}")
        return False


def download_file_silent(url: str, dest: Path) -> bool:
    """Download without printing (for parallel use)."""
    try:
        urllib.request.urlretrieve(url, dest)
        return True
    except:
        return False


def download_gutenberg_books(data_dir: Path, count: int = 5000) -> int:
    """Download books from Project Gutenberg."""
    books_dir = data_dir / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    
    # Count existing
    existing = len(list(books_dir.glob("*.txt")))
    downloaded = existing
    
    if existing >= count:
        print(f"Already have {existing} books, skipping download")
        return existing
    
    # Popular book IDs from Project Gutenberg
    popular_ids = list(range(1, 60000))
    random.shuffle(popular_ids)
    
    # Mirror URLs for parallel downloading
    mirror_urls = [
        "https://www.gutenberg.org/files/",
        "https://gutenberg.pglaf.org/",
    ]
    
    print(f"Downloading {count} Gutenberg books (parallel)...")
    
    def download_book(book_id: int) -> bool:
        """Download a single book."""
        dest = books_dir / f"book_{book_id}.txt"
        if dest.exists():
            return False
            
        for ext in [".txt", "-0.txt", "-8.txt", ".txt.utf-8"]:
            for mirror in mirror_urls:
                url = f"{mirror}{book_id}/{book_id}{ext}"
                try:
                    urllib.request.urlretrieve(url, dest)
                    return True
                except:
                    continue
        return False
    
    # Parallel download with 20 workers
    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(download_book, bid): bid for bid in popular_ids[:count*2]}
        pbar = tqdm.tqdm(total=count, initial=downloaded)
        
        for future in as_completed(futures):
            if downloaded >= count:
                break
            if future.result():
                downloaded += 1
                pbar.update(1)
        
        executor.shutdown(wait=False, cancel_futures=True)
        pbar.close()
    
    return downloaded


def download_code_datasets(data_dir: Path) -> int:
    """Download code datasets (Python, JS, etc) in parallel."""
    code_dir = data_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    
    repos = [
        ("https://github.com/python/cpython/archive/refs/heads/main.zip", "cpython"),
        ("https://github.com/numpy/numpy/archive/refs/heads/main.zip", "numpy"),
        ("https://github.com/pallets/flask/archive/refs/heads/main.zip", "flask"),
        ("https://github.com/django/django/archive/refs/heads/main.zip", "django"),
        ("https://github.com/microsoft/TypeScript/archive/refs/heads/main.zip", "typescript"),
        ("https://github.com/facebook/react/archive/refs/heads/main.zip", "react"),
        ("https://github.com/torvalds/linux/archive/refs/heads/master.zip", "linux"),
        ("https://github.com/pytorch/pytorch/archive/refs/heads/main.zip", "pytorch"),
        ("https://github.com/microsoft/vscode/archive/refs/heads/main.zip", "vscode"),
        ("https://github.com/nodejs/node/archive/refs/heads/main.zip", "node"),
        ("https://github.com/webpack/webpack/archive/refs/heads/main.zip", "webpack"),
        ("https://github.com/tensorflow/tensorflow/archive/refs/heads/master.zip", "tensorflow"),
    ]
    
    print(f"Downloading {len(repos)} code repositories (parallel)...")
    
    def download_repo(args):
        url, name = args
        dest = code_dir / f"{name}.zip"
        if dest.exists():
            return True
        return download_file_silent(url, dest)
    
    # Parallel download with 8 workers
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(download_repo, (url, name)): name for url, name in repos}
        success = 0
        
        for future in tqdm.tqdm(as_completed(futures), total=len(repos)):
            if future.result():
                success += 1
    
    return success


def download_json_datasets(data_dir: Path) -> int:
    """Download JSON/structured data in parallel."""
    json_dir = data_dir / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = [
        ("https://raw.githubusercontent.com/json-iterator/test-data/master/large-file.json", "large.json"),
        ("https://raw.githubusercontent.com/jdorfman/awesome-json-datasets/master/data/census.gov/us-states.json", "us-states.json"),
        ("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", "shakespeare.txt"),
    ]
    
    print(f"Downloading {len(datasets)} JSON/text datasets (parallel)...")
    
    def download_one(args):
        url, name = args
        dest = json_dir / name
        if dest.exists():
            return True
        return download_file_silent(url, dest)
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(download_one, (url, name)) for url, name in datasets]
        success = sum(f.result() for f in tqdm.tqdm(as_completed(futures), total=len(datasets)))
    
    return success


def generate_synthetic_data(data_dir: Path, count: int = 1000) -> int:
    """Generate synthetic structured data for training."""
    synth_dir = data_dir / "synthetic"
    synth_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating {count} synthetic files...")
    
    for i in tqdm.tqdm(range(count)):
        # Randomly choose file type
        file_type = random.choice(["json", "csv", "xml", "code", "text"])
        
        if file_type == "json":
            # Generate nested JSON
            data = {
                "id": i,
                "name": f"item_{i}",
                "values": [random.randint(0, 100) for _ in range(100)],
                "nested": {
                    "a": random.random(),
                    "b": random.choice(["foo", "bar", "baz"]),
                    "c": [{"x": j, "y": j * 2} for j in range(20)]
                }
            }
            (synth_dir / f"data_{i}.json").write_text(json.dumps(data, indent=2))
            
        elif file_type == "csv":
            # Generate CSV
            lines = ["id,name,value,category"]
            for j in range(100):
                lines.append(f"{j},item_{j},{random.randint(0, 1000)},{random.choice(['A', 'B', 'C'])}")
            (synth_dir / f"data_{i}.csv").write_text("\n".join(lines))
            
        elif file_type == "xml":
            # Generate XML
            xml = f"""<?xml version="1.0"?>
<root id="{i}">
    <name>item_{i}</name>
    <values>
        {"".join(f"<value>{random.randint(0, 100)}</value>" for _ in range(20))}
    </values>
</root>"""
            (synth_dir / f"data_{i}.xml").write_text(xml)
            
        elif file_type == "code":
            # Generate Python code
            code = f'''def function_{i}(x, y):
    """Function {i} - generated for training."""
    result = []
    for i in range(100):
        if x > y:
            result.append(x * i + y)
        else:
            result.append(y * i - x)
    return result

class Class{i}:
    def __init__(self, value):
        self.value = value
        self.data = [i for i in range(value)]
    
    def process(self):
        return sum(self.data) * {random.randint(1, 10)}
'''
            (synth_dir / f"code_{i}.py").write_text(code)
            
        else:  # text
            # Generate prose-like text
            words = ["the", "a", "is", "are", "was", "were", "be", "been", "being",
                     "have", "has", "had", "do", "does", "did", "will", "would",
                     "could", "should", "may", "might", "must", "shall", "can"]
            text = " ".join(random.choice(words) for _ in range(500))
            (synth_dir / f"text_{i}.txt").write_text(text)
    
    return count


def download_tinyshakespeare(data_dir: Path) -> bool:
    """Download tinyshakespeare dataset."""
    ts_dir = data_dir / "tinyshakespeare"
    ts_dir.mkdir(parents=True, exist_ok=True)
    
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    dest = ts_dir / "input.txt"
    
    if dest.exists():
        return True
    
    return download_file(url, dest, "Downloading tinyshakespeare")


def extract_all(data_dir: Path) -> None:
    """Extract all archives in data directory."""
    print("Extracting archives...")
    
    for archive in data_dir.rglob("*.zip"):
        extract_dir = archive.parent / archive.stem
        if extract_dir.exists():
            continue
        print(f"Extracting {archive.name}...")
        try:
            with zipfile.ZipFile(archive, 'r') as zf:
                zf.extractall(extract_dir)
        except Exception as e:
            print(f"Failed to extract {archive}: {e}")
    
    for archive in data_dir.rglob("*.tar.gz"):
        extract_dir = archive.parent / archive.stem.replace(".tar", "")
        if extract_dir.exists():
            continue
        print(f"Extracting {archive.name}...")
        try:
            with tarfile.open(archive, 'r:gz') as tf:
                tf.extractall(extract_dir)
        except Exception as e:
            print(f"Failed to extract {archive}: {e}")


def count_files(data_dir: Path) -> dict:
    """Count files by type."""
    counts = {
        "txt": 0,
        "json": 0,
        "py": 0,
        "js": 0,
        "csv": 0,
        "xml": 0,
        "other": 0,
        "total_bytes": 0,
    }
    
    for f in data_dir.rglob("*"):
        if not f.is_file():
            continue
        if f.suffix in [".zip", ".gz", ".bz2", ".tar"]:
            continue
            
        ext = f.suffix.lstrip(".").lower()
        if ext in counts:
            counts[ext] += 1
        else:
            counts["other"] += 1
        
        counts["total_bytes"] += f.stat().st_size
    
    return counts


def prepare_training_data(
    data_dir: Path,
    gutenberg: bool = True,
    gutenberg_count: int = 5000,
    code: bool = True,
    include_json: bool = True,
    synthetic: bool = True,
    synthetic_count: int = 2000,
    tinyshakespeare: bool = True,
) -> None:
    """
    Prepare training data from multiple sources.
    
    Args:
        data_dir: Directory to store training data
        gutenberg: Download Gutenberg books
        gutenberg_count: Number of books to download
        code: Download code repositories
        json: Download JSON datasets
        synthetic: Generate synthetic data
        synthetic_count: Number of synthetic files
        tinyshakespeare: Download tinyshakespeare
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    
    total_files = 0
    
    if gutenberg:
        n = download_gutenberg_books(data_dir, gutenberg_count)
        total_files += n
        print(f"Gutenberg: {n} books")
    
    if code:
        n = download_code_datasets(data_dir)
        total_files += n
        print(f"Code repos: {n} archives")
    
    if include_json:
        n = download_json_datasets(data_dir)
        total_files += n
        print(f"JSON datasets: {n} files")
    
    if synthetic:
        n = generate_synthetic_data(data_dir, synthetic_count)
        total_files += n
        print(f"Synthetic: {n} files")
    
    if tinyshakespeare:
        download_tinyshakespeare(data_dir)
        total_files += 1
    
    # Extract archives
    extract_all(data_dir)
    
    # Count final files
    counts = count_files(data_dir)
    
    print("\n" + "=" * 60)
    print("TRAINING DATA SUMMARY")
    print("=" * 60)
    print(f"Text files (.txt): {counts['txt']}")
    print(f"JSON files: {counts['json']}")
    print(f"Python files: {counts['py']}")
    print(f"JavaScript files: {counts['js']}")
    print(f"CSV files: {counts['csv']}")
    print(f"XML files: {counts['xml']}")
    print(f"Other files: {counts['other']}")
    print("-" * 60)
    print(f"Total size: {counts['total_bytes'] / 1e6:.1f} MB")
    print(f"Total size: {counts['total_bytes'] / 1e9:.2f} GB")
    print("=" * 60)
    
    # Save summary
    summary_path = data_dir / "data_summary.json"
    summary_path.write_text(json.dumps(counts, indent=2))
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--gutenberg", action="store_true", default=True)
    parser.add_argument("--gutenberg-count", type=int, default=5000)
    parser.add_argument("--code", action="store_true", default=True)
    parser.add_argument("--include-json", action="store_true", default=True, dest="include_json")
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.add_argument("--synthetic-count", type=int, default=2000)
    parser.add_argument("--no-gutenberg", action="store_true")
    parser.add_argument("--no-code", action="store_true")
    parser.add_argument("--no-json", action="store_true", dest="no_include_json")
    parser.add_argument("--no-synthetic", action="store_true")
    
    args = parser.parse_args()
    
    prepare_training_data(
        data_dir=args.data_dir,
        gutenberg=args.gutenberg and not args.no_gutenberg,
        gutenberg_count=args.gutenberg_count,
        code=args.code and not args.no_code,
        include_json=args.include_json and not args.no_include_json,
        synthetic=args.synthetic and not args.no_synthetic,
        synthetic_count=args.synthetic_count,
    )
