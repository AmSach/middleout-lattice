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
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, List, Tuple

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
    """Download books from Project Gutenberg with 50 parallel workers."""
    books_dir = data_dir / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    
    existing = len(list(books_dir.glob("*.txt")))
    downloaded = existing
    
    if existing >= count:
        print(f"Already have {existing} books, skipping download")
        return existing
    
    popular_ids = list(range(1, 70000))
    random.shuffle(popular_ids)
    
    mirror_urls = [
        "https://www.gutenberg.org/files/",
        "https://gutenberg.pglaf.org/",
    ]
    
    print(f"Downloading {count} Gutenberg books (50 parallel workers)...")
    
    def download_book(book_id: int) -> bool:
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
    
    with ThreadPoolExecutor(max_workers=50) as executor:
        futures = {executor.submit(download_book, bid): bid for bid in popular_ids[:count * 3]}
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


def download_code_datasets(data_dir: Path, limit: int = 8) -> int:
    """Download code datasets (Python, JS, C++, etc) in parallel."""
    code_dir = data_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    
    repos = [
        ("https://github.com/python/cpython/archive/refs/heads/main.zip", "cpython"),
        ("https://github.com/numpy/numpy/archive/refs/heads/main.zip", "numpy"),
        ("https://github.com/pandas-dev/pandas/archive/refs/heads/main.zip", "pandas"),
        ("https://github.com/scikit-learn/scikit-learn/archive/refs/heads/main.zip", "sklearn"),
        ("https://github.com/pallets/flask/archive/refs/heads/main.zip", "flask"),
        ("https://github.com/django/django/archive/refs/heads/main.zip", "django"),
        ("https://github.com/fastapi/fastapi/archive/refs/heads/main.zip", "fastapi"),
        ("https://github.com/pydantic/pydantic/archive/refs/heads/main.zip", "pydantic"),
        ("https://github.com/microsoft/TypeScript/archive/refs/heads/main.zip", "typescript"),
        ("https://github.com/facebook/react/archive/refs/heads/main.zip", "react"),
        ("https://github.com/vuejs/vue/archive/refs/heads/main.zip", "vue"),
        ("https://github.com/angular/angular/archive/refs/heads/main.zip", "angular"),
        ("https://github.com/microsoft/vscode/archive/refs/heads/main.zip", "vscode"),
        ("https://github.com/nodejs/node/archive/refs/heads/main.zip", "node"),
        ("https://github.com/webpack/webpack/archive/refs/heads/main.zip", "webpack"),
        ("https://github.com/vercel/next.js/archive/refs/heads/canary.zip", "nextjs"),
        ("https://github.com/tailwindlabs/tailwindcss/archive/refs/heads/main.zip", "tailwind"),
        ("https://github.com/torvalds/linux/archive/refs/heads/master.zip", "linux"),
        ("https://github.com/gcc-mirror/gcc/archive/refs/heads/master.zip", "gcc"),
        ("https://github.com/llvm/llvm-project/archive/refs/heads/main.zip", "llvm"),
        ("https://github.com/redis/redis/archive/refs/heads/unstable.zip", "redis"),
        ("https://github.com/postgres/postgres/archive/refs/heads/master.zip", "postgres"),
        ("https://github.com/golang/go/archive/refs/heads/master.zip", "golang"),
        ("https://github.com/rust-lang/rust/archive/refs/heads/master.zip", "rust"),
        ("https://github.com/BurntSushi/ripgrep/archive/refs/heads/master.zip", "ripgrep"),
        ("https://github.com/pytorch/pytorch/archive/refs/heads/main.zip", "pytorch"),
        ("https://github.com/tensorflow/tensorflow/archive/refs/heads/master.zip", "tensorflow"),
        ("https://github.com/huggingface/transformers/archive/refs/heads/main.zip", "transformers"),
        ("https://github.com/openai/whisper/archive/refs/heads/main.zip", "whisper"),
        ("https://github.com/microsoft/onnxruntime/archive/refs/heads/main.zip", "onnxruntime"),
        ("https://github.com/nginx/nginx/archive/refs/heads/master.zip", "nginx"),
        ("https://github.com/openssl/openssl/archive/refs/heads/master.zip", "openssl"),
        ("https://github.com/curl/curl/archive/refs/heads/master.zip", "curl"),
        ("https://github.com/git/git/archive/refs/heads/master.zip", "git"),
        ("https://github.com/neovim/neovim/archive/refs/heads/master.zip", "neovim"),
    ]
    repos = repos[:max(0, limit)]
    
    print(f"Downloading {len(repos)} code repositories (20 parallel workers)...")
    
    def download_repo(args):
        url, name = args
        dest = code_dir / f"{name}.zip"
        if dest.exists():
            return True
        return download_file_silent(url, dest)
    
    with ThreadPoolExecutor(max_workers=20) as executor:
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
        ("https://raw.githubusercontent.com/datasets/finance-vix/master/data/vix-daily.csv", "vix.csv"),
        ("https://raw.githubusercontent.com/datasets/cpi/master/data/cpi.csv", "cpi.csv"),
        ("https://raw.githubusercontent.com/datasets/gdp/master/data/gdp.csv", "gdp.csv"),
        ("https://raw.githubusercontent.com/datasets/population/master/data/population.csv", "population.csv"),
        ("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", "shakespeare.txt"),
        ("https://raw.githubusercontent.com/public-apis/public-apis/master/README.md", "public-apis.md"),
        ("https://raw.githubusercontent.com/ethereum-lists/chains/master/_data/chains.json", "blockchain-chains.json"),
        ("https://raw.githubusercontent.com/github/gitignore/main/README.md", "gitignore-readme.md"),
    ]
    
    print(f"Downloading {len(datasets)} JSON/CSV/MD datasets (15 parallel workers)...")
    
    def download_one(args):
        url, name = args
        dest = json_dir / name
        if dest.exists():
            return True
        return download_file_silent(url, dest)
    
    with ThreadPoolExecutor(max_workers=15) as executor:
        futures = [executor.submit(download_one, (url, name)) for url, name in datasets]
        success = sum(f.result() for f in tqdm.tqdm(as_completed(futures), total=len(datasets)))
    
    return success


def download_web_data(data_dir: Path) -> int:
    """Download HTML, CSS, JS files from popular sites."""
    web_dir = data_dir / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    
    urls = [
        ("https://raw.githubusercontent.com/h5bp/html5-boilerplate/main/dist/index.html", "html5-boilerplate.html"),
        ("https://raw.githubusercontent.com/twbs/bootstrap/main/dist/css/bootstrap.css", "bootstrap.css"),
        ("https://raw.githubusercontent.com/necolas/normalize.css/master/normalize.css", "normalize.css"),
        ("https://raw.githubusercontent.com/microsoft/TypeScript/main/README.md", "typescript-readme.md"),
        ("https://raw.githubusercontent.com/facebook/react/main/README.md", "react-readme.md"),
    ]
    
    print(f"Downloading {len(urls)} web files (10 parallel workers)...")
    
    def download_one(args):
        url, name = args
        dest = web_dir / name
        if dest.exists():
            return True
        return download_file_silent(url, dest)
    
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(download_one, (url, name)) for url, name in urls]
        success = sum(f.result() for f in tqdm.tqdm(as_completed(futures), total=len(urls)))
    
    return success


def download_config_files(data_dir: Path) -> int:
    """Download config files (YAML, TOML, INI, etc)."""
    config_dir = data_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    
    urls = [
        ("https://raw.githubusercontent.com/github/docs/main/README.md", "github-docs.md"),
        ("https://raw.githubusercontent.com/ansible/ansible/devel/examples/ansible.cfg", "ansible.cfg"),
        ("https://raw.githubusercontent.com/docker/docker.github.io/main/README.md", "docker-readme.md"),
        ("https://raw.githubusercontent.com/kubernetes/website/main/README.md", "k8s-readme.md"),
    ]
    
    print(f"Downloading {len(urls)} config files (8 parallel workers)...")
    
    def download_one(args):
        url, name = args
        dest = config_dir / name
        if dest.exists():
            return True
        return download_file_silent(url, dest)
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(download_one, (url, name)) for url, name in urls]
        success = sum(f.result() for f in tqdm.tqdm(as_completed(futures), total=len(urls)))
    
    return success


def download_markdown_docs(data_dir: Path) -> int:
    """Download markdown documentation files."""
    md_dir = data_dir / "markdown"
    md_dir.mkdir(parents=True, exist_ok=True)
    
    urls = [
        ("https://raw.githubusercontent.com/github/gitignore/main/README.md", "gitignore.md"),
        ("https://raw.githubusercontent.com/ossu/computer-science/main/README.md", "cs-curriculum.md"),
        ("https://raw.githubusercontent.com/tldr-pages/tldr/main/README.md", "tldr.md"),
        ("https://raw.githubusercontent.com/30-seconds/30-seconds-of-code/master/README.md", "30s-code.md"),
        ("https://raw.githubusercontent.com/vinta/awesome-python/main/README.md", "awesome-python.md"),
        ("https://raw.githubusercontent.com/jlevy/the-art-of-command-line/master/README.md", "art-command-line.md"),
        ("https://raw.githubusercontent.com/danistefanovic/build-your-own-x/master/README.md", "build-your-own-x.md"),
        ("https://raw.githubusercontent.com/kamranahmedse/developer-roadmap/master/readme.md", "developer-roadmap.md"),
        ("https://raw.githubusercontent.com/jwasham/coding-interview-university/main/README.md", "coding-interview-university.md"),
        ("https://raw.githubusercontent.com/sindresorhus/awesome/main/readme.md", "awesome.md"),
    ]
    
    print(f"Downloading {len(urls)} markdown docs (12 parallel workers)...")
    
    def download_one(args):
        url, name = args
        dest = md_dir / name
        if dest.exists():
            return True
        return download_file_silent(url, dest)
    
    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(download_one, (url, name)) for url, name in urls]
        success = sum(f.result() for f in tqdm.tqdm(as_completed(futures), total=len(urls)))
    
    return success


def download_log_samples(data_dir: Path) -> int:
    """Generate sample log files (syslog, nginx, apache, etc)."""
    log_dir = data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating sample log files...")
    
    syslog = []
    for i in range(1000):
        syslog.append(f"Jan {random.randint(1,28):02d} {random.randint(0,23):02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d} "
                     f"server{random.randint(1,10)} sshd[{random.randint(1000,9999)}]: "
                     f"Accepted publickey for user{random.randint(1,20)} from 192.168.{random.randint(0,255)}.{random.randint(1,254)} port {random.randint(1024,65535)}")
    (log_dir / "syslog.log").write_text("\n".join(syslog))
    
    nginx = []
    for i in range(1000):
        nginx.append(f'{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)} - - '
                    f'[{random.randint(1,28)}/{random.choice(["Jan","Feb","Mar"])}/2026:{random.randint(0,23):02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d} +0000] '
                    f'"GET /path{random.randint(1,100)} HTTP/1.1" {random.choice([200,301,404,500])} {random.randint(100,50000)} "-" "Mozilla/5.0"')
    (log_dir / "nginx_access.log").write_text("\n".join(nginx))
    
    apache = []
    for i in range(1000):
        apache.append(f"[{random.choice(['Mon','Tue','Wed'])} {random.choice(['Jan','Feb'])} {random.randint(1,28):02d} "
                    f"{random.randint(0,23):02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d} 2026] "
                    f"[core:error] [pid {random.randint(1000,9999)}] [client {random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}] "
                    f"File does not exist: /var/www/html/file{random.randint(1,100)}.html")
    (log_dir / "apache_error.log").write_text("\n".join(apache))
    
    json_logs = []
    for i in range(1000):
        entry = {
            "timestamp": f"2026-{random.randint(1,12):02d}-{random.randint(1,28):02d}T{random.randint(0,23):02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d}Z",
            "level": random.choice(["INFO", "WARN", "ERROR", "DEBUG"]),
            "service": f"service-{random.randint(1,10)}",
            "message": f"Processing request {random.randint(1000,9999)}",
            "duration_ms": random.randint(10, 1000),
            "user_id": random.randint(1, 10000),
        }
        json_logs.append(json.dumps(entry))
    (log_dir / "json_logs.log").write_text("\n".join(json_logs))
    
    return 4


def download_binary_samples(data_dir: Path) -> int:
    """Download/generate binary files (images, small binaries)."""
    bin_dir = data_dir / "binary"
    bin_dir.mkdir(parents=True, exist_ok=True)
    
    print("Generating binary test files...")
    
    for i in range(20):
        data = bytes(random.randint(0, 255) for _ in range(random.randint(1000, 10000)))
        (bin_dir / f"random_{i}.bin").write_bytes(data)
    
    import struct
    for i in range(10):
        data = struct.pack("<II", 0x1234, random.randint(100, 1000))
        data += bytes(random.randint(0, 255) for _ in range(random.randint(500, 5000)))
        (bin_dir / f"struct_{i}.bin").write_bytes(data)
    
    for i in range(10):
        pattern = bytes(random.randint(0, 255) for _ in range(16))
        data = pattern * random.randint(100, 500)
        (bin_dir / f"pattern_{i}.bin").write_bytes(data)
    
    return 40


def generate_synthetic_data(data_dir: Path, count: int = 2000) -> int:
    """Generate synthetic structured data for training."""
    synth_dir = data_dir / "synthetic"
    synth_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating {count} synthetic files...")
    
    for i in tqdm.tqdm(range(count)):
        file_type = random.choice(["json", "csv", "xml", "code", "text", "yaml", "toml", "ini", "html", "css", "sql"])
        
        if file_type == "json":
            data = {
                "id": i,
                "name": f"item_{i}",
                "values": [random.randint(0, 100) for _ in range(100)],
                "nested": {
                    "a": random.random(),
                    "b": random.choice(["foo", "bar", "baz"]),
                    "c": [{"x": j, "y": j * 2} for j in range(20)],
                },
            }
            (synth_dir / f"data_{i}.json").write_text(json.dumps(data, indent=2))
        
        elif file_type == "csv":
            lines = ["id,name,value,category,timestamp"]
            for j in range(100):
                lines.append(
                    f"{j},item_{j},{random.randint(0, 1000)},{random.choice(['A', 'B', 'C'])},2026-01-{random.randint(1,28):02d}"
                )
            (synth_dir / f"data_{i}.csv").write_text("\n".join(lines))
        
        elif file_type == "xml":
            values = " ".join(f"<value>{random.randint(0, 100)}</value>" for _ in range(20))
            xml = f"""<root>
  <item id=\"{i}\">
    <name>item_{i}</name>
    <values>
      {values}
    </values>
  </item>
</root>
"""
            (synth_dir / f"data_{i}.xml").write_text(xml)
        
        elif file_type == "code":
            code = f'''def function_{i}(x, y):
    """Function {i} - generated for training."""
    result = []
    for k in range(100):
        if x > y:
            result.append(x * k + y)
        else:
            result.append(y * k - x)
    return result

class Class{i}:
    def __init__(self, value):
        self.value = value
        self.data = [k for k in range(value)]
    
    def process(self):
        return sum(self.data) * {random.randint(1, 10)}
'''
            (synth_dir / f"code_{i}.py").write_text(code)
        
        elif file_type == "yaml":
            values = "\n".join(
                f"      - val{j}: {random.randint(0, 100)}" for j in range(5)
            )
            yaml = (
                f'version: "1.0"\n'
                f"config:\n"
                f"  id: {i}\n"
                f"  name: item_{i}\n"
                f"  settings:\n"
                f"    enabled: {random.choice(['true', 'false'])}\n"
                f"    count: {random.randint(1, 100)}\n"
                f"    values:\n"
                f"{values}\n"
            )
            (synth_dir / f"config_{i}.yaml").write_text(yaml)
        
        elif file_type == "toml":
            toml = (
                f"[database]\n"
                f"server = \"192.168.{random.randint(1,255)}.{random.randint(1,255)}\"\n"
                f"port = {random.randint(1024, 65535)}\n"
                f"name = \"db_{i}\"\n\n"
                f"[cache]\n"
                f"enabled = {random.choice(['true', 'false'])}\n"
                f"ttl = {random.randint(60, 3600)}\n\n"
                f"[[items]]\n"
                f"id = {i}\n"
                f"name = \"item_{i}\"\n"
            )
            (synth_dir / f"config_{i}.toml").write_text(toml)
        
        elif file_type == "ini":
            ini = (
                f"[section_{i}]\n"
                f"key1 = value_{i}\n"
                f"key2 = {random.randint(1, 100)}\n"
                f"key3 = {random.choice(['true', 'false'])}\n\n"
                f"[database]\n"
                f"host = localhost\n"
                f"port = {random.randint(1024, 65535)}\n"
            )
            (synth_dir / f"config_{i}.ini").write_text(ini)
        
        elif file_type == "html":
            items = "\n".join(f"            <li>Item {j}</li>" for j in range(10))
            html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Page {i}</title>
</head>
<body>
    <h1>Item {i}</h1>
    <div class=\"container\">
        <p>Content for item {i}</p>
        <ul>
{items}
        </ul>
    </div>
</body>
</html>"""
            (synth_dir / f"page_{i}.html").write_text(html)
        
        elif file_type == "css":
            css = f""".container-{i} {{
    width: {random.randint(100, 1000)}px;
    height: {random.randint(100, 800)}px;
    background-color: #{random.randint(0, 255):02x}{random.randint(0, 255):02x}{random.randint(0, 255):02x};
    margin: {random.randint(0, 50)}px;
    padding: {random.randint(0, 20)}px;
}}

.item-{i} {{
    display: flex;
    flex-direction: {random.choice(['row', 'column'])};
    justify-content: {random.choice(['center', 'flex-start', 'flex-end'])};
}}
"""
            (synth_dir / f"style_{i}.css").write_text(css)
        
        elif file_type == "sql":
            inserts = ",\n".join(
                f"({j}, 'user_{j}', 'user{j}@example.com')" for j in range(5)
            )
            sql = (
                f"-- Database schema {i}\n"
                f"CREATE TABLE users_{i} (\n"
                f"    id INTEGER PRIMARY KEY,\n"
                f"    name VARCHAR({random.randint(50, 255)}),\n"
                f"    email VARCHAR({random.randint(100, 255)}),\n"
                f"    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n"
                f");\n\n"
                f"INSERT INTO users_{i} (id, name, email) VALUES\n"
                f"{inserts};\n\n"
                f"SELECT * FROM users_{i} WHERE id < {random.randint(10, 100)};\n"
            )
            (synth_dir / f"query_{i}.sql").write_text(sql)
        
        else:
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
    
    for archive in tqdm.tqdm(list(data_dir.rglob("*.zip"))):
        extract_dir = archive.parent / archive.stem
        if extract_dir.exists():
            continue
        try:
            with zipfile.ZipFile(archive, 'r') as zf:
                zf.extractall(extract_dir)
        except Exception as e:
            print(f"Failed to extract {archive}: {e}")
    
    for archive in tqdm.tqdm(list(data_dir.rglob("*.tar.gz"))):
        extract_dir = archive.parent / archive.stem.replace(".tar", "")
        if extract_dir.exists():
            continue
        try:
            with tarfile.open(archive, 'r:gz') as tf:
                tf.extractall(extract_dir)
        except Exception as e:
            print(f"Failed to extract {archive}: {e}")


def build_training_shards(data_dir: Path, shard_size_mb: int = 32) -> Path:
    """Pack the generated corpus into contiguous shard files for much faster training."""
    shard_dir = data_dir / "train_shards"
    if shard_dir.exists():
        existing = sorted(shard_dir.glob("*.txt"))
        if existing:
            print(f"Using existing training shards in {shard_dir}")
            return shard_dir
    
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_limit = max(1, shard_size_mb) * 1024 * 1024
    buffer = bytearray()
    shard_index = 0
    included = 0
    source_root = data_dir.resolve()
    
    def should_skip(path: Path) -> bool:
        p = path.resolve()
        if p.is_dir():
            return True
        if shard_dir in p.parents or p == shard_dir:
            return True
        if p.name == "data_summary.json":
            return True
        if any(part.startswith(".") for part in p.relative_to(source_root).parts if part != "."):
            return True
        if p.suffix.lower() in {".zip", ".gz", ".bz2", ".tar"}:
            return True
        return False
    
    candidates = [p for p in sorted(data_dir.rglob("*")) if p.is_file() and not should_skip(p)]
    print(f"Building training shards from {len(candidates)} files...")
    
    def flush_shard() -> None:
        nonlocal shard_index, buffer
        if not buffer:
            return
        shard_path = shard_dir / f"shard_{shard_index:05d}.txt"
        shard_path.write_bytes(bytes(buffer))
        shard_index += 1
        buffer = bytearray()
    
    for path in tqdm.tqdm(candidates, desc="Sharding"):
        try:
            data = path.read_bytes()
        except Exception:
            continue
        rel = path.relative_to(data_dir).as_posix()
        header = f"\n<<<FILE path={rel} size={len(data)}>>>\n".encode("utf-8", errors="ignore")
        chunk = header + data + b"\n"
        included += 1
        if len(buffer) + len(chunk) > shard_limit and buffer:
            flush_shard()
        buffer.extend(chunk)
    
    flush_shard()
    manifest = {
        "source_files": included,
        "shards": shard_index,
        "shard_size_mb": shard_size_mb,
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Built {shard_index} training shards in {shard_dir}")
    return shard_dir


def count_files(data_dir: Path) -> dict:
    """Count files by type."""
    counts = {
        "txt": 0,
        "json": 0,
        "py": 0,
        "js": 0,
        "ts": 0,
        "css": 0,
        "html": 0,
        "md": 0,
        "csv": 0,
        "xml": 0,
        "yaml": 0,
        "yml": 0,
        "toml": 0,
        "ini": 0,
        "sql": 0,
        "log": 0,
        "bin": 0,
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
    code_limit: int = 8,
    include_json: bool = True,
    web: bool = True,
    configs: bool = True,
    markdown: bool = True,
    logs: bool = True,
    binary: bool = True,
    synthetic: bool = True,
    synthetic_count: int = 2000,
    tinyshakespeare: bool = True,
    build_shards: bool = True,
    shard_size_mb: int = 32,
) -> None:
    """
    Prepare comprehensive training data from multiple sources.
    
    Downloads: books, code, JSON, HTML, CSS, configs, logs, binaries, etc.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    
    total_files = 0
    
    print("\n" + "="*60)
    print("DOWNLOADING TRAINING DATA")
    print("="*60 + "\n")
    
    if gutenberg:
        n = download_gutenberg_books(data_dir, gutenberg_count)
        total_files += n
        print(f"✓ Gutenberg: {n} books\n")
    
    if code:
        n = download_code_datasets(data_dir, code_limit)
        total_files += n
        print(f"✓ Code repos: {n} archives\n")
    
    if include_json:
        n = download_json_datasets(data_dir)
        total_files += n
        print(f"✓ JSON/CSV datasets: {n} files\n")
    
    if web:
        n = download_web_data(data_dir)
        total_files += n
        print(f"✓ Web files (HTML/CSS/JS): {n} files\n")
    
    if configs:
        n = download_config_files(data_dir)
        total_files += n
        print(f"✓ Config files: {n} files\n")
    
    if markdown:
        n = download_markdown_docs(data_dir)
        total_files += n
        print(f"✓ Markdown docs: {n} files\n")
    
    if logs:
        n = download_log_samples(data_dir)
        total_files += n
        print(f"✓ Log files: {n} files\n")
    
    if binary:
        n = download_binary_samples(data_dir)
        total_files += n
        print(f"✓ Binary files: {n} files\n")
    
    if synthetic:
        n = generate_synthetic_data(data_dir, synthetic_count)
        total_files += n
        print(f"✓ Synthetic files: {n} files\n")
    
    if tinyshakespeare:
        download_tinyshakespeare(data_dir)
        total_files += 1
        print(f"✓ TinyShakespeare: 1 file\n")
    
    extract_all(data_dir)
    
    if build_shards:
        shard_dir = build_training_shards(data_dir, shard_size_mb=shard_size_mb)
        print(f"✓ Training shards: {shard_dir}\n")
    
    counts = count_files(data_dir)
    
    print("\n" + "=" * 60)
    print("TRAINING DATA SUMMARY")
    print("=" * 60)
    print(f"Text files (.txt):     {counts['txt']:,}")
    print(f"JSON files:            {counts['json']:,}")
    print(f"Python files (.py):    {counts['py']:,}")
    print(f"JavaScript (.js):      {counts['js']:,}")
    print(f"TypeScript (.ts):      {counts['ts']:,}")
    print(f"CSS files:             {counts['css']:,}")
    print(f"HTML files:            {counts['html']:,}")
    print(f"Markdown (.md):        {counts['md']:,}")
    print(f"CSV files:             {counts['csv']:,}")
    print(f"XML files:             {counts['xml']:,}")
    print(f"YAML files:            {counts['yaml'] + counts['yml']:,}")
    print(f"TOML files:            {counts['toml']:,}")
    print(f"INI files:             {counts['ini']:,}")
    print(f"SQL files:             {counts['sql']:,}")
    print(f"Log files:             {counts['log']:,}")
    print(f"Binary files:          {counts['bin']:,}")
    print(f"Other files:           {counts['other']:,}")
    print("-" * 60)
    print(f"Total size:            {counts['total_bytes'] / 1e6:,.1f} MB")
    print(f"Total size:            {counts['total_bytes'] / 1e9:,.2f} GB")
    print("=" * 60)
    
    summary_path = data_dir / "data_summary.json"
    summary_path.write_text(json.dumps(counts, indent=2))
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare comprehensive training data for neural compression")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--gutenberg", action="store_true", default=True)
    parser.add_argument("--gutenberg-count", type=int, default=5000)
    parser.add_argument("--code", action="store_true", default=True)
    parser.add_argument("--code-limit", type=int, default=8)
    parser.add_argument("--include-json", action="store_true", default=True, dest="include_json")
    parser.add_argument("--web", action="store_true", default=True)
    parser.add_argument("--configs", action="store_true", default=True)
    parser.add_argument("--markdown", action="store_true", default=True)
    parser.add_argument("--logs", action="store_true", default=True)
    parser.add_argument("--binary", action="store_true", default=True)
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.add_argument("--synthetic-count", type=int, default=2000)
    parser.add_argument("--shard-size-mb", type=int, default=32)
    parser.add_argument("--no-gutenberg", action="store_true")
    parser.add_argument("--no-code", action="store_true")
    parser.add_argument("--no-json", action="store_true", dest="no_include_json")
    parser.add_argument("--no-web", action="store_true")
    parser.add_argument("--no-configs", action="store_true")
    parser.add_argument("--no-markdown", action="store_true")
    parser.add_argument("--no-logs", action="store_true")
    parser.add_argument("--no-binary", action="store_true")
    parser.add_argument("--no-synthetic", action="store_true")
    parser.add_argument("--no-shards", action="store_true")
    
    args = parser.parse_args()
    
    prepare_training_data(
        data_dir=args.data_dir,
        gutenberg=args.gutenberg and not args.no_gutenberg,
        gutenberg_count=args.gutenberg_count,
        code=args.code and not args.no_code,
        code_limit=args.code_limit,
        include_json=args.include_json and not args.no_include_json,
        web=args.web and not args.no_web,
        configs=args.configs and not args.no_configs,
        markdown=args.markdown and not args.no_markdown,
        logs=args.logs and not args.no_logs,
        binary=args.binary and not args.no_binary,
        synthetic=args.synthetic and not args.no_synthetic,
        synthetic_count=args.synthetic_count,
        tinyshakespeare=True,
        build_shards=not args.no_shards,
        shard_size_mb=args.shard_size_mb,
    )
