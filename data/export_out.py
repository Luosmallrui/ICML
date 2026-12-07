"""Export the raw experiment outputs (gonogo/out/) into data/gonogo_out/ of this repository.

Sources, in order of priority:
  --server DIR   a copy of gonogo/out/ from the GPU server (canonical), checked against --server-sha (sha256sum output)
  --local DIR    the local gonogo/out/; only files missing from --server are taken (analysis outputs made locally)

Every file is copied except
  * model checkpoints and hidden-state features (ckpt*/, feats*/, *.npy, *.pt, *.safetensors),
  * lock/done markers and temporary generation caches (*.lock, *.done, *.tmp.gen.jsonl, *.jsonl.gen.jsonl),
  * exact duplicates, which are dropped where the server copy was made (see data/README.md).
Changes to what is copied, each recorded in data/CHANGES.tsv with the sha256 of the original:
  * reasoning-mode files (name contains "think" or starts with "selT"): string fields longer than 10,000 characters
    (the full reasoning text) are removed from every record; every other field is kept,
  * server and local absolute paths are replaced by placeholders,
  * files larger than 10 MB are stored gzip-compressed (deterministic, mtime 0) as <name>.gz.
data/MANIFEST.sha256 lists the sha256 of every exported file's uncompressed content (run `sha256sum -c` in data/gonogo_out
after `gunzip -k`). Personal identifiers that must not survive are read from ../method_rewrite/identifiers.local.txt
(not in version control); the export fails if one is found.
"""
import argparse
import gzip
import hashlib
import io
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "gonogo_out"
GZ_LIMIT = 10 * 1024 * 1024
LONG = 10_000

SCRUB = [
    (r"/data/home/\d+/supreme-octo-succotash/", "<repo>/"),
    (r"/data/home/\d+/", "<server-home>/"),
    (r"C:[/\\]+Users[/\\]+DELL[/\\]+Downloads[/\\]+attention[/\\]+repo[/\\]+", "<repo>/"),
    (r"C:[/\\]+Users[/\\]+DELL[/\\]+Downloads[/\\]+attention[/\\]+attention[/\\]+", "<snapshot>/"),
    (r"supreme-octo-succotash", "<repo>"),
]
_IDS = [re.escape(s.strip()) for s in
        (HERE.parent / "method_rewrite" / "identifiers.local.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
assert _IDS, "identifiers.local.txt is empty"
FORBIDDEN = re.compile(r"(?i)" + "|".join(_IDS + [r"supreme-octo", r"@gmail", r"Users[/\\]+DELL", r"sk-[A-Za-z0-9]{16}",
                                                  r"/data/home/\d"]))


def excluded(rel):
    parts = rel.split("/")
    name = parts[-1]
    return (any(p.startswith(("ckpt", "feats")) for p in parts[:-1]) or name.startswith("feats")
            or name.endswith((".npy", ".pt", ".safetensors", ".lock", ".done", ".tmp.gen.jsonl", ".jsonl.gen.jsonl")))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def strip_long(raw):
    """Remove string fields longer than LONG characters (in any record) from every record of a jsonl file."""
    text = raw.decode("utf-8")
    recs = [json.loads(line) for line in text.splitlines() if line.strip()]
    long_fields = sorted({k for r in recs for k, v in r.items() if isinstance(v, str) and len(v) > LONG})
    if not long_fields:
        return raw, []
    ascii_only = all(ord(c) < 128 for c in text)
    out = "".join(json.dumps({k: v for k, v in r.items() if k not in long_fields}, ensure_ascii=ascii_only) + "\n"
                  for r in recs)
    return out.encode("utf-8"), long_fields


def scrub(raw):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw, False
    new = text
    for a, b in SCRUB:
        new = re.sub(a, b, new)
    return new.encode("utf-8"), new != text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--server-sha", type=Path, required=True)
    ap.add_argument("--local", type=Path, required=True)
    a = ap.parse_args()

    want = {}
    for line in a.server_sha.read_text(encoding="utf-8").splitlines():
        d, rel = line.split(None, 1)
        want[rel.strip()] = d
    files = {}
    for rel, d in want.items():
        assert not excluded(rel), rel
        b = (a.server / rel).read_bytes()
        assert sha(b) == d, rel
        files[rel] = ("server", b)
    for p in sorted(a.local.rglob("*")):
        rel = p.relative_to(a.local).as_posix()
        if p.is_file() and rel not in files and not excluded(rel):
            files[rel] = ("local", p.read_bytes())

    if OUT.exists():
        shutil.rmtree(OUT)
    manifest, changes = [], ["path\tsource\tchange\tsha256_original\tsha256_exported"]
    total = 0
    for rel, (src, raw) in sorted(files.items()):
        b, notes = raw, []
        name = rel.rsplit("/", 1)[-1]
        if name.endswith(".jsonl") and ("think" in name or name.startswith("selT")):
            b, dropped = strip_long(b)
            if dropped:
                notes.append("removed long text fields: " + ",".join(dropped))
        b, changed = scrub(b)
        if changed:
            notes.append("absolute paths replaced by placeholders")
        hit = FORBIDDEN.search(b.decode("latin-1"))
        assert hit is None, (rel, hit.group(0)[:3] + "...")
        dest = OUT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if len(b) > GZ_LIMIT:
            buf = io.BytesIO()
            with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as g:
                g.write(b)
            (dest.parent / (name + ".gz")).write_bytes(buf.getvalue())
            total += len(buf.getvalue())
            notes.append("gzip")
        else:
            dest.write_bytes(b)
            total += len(b)
        manifest.append(f"{sha(b)}  {rel}")
        if notes or src == "local":
            changes.append(f"{rel}\t{src}\t{'; '.join(notes) or '-'}\t{sha(raw)}\t{sha(b)}")
    (HERE / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    (HERE / "CHANGES.tsv").write_text("\n".join(changes) + "\n", encoding="utf-8")
    print(f"{len(files)} files ({sum(1 for s, _ in files.values() if s == 'local')} local only), "
          f"{total / 2**20:.1f} MB written, {len(changes) - 1} changed or local-only")


if __name__ == "__main__":
    main()
