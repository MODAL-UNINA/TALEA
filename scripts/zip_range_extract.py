"""Extracts only the wanted files from a remote ZIP (e.g. Zenodo, 1-2 GB) with HTTP Range requests: it does not download the whole archive.

Usage: python3 scripts/zip_range_extract.py <output_folder> [zip_URL] [filter]
  - zip_URL: default plantseg.zip of Zenodo 17719108; for PlantSeg v2 (33 sharka):
    https://zenodo.org/api/records/13958858/files/plantsegv2.zip/content
  - filter: substring of the names of the members to extract (default "plum_pox_virus"); metadata CSV/TXT files are always extracted.
Used to fetch the 11 sharka images of PlantSeg v2 missing from the project (71 MB downloaded instead of 1.7 GB).
"""
import io, os, sys, urllib.request, zipfile
UA = "SOW-RES dataset research"
URL = sys.argv[2] if len(sys.argv) > 2 else "https://zenodo.org/api/records/17719108/files/plantseg.zip/content"
OUT = sys.argv[1]

class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"]); self.url = r.geturl()
            print("size", self.size, "accept-ranges", r.headers.get("Accept-Ranges"), "url", self.url[:80], file=sys.stderr)
        self.n_req = 0; self.bytes = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]; return self.pos
    def read(self, n=-1):
        if n == -1: n = self.size - self.pos
        if n <= 0 or self.pos >= self.size: return b""
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.url, headers={"User-Agent": UA, "Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.n_req += 1; self.bytes += len(data); self.pos += len(data)
        return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

hf = HttpFile(URL)
zf = zipfile.ZipFile(io.BufferedReader(hf, buffer_size=1 << 20))
names = zf.namelist()
print("members:", len(names), file=sys.stderr)
FILTER = sys.argv[3] if len(sys.argv) > 3 else "plum_pox_virus"
want = [n for n in names if FILTER in n and n.lower().endswith((".jpg", ".jpeg", ".png"))]
meta = [n for n in names if n.lower().endswith((".csv", ".txt", ".md", ".json")) and "annotation" not in n.lower()]
print(f"images with '{FILTER}':", len(want), file=sys.stderr)
print("metadata-like files:", meta[:20], file=sys.stderr)
for n in sorted(want) + meta[:20]:
    dst = os.path.join(OUT, n)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with zf.open(n) as src, open(dst, "wb") as f:
        f.write(src.read())
    print("  ok", n, file=sys.stderr)
print(f"requests {hf.n_req}, bytes {hf.bytes/1e6:.1f} MB", file=sys.stderr)
