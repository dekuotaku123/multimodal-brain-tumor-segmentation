"""Verify a downloaded S3 object against its (multipart) ETag and Content-Length.

S3 multipart ETag = md5( md5(part_1) || ... || md5(part_n) ) + '-n'; part size inferred from n.
  python scripts/verify_download.py data_raw/download/Task01_BrainTumour.tar <etag> <content_length>
"""
import hashlib, math, sys
from pathlib import Path

path, etag, length = sys.argv[1], sys.argv[2].strip('"'), int(sys.argv[3])
size = Path(path).stat().st_size
print("size", size, "expected", length, "OK" if size == length else "MISMATCH")
digest, _, nparts = etag.partition("-")
nparts = int(nparts or 1)
candidates = [m * 2**20 for m in range(1, 65) if math.ceil(length / (m * 2**20)) == nparts]
for part in candidates:
    md5s = []
    with open(path, "rb") as f:
        while chunk := f.read(part):
            md5s.append(hashlib.md5(chunk).digest())
    got = hashlib.md5(b"".join(md5s)).hexdigest() if nparts > 1 else md5s[0].hex()
    print(f"part size {part // 2**20} MiB -> {got}-{len(md5s)}", "MATCH" if got == digest and len(md5s) == nparts else "")
    if got == digest:
        sys.exit(0)
sys.exit(1)
