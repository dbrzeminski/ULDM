"""Cache fingerprints for the packaged Gaunt table."""
import hashlib
import json
from pathlib import Path

SCHEMA = "multipole-gaunt-exact-grid-v1"


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
