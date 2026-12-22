"""Pengelompokan duplikat: SHA-256 identik, kemiripan perceptual hash, dan nama asal Roboflow.

Tidak ada gambar yang dihapus. Hasilnya hanya kelompok + alasan, untuk ditinjau
manual dan untuk mencegah kebocoran saat split.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)

# Roboflow menamai file: <nama-asli>_<ext>.rf.<hash>.<ext>. Semua augmentasi dari satu
# gambar sumber berbagi bagian sebelum ".rf.".
_RF_PATTERN = re.compile(r"^(?P<stem>.+?)\.rf\.[0-9a-fA-F]{8,}$")


def roboflow_stem(file_name: str) -> str | None:
    stem = file_name.rsplit(".", 1)[0] if "." in file_name else file_name
    match = _RF_PATTERN.match(stem)
    return match.group("stem") if match else None


class UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra

    def groups(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = defaultdict(list)
        for item in self.parent:
            result[self.find(item)].append(item)
        return {k: sorted(v) for k, v in result.items()}


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    reason: str  # sha256 | phash | roboflow_stem | batch
    distance: int | None = None


def phash_distance(hash_a: np.ndarray, variants_b: np.ndarray) -> int:
    """Jarak Hamming minimum antara hash A dan semua varian dihedral B."""
    return int(_POPCOUNT[np.bitwise_xor(variants_b, hash_a)].sum(axis=-1).min())


def near_duplicate_pairs(
    ids: list[str],
    hashes: np.ndarray,
    variants: np.ndarray,
    threshold: int,
) -> list[Edge]:
    """Semua pasangan dengan jarak pHash <= threshold.

    hashes: (n, nbytes) uint8; variants: (n, V, nbytes) uint8. Simetris: diambil
    minimum dari dua arah karena pHash varian tidak persis komutatif.
    Kompleksitas O(n^2) tetapi tervektorisasi per baris; RAM tetap O(n).
    """
    edges: list[Edge] = []
    n = len(ids)
    for i in range(n - 1):
        rest_variants = variants[i + 1 :]
        d1 = _POPCOUNT[np.bitwise_xor(rest_variants, hashes[i])].sum(axis=-1).min(axis=-1)
        d2 = _POPCOUNT[np.bitwise_xor(hashes[i + 1 :, None, :], variants[i][None, :, :])].sum(axis=-1).min(axis=-1)
        dist = np.minimum(d1, d2)
        for offset in np.nonzero(dist <= threshold)[0]:
            j = i + 1 + int(offset)
            edges.append(Edge(ids[i], ids[j], "phash", int(dist[offset])))
    return edges


def chain_edges(keys: dict[str, str | None], reason: str) -> list[Edge]:
    """Hubungkan semua item yang berbagi kunci yang sama (mis. SHA-256)."""
    buckets: dict[str, list[str]] = defaultdict(list)
    for item, key in keys.items():
        if key:
            buckets[key].append(item)
    edges: list[Edge] = []
    for members in buckets.values():
        members = sorted(members)
        for other in members[1:]:
            edges.append(Edge(members[0], other, reason, 0 if reason == "sha256" else None))
    return edges
