"""Near-duplicate detection used for the data-leakage analysis.

Two images form a *candidate pair* when either

* their 64-bit perceptual hashes differ by at most ``PHASH_MAX_DIST`` bits, or
* the cosine similarity of their ImageNet ResNet50 embeddings is at least
  ``COSINE_MIN``.

Candidates are then reviewed by hand (``decision`` = ``d`` duplicate / ``n`` not)
and confirmed pairs are merged into duplicate groups with union-find.

PyTorch is imported lazily so the review/summary helpers work without it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

logger = logging.getLogger(__name__)

PHASH_MAX_DIST = 10
COSINE_MIN = 0.90
HASH_BITS = 64
BLOCK_SIZE = 1024
PAIRS_FILE = "candidate_pairs.csv"
IMAGES_FILE = "images.csv"
GROUPS_FILE = "duplicate_groups.csv"


def load_rgb(path: str | Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


# --------------------------------------------------------------------------- #
# Candidate search (needs torch / torchvision / imagehash)
# --------------------------------------------------------------------------- #
def embed_and_hash(paths: list[Path], batch_size: int = 64, num_workers: int = 2):
    """Return L2-normalised ResNet50 embeddings and +/-1 encoded pHash bits."""
    import imagehash
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import ResNet50_Weights, resnet50
    from tqdm.auto import tqdm

    weights = ResNet50_Weights.IMAGENET1K_V2
    device = "cuda" if torch.cuda.is_available() else "cpu"

    class _Images(Dataset):
        def __init__(self, items):
            self.items = items
            self.transform = weights.transforms()

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            im = load_rgb(self.items[i])
            bits = imagehash.phash(im, hash_size=8).hash.flatten()  # 64 bits
            return self.transform(im), torch.from_numpy(bits.copy())

    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()  # 2048-d pooled embeddings
    model.eval().to(device)

    embeddings, hashes = [], []
    loader = DataLoader(_Images(paths), batch_size=batch_size, num_workers=num_workers)
    with torch.inference_mode():
        for x, h in tqdm(loader, desc="embedding"):
            embeddings.append(torch.nn.functional.normalize(model(x.to(device)), dim=1))
            hashes.append(h)
    emb = torch.cat(embeddings)
    bits = torch.cat(hashes).to(device).float() * 2 - 1  # bits as -1/+1
    return emb, bits


def candidate_pairs(emb, bits, phash_max_dist: int = PHASH_MAX_DIST,
                    cosine_min: float = COSINE_MIN) -> pd.DataFrame:
    """All index pairs ``i < j`` meeting either similarity criterion."""
    from tqdm.auto import tqdm

    rows = []
    n = emb.shape[0]
    for s in tqdm(range(0, n, BLOCK_SIZE), desc="pair search"):
        cos = emb[s:s + BLOCK_SIZE] @ emb.T
        ham = ((HASH_BITS - bits[s:s + BLOCK_SIZE] @ bits.T) / 2).round()
        hit = (ham <= phash_max_dist) | (cos >= cosine_min)
        i, j = hit.nonzero(as_tuple=True)
        keep = (i + s) < j  # each pair once, no self-pairs
        i, j = i[keep], j[keep]
        for a, b, d, c in zip((i + s).tolist(), j.tolist(),
                              ham[i, j].tolist(), cos[i, j].tolist()):
            rows.append((a, b, int(d), round(c, 4)))
    return pd.DataFrame(rows, columns=["i", "j", "hamming", "cosine"])


def label_pairs(pairs: pd.DataFrame, info: pd.DataFrame,
                phash_max_dist: int = PHASH_MAX_DIST,
                cosine_min: float = COSINE_MIN) -> pd.DataFrame:
    """Attach criterion, path/split/class of both sides and an empty decision."""
    df = pairs.copy()
    by_phash = df.hamming <= phash_max_dist
    by_cosine = df.cosine >= cosine_min
    df["criterion"] = np.select([by_phash & by_cosine, by_phash], ["both", "phash"], "cosine")
    for side, col in (("a", "i"), ("b", "j")):
        for field in ("path", "split", "class"):
            df[f"{field}_{side}"] = info[field].to_numpy()[df[col].to_numpy()]
    df = df.sort_values(["cosine", "hamming"], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, "pair_id", range(len(df)))
    df["decision"] = ""
    return df


def find_candidates(info: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Run the full candidate search for images described by ``info``.

    ``info`` needs the columns ``path``, ``split`` and ``class``. Writes
    ``images.csv``, ``candidate_pairs.csv`` and the review sheets to ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = info.reset_index(drop=True)
    info.to_csv(out_dir / IMAGES_FILE, index=False)
    logger.info("Images per split/class:\n%s", info.groupby(["split", "class"]).size())

    emb, bits = embed_and_hash([Path(p) for p in info.path])
    df = label_pairs(candidate_pairs(emb, bits), info)
    df.to_csv(out_dir / PAIRS_FILE, index=False)

    logger.info("Images: %d | candidate pairs: %d", len(info), len(df))
    logger.info("By criterion:\n%s", df.criterion.value_counts())
    logger.info("Cross-split candidate pairs: %d", int((df.split_a != df.split_b).sum()))
    logger.info("Images to remove if all pairs are confirmed: %d",
                count_removable(zip(df.path_a, df.path_b)))
    make_review_sheets(df, out_dir / "review_sheets")
    return df


def make_review_sheets(df: pd.DataFrame, out_dir: Path, per_page: int = 10) -> None:
    """Render side-by-side JPEG pages of candidate pairs for manual review."""
    from tqdm.auto import tqdm

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for start in tqdm(range(0, len(df), per_page), desc="review sheets"):
        chunk = df.iloc[start:start + per_page]
        page = Image.new("RGB", (640, 340 * len(chunk)), "white")
        draw = ImageDraw.Draw(page)
        for k, r in enumerate(chunk.itertuples()):
            y = 340 * k
            draw.text((5, y + 5), f"pair {r.pair_id} | hamming {r.hamming} | "
                      f"cosine {r.cosine:.3f} | {r.class_a} vs {r.class_b} | "
                      f"{r.split_a} vs {r.split_b}", fill="black")
            for x, p in ((5, r.path_a), (325, r.path_b)):
                im = load_rgb(p)
                im.thumbnail((310, 310))
                page.paste(im, (x, y + 25))
        page.save(out_dir / f"page_{start // per_page:05d}.jpg", quality=90)


# --------------------------------------------------------------------------- #
# Grouping and summary of the manual review (pure pandas)
# --------------------------------------------------------------------------- #
class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[ra] = rb
        return True

    def groups(self) -> list[list[str]]:
        out: dict[str, list[str]] = {}
        for x in list(self.parent):
            out.setdefault(self.find(x), []).append(x)
        return list(out.values())


def count_removable(pairs: Iterable[tuple[str, str]]) -> int:
    """Images that would be removed (one kept per group) if all pairs are duplicates."""
    uf = UnionFind()
    return sum(uf.union(a, b) for a, b in pairs)


def normalised_decisions(df: pd.DataFrame) -> pd.Series:
    return df.decision.fillna("").astype(str).str.strip().str.lower()


def summarize_review(df: pd.DataFrame, out_dir: Path) -> dict[str, int] | None:
    """Group confirmed duplicates and write ``duplicate_groups.csv``.

    Returns ``None`` (and writes nothing) while some pairs are still unreviewed.
    """
    decision = normalised_decisions(df)
    pending = int((~decision.isin(["d", "n"])).sum())
    if pending:
        logger.warning("%d of %d pairs still need 'd' or 'n' in the decision column",
                       pending, len(df))
        return None

    dup = df[decision == "d"]
    uf = UnionFind()
    for r in dup.itertuples():
        uf.union(r.path_a, r.path_b)
    groups = uf.groups()

    pd.DataFrame([(g, p) for g, members in enumerate(groups) for p in members],
                 columns=["group", "path"]).to_csv(Path(out_dir) / GROUPS_FILE, index=False)

    summary = {
        "candidate_pairs": len(df),
        "confirmed_pairs": len(dup),
        "duplicate_groups": len(groups),
        "images_in_groups": len(uf.parent),
        "redundant_images": len(uf.parent) - len(groups),
        "cross_class_pairs": int((dup.class_a != dup.class_b).sum()),
        "cross_split_pairs": int((dup.split_a != dup.split_b).sum()),
    }
    for key, value in summary.items():
        logger.info("%-20s %d", key, value)
    logger.info("Confirmed / candidates by criterion:\n%s", pd.crosstab(df.criterion, decision))
    return summary
