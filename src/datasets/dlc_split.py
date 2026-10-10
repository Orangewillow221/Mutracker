"""DLC 50/50 split metadata and TestAnchorDataset builder for unified LoFTR eval."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.datasets.testdataset import TestAnchorDataset


@dataclass
class DlcSplitInfo:
    segment: str
    dlc_test_frames_path: Path
    sparse_test_indices: List[int]
    sparse_test_names: Dict[int, str]
    id_mode: str


def _infer_id_mode(jpg_stems: List[int]) -> str:
    if len(jpg_stems) >= 2 and jpg_stems[1] - jpg_stems[0] == 50:
        return "raw_step50"
    return "sparse_index"


def parse_dlc_split_meta(test_dir: Path) -> DlcSplitInfo:
    meta_path = test_dir / "dlc_split_meta.txt"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}; use *_test_832_like_dlc dataset.")

    segment = ""
    dlc_test_frames_path = None
    sparse_test_indices: List[int] = []
    id_mode_from_meta: Optional[str] = None

    for line in meta_path.read_text().splitlines():
        line = line.strip()
        if line.startswith("segment"):
            segment = line.split("=", 1)[1].strip()
        elif line.startswith("dlc_test_frames"):
            dlc_test_frames_path = Path(line.split("=", 1)[1].strip())
        elif line.startswith("sparse_test_indices"):
            sparse_test_indices = list(ast.literal_eval(line.split("=", 1)[1].strip()))
        elif line.startswith("id_mode"):
            id_mode_from_meta = line.split("=", 1)[1].strip()

    if dlc_test_frames_path is None or not dlc_test_frames_path.is_file():
        raise FileNotFoundError(f"dlc_test_frames not found in {meta_path}")

    sparse_test_names: Dict[int, str] = {}
    with open(dlc_test_frames_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx_s, name = line.split(",", 1)
            sparse_test_names[int(idx_s)] = name.strip()

    jpg_stems = sorted(int(p.stem) for p in test_dir.glob("*.jpg"))
    id_mode = id_mode_from_meta or _infer_id_mode(jpg_stems)
    if set(sparse_test_indices) != set(sparse_test_names):
        sparse_test_indices = sorted(sparse_test_names)

    return DlcSplitInfo(
        segment=segment,
        dlc_test_frames_path=dlc_test_frames_path,
        sparse_test_indices=sorted(sparse_test_indices),
        sparse_test_names=sparse_test_names,
        id_mode=id_mode,
    )


def build_test_anchor_dataset(
    data_root: str,
    target_size: Tuple[int, int] = (832, 832),
    anchor_sparse: Optional[int] = None,
) -> Tuple[TestAnchorDataset, DlcSplitInfo]:
    """Build anchor eval dataset: img0=anchor test frame, img1=each test frame."""
    test_dir = Path(data_root).resolve()
    split = parse_dlc_split_meta(test_dir)
    ds = TestAnchorDataset(
        data_dir=str(test_dir),
        test_sparse_indices=split.sparse_test_indices,
        id_mode=split.id_mode,
        target_size=target_size,
        anchor_sparse=anchor_sparse,
    )
    return ds, split
