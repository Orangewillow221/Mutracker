"""SAM3 checkpoint path resolution -- the single source of truth for the whole project.

Both the GUI (tap_web) and the CLI pipeline (tap) resolve the SAM3 checkpoint through
this module, guaranteeing they use the same file with the same priority order:

    1. project_ckpt   -- segmentation.sam3_ckpt from project settings (the caller resolves it to an absolute path first)
    2. env vars SAM3_CHECKPOINT (the CLI subprocess channel) / TAP_SAM3_CKPT (legacy alias, kept for compatibility)
    3. <repo>/checkpoints/sam3.pt
    4. ~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt

Returns (path, existed): path is the finally selected path; existed tells whether that
file really exists. The caller is responsible for raising an error when existed=False:
  - the GUI prompts the user to fix the path on the project settings page (it never
    silently swaps in another checkpoint);
  - the CLI falls back to downloading from HuggingFace via sam3.model_builder.

Pure standard library implementation, no torch / sam3 dependency, so it can be imported
directly in a GPU-less web environment (mutracker_web).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

# segmentation/sam3_kit/checkpoint_resolver.py -> go up two levels to the repo root
_REPO = Path(__file__).resolve().parents[2]


def default_ckpt_path(repo: Optional[Path] = None) -> Path:
    """Default checkpoint location inside the repo: <repo>/checkpoints/sam3.pt."""
    root = Path(repo) if repo else _REPO
    return root / "checkpoints" / "sam3.pt"


def modelscope_cache_path() -> Path:
    """Cache location of the sam3 checkpoint downloaded by modelscope (matches the CLI's historical behavior)."""
    return (Path.home() / ".cache" / "modelscope" / "hub" / "models"
            / "facebook" / "sam3" / "sam3.pt")


def resolve_sam3_ckpt(project_ckpt: Optional[str] = None,
                      repo: Optional[Path] = None) -> Tuple[Path, bool]:
    """Resolve the SAM3 checkpoint path using the unified priority order.

    Args:
        project_ckpt: checkpoint path from project settings. Callers should first convert
                      it to an absolute path with their own resolve rules (relative to the
                      repo root / the directory holding project.yaml) before passing it in;
                      None means "skip the project level" and go straight to the env var /
                      default fallback chain.
        repo: repo root, used to derive the default <repo>/checkpoints/sam3.pt; None means
              the repo containing this module.

    Returns:
        (path, existed): the selected path, and whether that file really exists.
        If none of the candidates exists, the highest-priority candidate (project_ckpt or
        the default path) is returned with existed=False and the caller reports the error.
    """
    # When a project-level path is given: only that one counts, and a missing file does not
    # fall back -- the caller reports the error, so we never silently swap in another
    # checkpoint and make GUI auto-discovery and "run segmentation" use different files.
    if project_ckpt:
        p = Path(project_ckpt).expanduser()
        return p, p.is_file()

    # No project-level path: fall back through env var -> repo default -> modelscope cache
    candidates = []
    for envk in ("SAM3_CHECKPOINT", "TAP_SAM3_CKPT"):
        v = os.environ.get(envk)
        if v:
            candidates.append(Path(v).expanduser())
    candidates.append(default_ckpt_path(repo))
    candidates.append(modelscope_cache_path())

    for c in candidates:
        if c.is_file():
            return c, True
    return candidates[0], False
