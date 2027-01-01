"""Cloud Bundle Packager for Colab (`colab_a100_40gb` / `colab_l4_24gb`) & Kaggle (`kaggle_t4x2_30gb`).

100% Pure CPU (`CUDA_VISIBLE_DEVICES=""`). Packages ONLY lightweight source/config/graph files
(< 5 MB compressed: `systems_paper/src`, `systems_paper/configs`, `systems_paper/benchmarks`,
frozen `CertiCourt` Python source + sport grammars, and `demo_data/graphs/v*.json`) plus:
  - Private Kaggle `dataset-metadata.json` (`isPrivate: true`)
  - Private Kaggle `kernel-metadata.json` (`is_private: "true"`, `machine_shape: "NvidiaTeslaT4"` = T4x2)
  - Self-bootstrapping `kaggle_m3_entry.py` rendered from `kaggle_m3_template.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
from pathlib import Path
from typing import Optional, Sequence

os.environ["CUDA_VISIBLE_DEVICES"] = ""

BENCH_DIR = Path(__file__).resolve().parent
SYS_PAPER_DIR = BENCH_DIR.parent
REPO_ROOT = SYS_PAPER_DIR.parent
FROZEN_CERTICOURT_ROOT = Path(os.environ.get("CERTICOURT_ROOT", str(REPO_ROOT / "frozen_certicourt")))
TEMPLATE_PATH = BENCH_DIR / "kaggle_m3_template.py"


def render_kaggle_entry_script(
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    max_episodes: Optional[int] = None,
    max_shard_episodes: Optional[int] = None,
    temperatures: str = "0.0,0.35",
    max_wall_minutes: int = 420,
) -> str:
    s = TEMPLATE_PATH.read_text(encoding="utf-8")
    s = s.replace("__SHARD_INDEX__", str(int(shard_index)))
    s = s.replace("__NUM_SHARDS__", str(int(num_shards)))
    s = s.replace("__MAX_EPISODES__", "None" if max_episodes is None else str(int(max_episodes)))
    s = s.replace("__MAX_SHARD_EPISODES__", "None" if max_shard_episodes is None else str(int(max_shard_episodes)))
    s = s.replace("__TEMPERATURES__", str(temperatures))
    s = s.replace("__MAX_WALL_MINUTES__", str(min(450, int(max_wall_minutes))))
    return s


def build_cloud_bundle(
    output_dir: str | Path,
    *,
    kaggle_username: str = "your-kaggle-username",
    dataset_slug: str = "epistemic-commit-m3-bundle",
    kernel_slug: str = "epistemic-commit-m3-t4x2-runner",
    shard_index: int = 0,
    num_shards: int = 1,
    max_episodes: Optional[int] = None,
    max_shard_episodes: Optional[int] = None,
    temperatures: str = "0.0,0.35",
    max_wall_minutes: int = 420,
    kernel_sources: Optional[Sequence[str]] = None,
) -> dict[str, str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset_dir = out / "dataset_pkg"
    kernel_dir = out / "kernel_pkg"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)

    tar_path = dataset_dir / "epistemic_commit_m3_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for sub in ("src", "configs", "benchmarks"):
            base = SYS_PAPER_DIR / sub
            for fp in sorted(base.rglob("*")):
                if (
                    fp.is_file()
                    and "__pycache__" not in fp.parts
                    and not fp.name.endswith(".pyc")
                    and fp.name != "kaggle_m3_template.py"
                ):
                    arcname = f"epistemic_bundle/systems_paper/{fp.relative_to(SYS_PAPER_DIR)}"
                    tf.add(fp, arcname=arcname)
        graphs_dir = REPO_ROOT / "demo_data" / "graphs"
        for gp in sorted(graphs_dir.glob("v*.json")):
            tf.add(gp, arcname=f"epistemic_bundle/demo_data/graphs/{gp.name}")
        if FROZEN_CERTICOURT_ROOT.is_dir():
            for sub in ("src/certicourt", "configs/sports"):
                cbase = FROZEN_CERTICOURT_ROOT / sub
                if cbase.is_dir():
                    for fp in sorted(cbase.rglob("*")):
                        if fp.is_file() and "__pycache__" not in fp.parts and not fp.name.endswith(".pyc"):
                            tf.add(
                                fp,
                                arcname=f"epistemic_bundle/frozen_certicourt/{fp.relative_to(FROZEN_CERTICOURT_ROOT)}",
                            )

    compat_tar = out / "epistemic_commit_m3_bundle.tar.gz"
    if compat_tar != tar_path:
        shutil.copy2(tar_path, compat_tar)

    dataset_meta = {
        "title": "EpistemicCommit M3 Multimodal Benchmark Bundle",
        "id": f"{kaggle_username}/{dataset_slug}",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    ds_meta_path = dataset_dir / "dataset-metadata.json"
    ds_meta_path.write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")

    kernel_meta = {
        "id": f"{kaggle_username}/{kernel_slug}",
        "title": kernel_slug.replace("-", " ").title(),
        "code_file": "kaggle_m3_entry.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{kaggle_username}/{dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": list(kernel_sources or []),
        "model_sources": [],
    }
    kn_meta_path = kernel_dir / "kernel-metadata.json"
    kn_meta_path.write_text(json.dumps(kernel_meta, indent=2), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(kernel_meta, indent=2), encoding="utf-8")

    entry_code = render_kaggle_entry_script(
        shard_index=shard_index,
        num_shards=num_shards,
        max_episodes=max_episodes,
        max_shard_episodes=max_shard_episodes,
        temperatures=temperatures,
        max_wall_minutes=max_wall_minutes,
    )
    kaggle_entry_path = kernel_dir / "kaggle_m3_entry.py"
    kaggle_entry_path.write_text(entry_code, encoding="utf-8")
    (out / "kaggle_m3_entry.py").write_text(entry_code, encoding="utf-8")

    return {
        "bundle_tar_gz": str(compat_tar),
        "dataset_pkg_dir": str(dataset_dir),
        "kernel_pkg_dir": str(kernel_dir),
        "bundle_size_bytes": str(compat_tar.stat().st_size),
        "dataset_metadata_json": str(ds_meta_path),
        "kernel_metadata_json": str(kn_meta_path),
        "kaggle_entry_py": str(kaggle_entry_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Package lightweight private Colab/Kaggle M3 bundle (<5MB)")
    ap.add_argument("--output-dir", default=str(SYS_PAPER_DIR / "results" / "cloud_bundle"))
    ap.add_argument("--kaggle-username", default="your-kaggle-username")
    ap.add_argument("--dataset-slug", default="epistemic-commit-m3-bundle")
    ap.add_argument("--kernel-slug", default="epistemic-commit-m3-t4x2-runner")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--max-shard-episodes", type=int, default=None)
    ap.add_argument("--temperatures", default="0.0,0.35")
    ap.add_argument("--max-wall-minutes", type=int, default=420)
    ap.add_argument("--kernel-sources", default="", help="Optional comma-separated prior kernel slugs for checkpoint resume")
    args = ap.parse_args(argv)
    k_srcs = [x.strip() for x in args.kernel_sources.split(",") if x.strip()]
    info = build_cloud_bundle(
        args.output_dir,
        kaggle_username=args.kaggle_username,
        dataset_slug=args.dataset_slug,
        kernel_slug=args.kernel_slug,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        max_episodes=args.max_episodes,
        max_shard_episodes=args.max_shard_episodes,
        temperatures=args.temperatures,
        max_wall_minutes=args.max_wall_minutes,
        kernel_sources=k_srcs,
    )
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
