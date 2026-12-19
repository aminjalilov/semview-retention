"""Fetch verified public replay inputs and prepare the CPU MiniLM features."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .evaluation import PIN, RUNTIME
from .evaluation.manifest import confined, feature_identity, offline_environment, pinned_files, sha
from budgeted._runtime import DATA, DATASETS, ENCODER, MINILM, VENDOR, limit_threads
from budgeted.benchmark import launcher_lock


PLANNING = RUNTIME / "planning"
UPSTREAM_URL = f"https://raw.githubusercontent.com/semviews/lotus-semviews/{PIN}"
MODEL_URL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{ENCODER}"


def download(root, pin, url, name):
    target = confined(root / name, root)
    if target.exists():
        if sha(target) != pin:
            raise ValueError(f"checksum mismatch: {target}; move the file aside and rerun setup")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".download-") as temp:
        pending = Path(temp) / target.name
        subprocess.run([
            "curl", "-q", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
            "--proto-redir", "=https", "--retry", "2", "--connect-timeout", "15", "--max-time", "180",
            "--output", str(pending), f"{url}/{name}",
        ], check=True)
        if sha(pending) != pin:
            raise ValueError(f"download checksum mismatch: {name}")
        pending.replace(target)


def fetch_inputs():
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = []
        for root, manifest, url in ((VENDOR, "upstream.sha256", UPSTREAM_URL),
                                    (MINILM, "minilm.sha256", MODEL_URL)):
            for line in (PLANNING / manifest).read_text().splitlines():
                pin, name = line.split()
                pending.append(workers.submit(download, root, pin, url, name))
        for task in pending:
            task.result()


def prepare_features(dataset, target):
    import numpy as np
    from semviews.workloads import runner
    from semviews.relate import Embedder

    # Bench supplies the same normalization, row order and PCA as the frozen replay.
    encoder = Embedder(model=str(MINILM))
    with patch.object(runner, "Embedder", return_value=encoder):
        bench = runner.Bench(dataset)
    if len(bench.preds) != 40 or bench.helper0 is None or len(bench.rows) != 5000:
        raise ValueError("incomplete source tapes")
    bench._row_emb = encoder.embed(bench.rows.text.tolist())
    arrays = {"predicates": np.stack([bench.pred_emb[p] for p in bench.preds]),
              "rows": bench.row_emb, "pca": bench.row_pca}
    metadata = {
        "encoder": ENCODER, "pids": bench.preds, "texts": bench.texts,
        "row_ids_sha256": hashlib.sha256("\n".join(bench.row_ids).encode()).hexdigest(),
        "source_manifest": sha(PLANNING / "engine.sha256"),
        "sha256": {},
    }
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise ValueError(f"nonfinite feature array: {name}")
        path = target / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        metadata["sha256"][name] = sha(path)
    (target / "features.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check prepared inputs without downloading")
    args = parser.parse_args()
    offline_environment()
    if not args.verify:
        data = confined(DATA)
        data.mkdir(parents=True, exist_ok=True)
        confined(data / ".launcher.lock")
        with launcher_lock(data):
            fetch_inputs()
            missing = [target for dataset in DATASETS if not (target := confined(DATA / dataset)).exists()]
            if missing:
                import torch

                limit_threads()
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
                for target in missing:
                    print(f"Preparing {target.name} embeddings and PCA on CPU …", flush=True)
                    with TemporaryDirectory(dir=data, prefix=".features-") as temp:
                        Path(temp, "dataset").mkdir()
                        prepare_features(target.name, Path(temp, "dataset"))
                        Path(temp, "dataset").rename(target)
    pinned_files(VENDOR, PLANNING / "upstream.sha256")
    pinned_files(MINILM, PLANNING / "minilm.sha256")
    from budgeted.inputs import ReplayInputs

    for dataset in DATASETS:
        features = feature_identity(dataset)
        inputs = ReplayInputs(dataset)
        status = "matches the recorded features" if features["matches_recorded"] else "locally regenerated feature hashes differ from the record"
        print(f"{dataset}: verified {len(inputs.row_ids)} rows and {len(inputs.pids)} predicates, {status}.")


if __name__ == "__main__":
    main()
