"""Load the pinned replay inputs. Keep ground truth and recorded scores away from policies."""

from ._runtime import DATA, DATASETS, ENCODER, MODEL, PROMPT, ROOT, VENDOR, limit_threads

import hashlib
import json
import numpy as np
import pandas as pd
import yaml
from semviews.oracle import HelperScores, TapeOracle, load_tape
from semviews.relate import predicate_text


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class FrozenEmbedder:
    """Implements the operator's embed() API for the registered predicates only."""

    def __init__(self, texts, embeddings):
        self.vectors = {predicate_text(text): embeddings[p] for p, text in texts.items()}

    def embed(self, texts):
        return np.stack([self.vectors[text] for text in texts])


class ReplayInputs:
    def __init__(self, dataset: str):
        if dataset not in DATASETS:
            raise ValueError(f"unknown dataset {dataset!r}")
        limit_threads()
        self.dataset = dataset
        base = DATA / dataset
        manifest = ROOT / "planning/engine.sha256"
        meta = json.loads((base / "features.json").read_text())
        if meta["encoder"] != ENCODER or meta["source_manifest"] != _digest(manifest):
            raise ValueError("stale inputs, run python -m study.setup --verify")
        for line in (ROOT / "planning/upstream.sha256").read_text().splitlines():
            sha, path = line.split(maxsplit=1)
            if _digest(VENDOR / path) != sha:
                raise ValueError(f"source checksum mismatch: {path}")

        rows = pd.read_parquet(VENDOR / f"data/datasets/{dataset}.parquet",
                               columns=["row_id"], use_threads=False)
        self.row_ids = rows.row_id.to_numpy()
        pool = yaml.safe_load((VENDOR / f"configs/predicates/{dataset}.yaml").read_text())
        self.texts = {f"{dataset}/{p['id']}": p["langex"] for p in pool["predicates"]}
        self.pids = list(self.texts)
        if (meta["pids"] != self.pids or meta["texts"] != self.texts
                or hashlib.sha256("\n".join(self.row_ids).encode()).hexdigest() != meta["row_ids_sha256"]):
            raise ValueError("predicate or row identity mismatch")

        def frozen(name, shape):
            path = base / f"{name}.npy"
            if _digest(path) != meta["sha256"][name]:
                raise ValueError(f"corrupt {path}")
            x = np.load(path, mmap_mode="r", allow_pickle=False)
            if x.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"invalid {name}")
            return x

        vectors = frozen("predicates", (len(self.pids), 384))
        self.embeddings = dict(zip(self.pids, vectors, strict=True))
        self.embedder = FrozenEmbedder(self.texts, self.embeddings)
        self.row_features = frozen("pca", (len(self.row_ids), 32))
        self.oracle = TapeOracle(self._load(MODEL), MODEL, row_ids=self.row_ids)
        self.helper = HelperScores(self._load("helper"), self.row_ids)

    def _load(self, model):
        t = load_tape(self.dataset, model, consolidated_only=True)
        if (len(t) != len(self.row_ids) * len(self.pids)
                or set(t.row_id) != set(self.row_ids) or set(t.predicate_id) != set(self.pids)
                or t.duplicated(["predicate_id", "row_id"]).any()
                or not t.model.eq(model).all() or not t.prompt_version.eq(PROMPT).all()
                or not t.label.isin((0, 1)).all() or t[["tokens_in", "tokens_out"]].isna().any().any()
                or (model == "helper" and not t.score.between(0, 1).all())):
            raise ValueError(f"invalid or incomplete {self.dataset} {model} tape")
        return t
