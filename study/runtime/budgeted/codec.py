"""Lossless storage for a SemViews payload. Two label bits and two provenance bits per row."""

from dataclasses import dataclass

from . import _runtime  # select the pinned upstream checkout
import numpy as np
from semviews.catalog import DERIVED, NONE, UNKNOWN, View


@dataclass(frozen=True, slots=True)
class PackedView:
    predicate_id: str
    text: str
    model: str
    meta: dict
    n_rows: int
    payload: bytes

    def unpack(self) -> View:
        src = np.frombuffer(self.payload, dtype=np.uint8)
        codes = np.empty(self.n_rows, dtype=np.int8)
        codes[::2] = src & 15
        codes[1::2] = src[:self.n_rows // 2] >> 4
        return View(self.predicate_id, self.text, self.model, (codes & 3) - 1,
                    codes >> 2, self.meta.copy())


def pack(view: View) -> PackedView:
    lab, prov = view.labels, view.provenance
    if (lab.dtype != np.int8 or prov.dtype != np.int8 or lab.ndim != 1 or lab.shape != prov.shape
            or np.any((lab < UNKNOWN) | (lab > 1) | (prov < NONE) | (prov > DERIVED))):
        raise ValueError("expected equal 1-D int8 SemViews label and provenance arrays")
    codes = ((lab + 1) | (prov << 2)).astype(np.uint8)
    buf = codes[::2].copy()
    buf[:len(codes) // 2] |= codes[1::2] << 4
    return PackedView(view.predicate_id, view.text, view.model, view.meta.copy(), len(lab), buf.tobytes())


def payload_bytes(view: View | PackedView) -> int:
    if isinstance(view, PackedView):
        return len(view.payload)
    return view.labels.nbytes + view.provenance.nbytes
