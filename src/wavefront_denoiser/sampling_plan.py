"""Tile and pixel allocation strategies sharing one immutable count-map contract.

Work tiles batch renderer tasks independently of pixel allocation granularity.
The binary count map is hashed by its JSON manifest and verified on every node.
"""

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np

from .onnx_export import sha256
from .tile_allocation import allocate_tiles, count_image


@dataclass(frozen=True)
class SamplingPlan:
    mode: str
    counts: np.ndarray
    requested_paths: int

    def __post_init__(self):
        values=np.asarray(self.counts)
        if self.mode not in ("tile","pixel") or values.ndim != 2 or not values.size:
            raise ValueError("Expected a tile or pixel count map")
        if values.dtype.kind not in "ui" or values.min() < 1 or values.max() > 63:
            raise ValueError("Expected integer sample counts in [1,63]")
        counts=np.array(values,dtype=np.uint32,copy=True)
        if int(counts.sum()) > self.requested_paths:
            raise ValueError("Invalid sample budget")
        counts.setflags(write=False)
        object.__setattr__(self,"counts",counts)

    @property
    def actual_paths(self):
        return int(self.counts.sum())

    def write_counts(self,path):
        path=Path(path)
        height,width=self.counts.shape
        temporary=path.with_suffix(path.suffix+".tmp")
        temporary.write_bytes(struct.pack("<8sII",b"PTSAMP2\0",width,height)+self.counts.astype("<u4").tobytes())
        temporary.replace(path)
        return {"counts_file":path.name,"counts_sha256":sha256(path),
                "actual_paths":self.actual_paths,"requested_paths":self.requested_paths,
                "rounding_shortfall":self.requested_paths-self.actual_paths}


def allocate_sampling_plan(logits,*,mode="tile",tile_width=16,tile_height=16,
                           pilot_spp=1,average_spp=4,max_spp=63):
    if mode == "tile":
        allocation=allocate_tiles(logits,tile_width=tile_width,tile_height=tile_height,
            pilot_spp=pilot_spp,average_spp=average_spp,max_spp=max_spp)
        height,width=np.shape(logits)
        counts=count_image(dict(allocation,width=width,height=height,
            tile_width=tile_width,tile_height=tile_height))
        return SamplingPlan(mode,counts,allocation["requested_paths"])
    if mode != "pixel": raise ValueError("Unknown sampling mode")
    logits=np.asarray(logits,dtype=np.float64)
    if logits.ndim != 2 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("Expected finite nonempty HxW logits")
    if any(type(v) is not int for v in (tile_width,tile_height,pilot_spp,average_spp,max_spp)) or \
            min(tile_width,tile_height) < 1 or not 1 <= pilot_spp < average_spp <= max_spp <= 63:
        raise ValueError("Require positive tiles and 1 <= pilot < average <= max <= 63")
    target=logits.size*average_spp
    if average_spp == max_spp:
        return SamplingPlan(mode,np.full(logits.shape,max_spp,dtype=np.uint32),target)
    weights=np.exp(np.maximum(logits-logits.max(),-700)).ravel()
    capacity=max_spp-pilot_spp
    budget=logits.size*(average_spp-pilot_spp)
    lo,hi=0.,1.
    def used(scale): return np.minimum(capacity,scale*weights).sum()
    while used(hi) < budget: hi*=2
    for _ in range(80):
        mid=(lo+hi)/2
        if used(mid) < budget: lo=mid
        else: hi=mid
    expected=pilot_spp+np.minimum(capacity,hi*weights)
    counts=np.floor(expected).astype(np.uint32)
    remaining=target-int(counts.sum())
    # Largest remainder with stable pixel-order ties. Every increment costs one
    # path, so pixel allocation meets the total budget exactly, including pilot.
    order=np.argsort(-(expected-counts),kind="stable")
    eligible=order[counts[order] < max_spp]
    if not 0 <= remaining <= len(eligible): raise RuntimeError("Pixel budget rounding failed")
    counts[eligible[:remaining]]+=1
    return SamplingPlan(mode,counts.reshape(logits.shape),target)


def read_count_map(plan,path):
    """Read both legacy tile plans and current shared-plan sidecars."""
    if plan["version"] == 1: return count_image(plan)
    source=Path(path).parent/plan["counts_file"]
    if sha256(source) != plan["counts_sha256"]: raise ValueError("Frozen sample counts changed")
    data=source.read_bytes()
    width,height=plan["width"],plan["height"]
    if len(data) != 16+4*width*height or struct.unpack("<8sII",data[:16]) != (b"PTSAMP2\0",width,height):
        raise ValueError("Invalid sample-count map")
    counts=np.frombuffer(data,dtype="<u4",offset=16).reshape(height,width).copy()
    if counts.min() < max(1,plan["pilot_spp"]) or counts.max() > plan["max_spp"] or int(counts.sum()) != plan["actual_paths"]:
        raise ValueError("Invalid sample-count budget")
    return counts
