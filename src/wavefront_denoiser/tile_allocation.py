"""Deterministic, area-aware allocation for a frozen still-image tile plan."""

import numpy as np


def allocate_tiles(logits, *, tile_width=16, tile_height=16, pilot_spp=1, average_spp=4, max_spp=63):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("Expected finite nonempty HxW logits")
    if any(type(v) is not int for v in (tile_width,tile_height,pilot_spp,average_spp,max_spp)) or \
            min(tile_width,tile_height) < 1 or not 1 <= pilot_spp < average_spp <= max_spp <= 63:
        raise ValueError("Require positive tiles and 1 <= pilot < average <= max <= 63")
    height,width = logits.shape
    # Mean of exp(logit), rather than exp(mean(logit)), preserves pooled
    # probability mass. Tile area enters the global normalization separately.
    weights = np.exp(np.maximum(logits-logits.max(),-700))
    tiles = [(x,y,min(tile_width,width-x),min(tile_height,height-y))
             for y in range(0,height,tile_height) for x in range(0,width,tile_width)]
    areas = np.array([w*h for x,y,w,h in tiles],dtype=np.int64)
    scores = np.array([weights[y:y+h,x:x+w].mean() for x,y,w,h in tiles])
    target = width*height*average_spp
    capacity = max_spp-pilot_spp
    extra_budget = target-width*height*pilot_spp
    if average_spp == max_spp:
        expected = np.full(len(tiles),max_spp,dtype=np.float64)
    else:
        lo,hi = 0.,1.
        def used(scale):
            return np.dot(areas,np.minimum(capacity,scale*scores))
        while used(hi) < extra_budget:
            hi *= 2
        for _ in range(128):
            mid=(lo+hi)/2
            if used(mid) < extra_budget: lo=mid
            else: hi=mid
        expected=pilot_spp+np.minimum(capacity,hi*scores)
    counts=np.floor(expected+1e-10).astype(np.int64).clip(pilot_spp,max_spp)
    # A tile increment costs its area, including clipped edge tiles. Never
    # overspend; record the actual budget when tile granularity prevents equality.
    remaining=target-int(np.dot(areas,counts))
    for index in np.argsort(-(expected-counts),kind="stable"):
        if counts[index] < max_spp and areas[index] <= remaining:
            counts[index] += 1
            remaining -= int(areas[index])
    if remaining < 0 or remaining >= int(areas.max()):
        raise RuntimeError("Tile allocation budget rounding failed")
    return {"tile_counts":counts.tolist(), "requested_paths":target,
            "actual_paths":int(np.dot(areas,counts)), "rounding_shortfall":remaining}


def count_image(plan):
    result=np.empty((plan["height"],plan["width"]),dtype=np.uint32)
    ordinal=0
    for y in range(0,plan["height"],plan["tile_height"]):
        for x in range(0,plan["width"],plan["tile_width"]):
            result[y:y+plan["tile_height"],x:x+plan["tile_width"]]=plan["tile_counts"][ordinal]
            ordinal+=1
    return result
