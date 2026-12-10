"""Assign one ionic region to each mesh node, including passive regions."""

import torch


def nodal_regions(cells, tags, region_tags, n_nodes=None):
    """Return node owners using ordered, last-region-wins tissue tags.

    ``cells`` contains node indices and ``tags`` contains one tissue tag per
    cell. Every node incident to a matching cell belongs to that region; later
    regions overwrite earlier regions at shared nodes. Include a passive
    region last when passive tissue must win at myocardial interfaces.

    The result contains list indices into ``region_tags``, with -1 for nodes
    not covered by any region. ``n_nodes`` preserves isolated mesh nodes.

    """
    if cells.ndim != 2 or tags.ndim != 1 or len(cells) != len(tags):
        raise ValueError("cells must be a matrix with one tag per cell")
    if cells.dtype not in (torch.int32, torch.int64):
        raise ValueError("cell node indices must be integers")
    if tags.device != cells.device:
        raise ValueError("cells and tags must be on the same device")
    inferred = int(cells.max()) + 1 if cells.numel() else 0
    n_nodes = inferred if n_nodes is None else int(n_nodes)
    if n_nodes < inferred or n_nodes < 0 or (cells.numel() and bool((cells < 0).any())):
        raise ValueError("cell node indices must lie inside n_nodes")
    owner = torch.full((n_nodes,), -1, device=cells.device, dtype=torch.long)
    for region, ids in enumerate(region_tags):
        selected = torch.isin(tags, torch.as_tensor(ids, device=tags.device, dtype=tags.dtype))
        owner[cells[selected].reshape(-1).long()] = region
    return owner
