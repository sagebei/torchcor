"""Small-tensor algebra for the element kernels: exact in eager mode, fusible when compiled.

``torch.compile`` cannot fuse ``torch.einsum`` or ``torch.linalg`` calls, so
under compilation these functions use broadcast products and sums, and 3x3
cofactor inverses and determinants, instead.  In eager mode they call the
``torch`` functions directly.
"""

import torch

__all__ = ["einsum", "det", "inv_ex"]


def einsum(equation: str, *operands: torch.Tensor) -> torch.Tensor:
    """``torch.einsum``; under ``torch.compile``, an equivalent broadcast product and sum."""
    if torch.compiler.is_compiling():
        return _broadcast_einsum(equation, *operands)
    return torch.einsum(equation, *operands)


def det(A: torch.Tensor) -> torch.Tensor:
    """``torch.linalg.det``; under ``torch.compile``, the 3x3 cofactor expansion."""
    if torch.compiler.is_compiling() and A.shape[-2:] == (3, 3):
        return _det3(A)
    return torch.linalg.det(A)


def inv_ex(A: torch.Tensor):
    """``torch.linalg.inv_ex``; under ``torch.compile``, the 3x3 adjugate over the determinant."""
    if torch.compiler.is_compiling() and A.shape[-2:] == (3, 3):
        info = torch.zeros(A.shape[:-2], dtype=torch.int32, device=A.device)
        return _adjugate3(A) / _det3(A)[..., None, None], info
    return torch.linalg.inv_ex(A)


def _det3(A):
    return (A[..., 0, 0] * (A[..., 1, 1] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 1])
            - A[..., 0, 1] * (A[..., 1, 0] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 0])
            + A[..., 0, 2] * (A[..., 1, 0] * A[..., 2, 1] - A[..., 1, 1] * A[..., 2, 0]))


def _adjugate3(A):
    a, b, c = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    d, e, f = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    g, h, i = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    return torch.stack([torch.stack([e * i - f * h, c * h - b * i, b * f - c * e], dim=-1),
                        torch.stack([f * g - d * i, a * i - c * g, c * d - a * f], dim=-1),
                        torch.stack([d * h - e * g, b * g - a * h, a * e - b * d], dim=-1)],
                       dim=-2)


def _broadcast_einsum(equation, *operands):
    """einsum as one broadcast product and sum per pair of operands.

    Three or more operands are contracted pairwise, left to right, keeping
    only the indices still needed.
    """
    if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
        operands = tuple(operands[0])
    inputs, output = equation.replace(" ", "").split("->")
    specs = inputs.split(",")
    if len(specs) > 2:
        first, second, rest = specs[0], specs[1], specs[2:]
        later = "".join(rest) + output
        kept = []
        for index in (first + second).replace("...", ""):
            if index in later and index not in kept:
                kept.append(index)
        middle = ("..." if "..." in first or "..." in second else "") + "".join(kept)
        partial = _broadcast_einsum(f"{first},{second}->{middle}", operands[0], operands[1])
        return _broadcast_einsum(",".join([middle] + rest) + "->" + output,
                                 partial, *operands[2:])
    ellipsis_dims = 0
    for spec, operand in zip(specs, operands):
        if "..." in spec:
            ellipsis_dims = max(ellipsis_dims, operand.dim() - len(spec.replace("...", "")))
    ellipsis = [f"#{i}" for i in range(ellipsis_dims)]

    def names(spec, ndim=None):
        if "..." not in spec:
            return list(spec)
        before, after = spec.split("...")
        own = (ndim - len(before) - len(after)) if ndim is not None else ellipsis_dims
        return list(before) + ellipsis[ellipsis_dims - own:] + list(after)

    letters = []
    for spec in specs + [output]:
        for index in spec.replace("...", ""):
            if index not in letters:
                letters.append(index)
    order = ellipsis + letters
    product = None
    for spec, operand in zip(specs, operands):
        own = names(spec, operand.dim())
        permutation = sorted(range(len(own)), key=lambda i: order.index(own[i]))
        aligned = operand.permute(permutation)
        present = [own[i] for i in permutation]
        sizes = iter(aligned.shape)
        aligned = aligned.reshape([next(sizes) if name in present else 1 for name in order])
        product = aligned if product is None else product * aligned
    kept = names(output)
    summed = [i for i, name in enumerate(order) if name not in kept]
    if summed:
        product = product.sum(dim=summed)
    remaining = [name for name in order if name in kept]
    return product.permute([remaining.index(name) for name in kept])
