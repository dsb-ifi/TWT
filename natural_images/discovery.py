"""Streaming phase discovery and direct calibration auditioning."""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from histopathology.find_merge_plan import solve_optimal_merge_plan_maxmin

from .backbones import capture_blocks


@torch.no_grad()
def similarity_matrix(model, loader, device, *, tokens="patch"):
    """Mean cosine similarity between block outputs, over patch tokens or over all tokens.

    Put the model in evaluation mode on device. Each batch must have an image tensor
    as its first field. Use tokens="patch" to exclude the CLS and register tokens.
    """
    if tokens not in ("patch", "all"):
        raise ValueError("tokens must be patch or all.")
    first = model.num_prefix_tokens if tokens == "patch" else 0
    depth = len(model.blocks)
    similarity = torch.zeros((depth, depth), dtype=torch.float64)
    token_count = 0
    with capture_blocks(model, range(depth)) as outputs:
        for batch in loader:
            model.forward_features(batch[0].to(device))
            patches = torch.stack([outputs[i][:, first:] for i in range(depth)])
            patches = F.normalize(patches.float(), dim=-1).flatten(1, 2)
            similarity += torch.einsum("lnd,mnd->lm", patches, patches).cpu()
            token_count += patches.shape[1]
            outputs.clear()
    if token_count == 0:
        raise ValueError("No calibration tokens.")
    matrix = (similarity / token_count).clamp(-1, 1).numpy()
    np.fill_diagonal(matrix, 1)
    return matrix


def validate_spans(spans, depth):
    start = 0
    for left, right in spans:
        if left != start or not left <= right < depth:
            raise ValueError(f"Invalid contiguous partition: {spans}")
        start = right + 1
    if start != depth:
        raise ValueError(f"Partition covers {start} of {depth} blocks.")


def fixed_depth_plan(matrix, depth):
    """Maximise the minimum span similarity subject to exactly depth spans."""
    n = len(matrix)
    scores = np.full((depth + 1, n + 1), -np.inf)
    scores[0, n] = np.inf
    ends = np.full(scores.shape, -1, dtype=int)
    for remaining in range(1, depth + 1):
        for start in range(n - remaining + 1):
            for end in range(start, n - remaining + 1):
                score = min(matrix[start, end], scores[remaining - 1, end + 1])
                if score > scores[remaining, start]:
                    scores[remaining, start] = score
                    ends[remaining, start] = end
    spans = []
    start = 0
    for remaining in range(depth, 0, -1):
        end = int(ends[remaining, start])
        spans.append((start, end))
        start = end + 1
    return spans


def discover_plan(matrix, depth, threshold=None):
    n = len(matrix)
    if matrix.shape != (n, n) or not np.isfinite(matrix).all() or not 1 <= depth <= n:
        raise ValueError("Expected a finite square matrix and a valid target depth.")
    if threshold is not None:
        spans = solve_optimal_merge_plan_maxmin(matrix, threshold)
        if len(spans) != depth:
            raise ValueError(f"Threshold {threshold} produced depth {len(spans)}, expected {depth}.")
        return spans, threshold
    for cutoff in sorted(set(matrix[np.triu_indices(n)]), reverse=True):
        spans = solve_optimal_merge_plan_maxmin(matrix, cutoff)
        if len(spans) == depth:
            return spans, float(cutoff)
        if len(spans) < depth:
            break
    return fixed_depth_plan(matrix, depth), None


@torch.no_grad()
def audition(model, spans, loader, device):
    """Pick, for each span, the teacher layer that best maps the span's input to its output.

    Put the teacher in evaluation mode on device. Each batch must have an image tensor
    as its first field. Use a loader that can be iterated once per multi-block span.
    Each candidate receives the teacher's span inputs, including any rotary embeddings.
    """
    winners = []
    results = []
    for start, end in spans:
        if start == end:
            winners.append(copy.deepcopy(model.blocks[start]).cpu())
            results.append({"span": [start, end], "winner": str(start), "mse": {str(start): 0.0}})
            continue
        blocks = list(model.blocks)[start:end + 1]
        candidates = {str(i): block for i, block in enumerate(blocks, start)}
        error = dict.fromkeys(candidates, 0.0)
        count = 0
        with capture_blocks(model, [start], inputs=True) as inputs:
            with capture_blocks(model, [end]) as outputs:
                for batch in loader:
                    model.forward_features(batch[0].to(device))
                    args, kwargs = inputs.pop(start)
                    target = outputs.pop(end).float()
                    for name, block in candidates.items():
                        difference = block(*args, **kwargs).float() - target
                        error[name] += difference.square().sum().item()
                    count += target.numel()
        if not count:
            raise ValueError("The audition calibration set is empty.")
        scores = {name: total / count for name, total in error.items()}
        if not all(np.isfinite(list(scores.values()))):
            raise FloatingPointError(f"Non-finite audition score for span {[start, end]}.")
        winner = min(scores, key=scores.__getitem__)
        winners.append(copy.deepcopy(candidates[winner]).cpu())
        results.append({"span": [start, end], "winner": winner, "mse": scores})
    return nn.Sequential(*winners), results
