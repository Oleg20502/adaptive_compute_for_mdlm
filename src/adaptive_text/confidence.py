"""Irreversible, deterministic confidence decoding of a time-independent MDLM.

The denoiser returns upstream processed log probabilities. No RNG is used.
"""

import torch


def sample(model, prefix_tokens, prefix_lengths, length, steps):
    if type(steps) is not int or steps < 1 or prefix_tokens.ndim != 2:
        raise ValueError("Invalid confidence steps/prefix shape")
    batch = prefix_tokens.shape[0]
    if prefix_lengths.shape != (batch,) or batch == 0:
        raise ValueError("Invalid confidence prefix lengths")
    if torch.any(prefix_lengths < 1) or torch.any(prefix_lengths >= length):
        raise ValueError("Confidence prefix must leave a nonempty suffix")
    suffix = length - prefix_lengths
    if torch.any(suffix < steps):
        raise ValueError("Confidence K exceeds masked suffix length; empty steps are forbidden")
    if prefix_tokens.shape[1] < int(prefix_lengths.max()):
        raise ValueError("Prefix tensor is shorter than prefix lengths")
    if getattr(model, "training", False):
        raise ValueError("Confidence requires model eval mode")
    mask = model.mask_index
    xt = torch.full((batch, length), mask, dtype=torch.long, device=prefix_tokens.device)
    for i, size in enumerate(prefix_lengths.tolist()):
        xt[i, :size] = prefix_tokens[i, :size]
        if torch.any(xt[i, :size] == mask):
            raise ValueError("Conditional prefix contains MASK")
    initial = xt.clone()
    base, remainder = suffix // steps, suffix % steps
    sigma = torch.zeros(batch, device=xt.device)
    with torch.inference_mode():
        for step in range(steps):
            masked = xt == mask
            previous = xt.clone()
            log_probs = model.forward(xt=xt, sigma=sigma)
            if log_probs.ndim != 3 or log_probs.shape[:2] != xt.shape:
                raise RuntimeError("Confidence denoiser output shape mismatch")
            # Upstream already normalizes with MASK suppressed. Hard exclusion
            # also protects against a finite upstream neg_infinity sentinel.
            log_probs[..., mask] = -torch.inf
            confidence, proposal = log_probs.max(dim=-1)  # first token-ID wins ties
            if not torch.all(torch.isfinite(confidence[masked])):
                raise RuntimeError("Nonfinite confidence in a masked position")
            confidence = confidence.masked_fill(~masked, -torch.inf)
            # Log probability has exactly the same ordering as probability;
            # stable sorting retains ascending position order at exact ties.
            order = torch.argsort(confidence, dim=-1, descending=True, stable=True)
            quotas = base + (step < remainder).long()
            for i, count in enumerate(quotas.tolist()):
                positions = order[i, :count]
                if not torch.all(masked[i, positions]):
                    raise RuntimeError("Confidence selected a committed position")
                xt[i, positions] = proposal[i, positions]
                size = int(prefix_lengths[i])
                if not torch.equal(xt[i, :size], initial[i, :size]):
                    raise RuntimeError("Conditional prefix changed during confidence sampling")
            if not torch.equal(xt[~masked], previous[~masked]):
                raise RuntimeError("Confidence changed an already committed token")
            del log_probs
    if torch.any(xt == mask):
        raise RuntimeError("Confidence left final MASK tokens")
    return xt, {"nfe": steps}
