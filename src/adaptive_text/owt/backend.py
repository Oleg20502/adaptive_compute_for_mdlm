"""Published HF MDLM weights + upstream DDPM, fixed prefix, SDPA compatibility."""
import time
import sys
import types
from pathlib import Path
import torch
from ..io import fingerprint


def install_attention():
    from ..attention import install
    install('sdpa')
    flash = sys.modules['flash_attn']
    interface = types.ModuleType('flash_attn.flash_attn_interface')
    def varlen(qkv, cu_seqlens, max_seqlen, dropout_p=0., causal=False, **kwargs):
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        if not torch.all(lengths == max_seqlen) or qkv.shape[0] != len(lengths)*max_seqlen:
            raise ValueError('OWT adapter requires equal full-context sequences')
        shaped = qkv.reshape(len(lengths), max_seqlen, *qkv.shape[1:])
        result = flash.flash_attn_qkvpacked_func(shaped, dropout_p=dropout_p, causal=causal, **kwargs)
        return result.reshape(qkv.shape[0], *result.shape[2:])
    interface.flash_attn_varlen_qkvpacked_func = varlen
    flash.flash_attn_interface = interface
    sys.modules[interface.__name__] = interface


def categorical(weights):
    # Exact upstream exponential-race categorical implementation.
    noise = 1e-10 - (torch.rand_like(weights) + 1e-10).log()
    return (weights / noise).argmax(-1)


@torch.inference_mode()
def ancestral(forward, prefixes, suffix_length, k, mask_id, sampling_eps=1e-5,
              noise_eps=.001, chunk=64):
    """K DDPM updates plus one final denoiser. Forward returns raw logits."""
    batch, plen = prefixes.shape
    x = torch.full((batch, plen+suffix_length), mask_id, dtype=torch.long, device=prefixes.device)
    x[:, :plen] = prefixes
    times = torch.linspace(1, sampling_eps, k+1, device=x.device)
    nfe = 0
    for step in range(k+1):
        t = times[step]
        sigma = -torch.log1p(-(1-noise_eps)*t).expand(batch)
        logits = forward(x, sigma)
        nfe += 1
        if logits.shape[:2] != x.shape or logits.shape[-1] != mask_id+1:
            raise ValueError('Unexpected MDLM logits dimensions')
        before = x.clone()
        for start in range(plen, x.shape[1], chunk):
            end = min(start+chunk, x.shape[1])
            scores = logits[:, start:end].float().clone()
            scores[..., mask_id] = -torch.inf
            if step == k:
                proposals = scores.argmax(-1)
            else:
                probabilities = scores.softmax(-1)
                mt, ms = (1-noise_eps)*t, (1-noise_eps)*times[step+1]
                probabilities *= mt-ms
                probabilities[..., mask_id] = ms
                proposals = categorical(probabilities)
            x[:, start:end] = torch.where(before[:, start:end] == mask_id, proposals, before[:, start:end])
        del logits
        if not torch.equal(x[:, :plen], prefixes) or not torch.equal(x[before != mask_id], before[before != mask_id]):
            raise RuntimeError('Prefix or accepted tokens changed')
    if (x == mask_id).any() or nfe != k+1:
        raise RuntimeError('Final MASK or NFE mismatch')
    return x[:, plen:], nfe


class Backend:
    def __init__(self, cfg, pin):
        from .artifacts import verify_pin
        from .data import tokenizer
        self.cfg, self.pin, self.tok = cfg, pin, tokenizer(pin)
        self.mock = pin.get('mock', False)
        if self.mock:
            return
        verify_pin(pin['model'])
        install_attention()
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls = get_class_from_dynamic_module('modeling_mdlm.MDLM', pin['model']['path'], local_files_only=True)
        self.model, info = cls.from_pretrained(pin['model']['path'], local_files_only=True,
                                               output_loading_info=True)
        if any(info.get(key) for key in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']):
            raise ValueError(f'Non-strict checkpoint load: {info}')
        c = self.model.config
        if (c.model_length != 1024 or c.time_conditioning or c.vocab_size != 50258
                or self.tok.vocab_size != 50257 or (c.hidden_dim, c.n_blocks, c.n_heads) != (768, 12, 12)):
            raise ValueError('Unexpected OWT architecture/tokenizer')
        self.model.eval().requires_grad_(False).cuda()
        self.mask = c.vocab_size-1
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False

    def generate(self, prompts, k, seed):
        g = self.cfg['generation']
        torch.manual_seed(seed)
        if self.mock:
            generator = torch.Generator().manual_seed(seed)
            outputs = torch.randint(97, 123, (len(prompts), g['suffix_length']), generator=generator).tolist()
            elapsed, memory, nfe = .001, 0, k+1
        else:
            prefixes = torch.tensor([p['prefix_ids'] for p in prompts], device='cuda')
            if prefixes.shape[1] != g['prefix_length']:
                raise ValueError('Prefix length mismatch')
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            from torch.nn.attention import sdpa_kernel, SDPBackend
            measured = [0]
            def count_forward(*args):
                measured[0] += 1
            hook = self.model.backbone.register_forward_hook(count_forward)
            try:
                # cuDNN SDPA does not support the published backbone's layout
                # on all server builds. Explicit flash/math matches our existing
                # attention policy and avoids a machine-dependent cuDNN choice.
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
                    outputs, nfe = ancestral(lambda x,t: self.model(input_ids=x, timesteps=t), prefixes,
                                            g['suffix_length'], k, self.mask, g['sampling_eps'], g['noise_eps'], g['probability_chunk'])
            finally:
                hook.remove()
            if measured[0] != nfe:
                raise RuntimeError('Measured backbone NFE differs from sampler NFE')
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            memory = torch.cuda.max_memory_allocated()
            outputs = outputs.cpu().tolist()
        return [{'suffix_ids': ids, 'output': self.tok.decode(ids, skip_special_tokens=False),
                 'prefix_preserved': True, 'contains_mask': False,
                 'eos_count': ids.count(self.tok.eos_token_id), 'actual_nfe': nfe}
                for ids in outputs], {'batch_seconds': elapsed, 'peak_memory_bytes': memory}
