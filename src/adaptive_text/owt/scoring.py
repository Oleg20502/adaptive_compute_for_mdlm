"""Suffix-only causal scores; generated text is data, never executed."""
from collections import Counter
import torch
import torch.nn.functional as F
from ..io import fingerprint


def suffix_loss(logits, ids, prefix_lengths, lengths, chunk=64):
    """FP32 CE chunks; labels at prefix boundary included after causal shift."""
    sums = torch.zeros(ids.shape[0], device=logits.device, dtype=torch.float64)
    counts = torch.zeros_like(sums, dtype=torch.long)
    for start in range(1, ids.shape[1], chunk):
        end = min(start+chunk, ids.shape[1])
        loss = F.cross_entropy(logits[:, start-1:end-1].float().transpose(1,2),
                               ids[:, start:end], reduction='none')
        positions = torch.arange(start, end, device=ids.device)[None]
        mask = (positions >= prefix_lengths[:,None]) & (positions < lengths[:,None])
        sums += (loss.double()*mask).sum(1)
        counts += mask.sum(1)
    if (counts < 1).any() or not torch.isfinite(sums).all():
        raise ValueError('Empty or nonfinite suffix score')
    return sums, counts


def diagnostics(ids):
    result = {}
    for n in [3,4]:
        grams = [tuple(ids[i:i+n]) for i in range(max(0,len(ids)-n+1))]
        result[f'repeated_{n}gram_fraction'] = 1-len(set(grams))/max(1,len(grams))
    # Longest exact repeated token span, including overlapping occurrences.
    low, high = 0, len(ids)
    while low < high:
        mid = (low+high+1)//2
        grams = [tuple(ids[i:i+mid]) for i in range(len(ids)-mid+1)]
        if len(set(grams)) < len(grams): low = mid
        else: high = mid-1
    result['longest_repeated_span'] = low
    return result


class Scorer:
    def __init__(self, cfg, pin, base_pin, evaluator):
        self.cfg, self.pin, self.evaluator = cfg, pin, evaluator
        self.identity = fingerprint(pin)
        self.mock = pin.get('mock', False)
        if self.mock:
            return
        from .artifacts import verify_pin
        from transformers import AutoTokenizer, AutoModelForCausalLM
        verify_pin(pin['model'])
        self.tok = AutoTokenizer.from_pretrained(pin['model']['path'], local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(pin['model']['path'], local_files_only=True,
                     torch_dtype=getattr(torch,cfg['scoring']['precision'])).eval().requires_grad_(False).cuda()
        self.max_length = getattr(self.model.config,'max_position_embeddings',
                                  getattr(self.model.config,'n_positions',None))
        if evaluator == 'gpt2':
            from .data import tokenizer
            base = tokenizer(base_pin)
            if base.get_vocab() != self.tok.get_vocab():
                raise ValueError('GPT-2 evaluator and generator vocabularies differ')
        torch.backends.cuda.matmul.allow_tf32 = False

    @torch.inference_mode()
    def score(self, samples, examples):
        records = []
        batch_size = self.cfg['scoring']['batch_size']
        for start in range(0,len(samples),batch_size):
            batch = samples[start:start+batch_size]
            if self.mock:
                import math
                counts = [len(s['suffix_ids']) for s in batch]
                losses = [sum((i%19)/19+2 for i in s['suffix_ids']) for s in batch]
            else:
                encoded, prefixes = [], []
                for sample in batch:
                    row = examples[sample['example_id']]
                    if self.evaluator == 'gpt2':
                        prefix, suffix = row['prefix_ids'], sample['suffix_ids']
                    else:
                        prefix = self.tok.encode(row['prefix'], add_special_tokens=False)
                        suffix = self.tok.encode(sample['output'], add_special_tokens=False)
                    if not prefix or not suffix or (self.max_length and len(prefix)+len(suffix) > self.max_length):
                        raise ValueError('Scoring length invalid; no silent truncation')
                    encoded.append(prefix+suffix)
                    prefixes.append(len(prefix))
                lengths = torch.tensor([len(x) for x in encoded],device='cuda')
                pad = self.tok.eos_token_id
                if pad is None: raise ValueError('Evaluator needs a pad/EOS ID')
                ids = torch.full((len(batch),int(lengths.max())),pad,device='cuda',dtype=torch.long)
                for i, row in enumerate(encoded): ids[i,:len(row)] = torch.tensor(row,device='cuda')
                mask = torch.arange(ids.shape[1],device='cuda')[None] < lengths[:,None]
                from torch.nn.attention import sdpa_kernel, SDPBackend
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
                    logits = self.model(input_ids=ids,attention_mask=mask,use_cache=False).logits
                sums, nums = suffix_loss(logits, ids, torch.tensor(prefixes,device='cuda'), lengths,
                                        self.cfg['scoring']['loss_chunk'])
                losses, counts = sums.cpu().tolist(), nums.cpu().tolist()
                del logits
            for sample, loss, count in zip(batch, losses, counts):
                records.append({'example_id': sample['example_id'], 'sample_hash': fingerprint(sample),
                                'scorer_id': self.identity, 'status': 'ok', 'nll_sum': float(loss),
                                'token_count': int(count), 'log_score': -float(loss)/count,
                                'diagnostics': diagnostics(sample['suffix_ids'])})
        return records


def validate_scores(scores, samples, scorer_id):
    import math
    if len(scores) != len(samples): raise ValueError('Incomplete score shard')
    for score, sample in zip(scores,samples):
        if (score['sample_hash'] != fingerprint(sample) or score['scorer_id'] != scorer_id
                or score['example_id'] != sample['example_id'] or score['status'] != 'ok'
                or score['token_count'] < 1 or not math.isfinite(score['log_score'])
                or abs(score['log_score']+score['nll_sum']/score['token_count']) > 1e-8):
            raise ValueError('Corrupt or incompatible score shard')
