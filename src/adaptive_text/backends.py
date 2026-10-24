"""Gold-free generation. S-FLM imports live exclusively in its worker process."""

from contextlib import nullcontext
import importlib
from importlib.metadata import version
from pathlib import Path
import random
import re
import sys
import time

from .io import file_hash, git_state, fingerprint


class MockBackend:
    def __init__(self, backend, generation):
        self.settings = generation
        self.metadata = {"kind": "mock", "scientific": False}

    def generate(self, prompts, k, seed):
        rng = random.Random(seed)
        records = []
        for prompt in prompts:
            if set(prompt) != {"question", "example_id"}:
                raise ValueError("Backend received fields other than question and ID")
            numbers = re.findall(r"\d+", prompt["question"])
            answer = sum(map(int, numbers))
            group = int(fingerprint(prompt["question"])[:8], 16) % 3
            probability = [0.8, min(0.9, 0.08 + k / 160), 0.08][group]
            value = answer if rng.random() < probability else answer + 1
            records.append({"output": f"def simple_math_problem():\n    return {value}\n",
                            "generated_token_ids": [], "prompt_token_ids": [],
                            "prompt_length": len(prompt["question"].split()),
                            "generation_length": 8, "actual_nfe": k,
                            "prefix_preserved": True, "contains_mask": False})
        return records, {"batch_seconds": 0.001, "peak_memory_bytes": 0, "sampler_nfe": k}


class SFLMBackend:
    def __init__(self, backend, generation):
        root = Path(backend["upstream_root"]).resolve()
        state = git_state(root)
        if backend["upstream_commit"] and state["commit"] != backend["upstream_commit"]:
            raise ValueError(f"S-FLM commit mismatch: {state['commit']}")
        if not (root / "main.py").is_file():
            raise ValueError("backend.upstream_root must be an S-FLM checkout")
        sys.path.insert(0, str(root))
        import torch
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        from .attention import configure_model, install
        attention_metadata = install(backend["attention"], backend["fa3_path"])
        # main registers upstream Hydra resolvers; do not invoke its CLI.
        upstream = importlib.import_module("main")
        configure_model(backend["attention"])
        dataloader = importlib.import_module("dataloader")
        if not torch.cuda.is_available():
            raise RuntimeError("S-FLM generation requires CUDA")
        overrides = ["mode=gsm8k_eval", "data=gsm8k-test", "model=small", "algo=mdlm",
                     "sampler=ancestral", "trainer.devices=1", "trainer.num_nodes=1",
                     f"model.length={generation['length']}",
                     f"data.tokenizer_name_or_path={backend['tokenizer']}",
                     f"eval.checkpoint_path={str(Path(backend['checkpoint']).resolve())}",
                     "eval.strict_loading=true", "eval.disable_ema=false",
                     "eval.compute_generative_perplexity=false",
                     "sampler.steps_policy=full",
                     f"sampler.temperature={generation['temperature']}",
                     f"sampler.p_nucleus={generation['p_nucleus']}",
                     f"sampler.use_float64={str(generation['use_float64']).lower()}"]
        with initialize_config_dir(version_base=None, config_dir=str(root / "configs")):
            self.cfg = compose(config_name="config", overrides=overrides + backend["overrides"])
        if (self.cfg.model.length != generation["length"] or self.cfg.eval.disable_ema
                or not self.cfg.eval.strict_loading or self.cfg.sampler.steps_policy != "full"
                or self.cfg.algo.name != "mdlm" or self.cfg.sampler.predictor != "ancestral"):
            raise ValueError("Upstream overrides conflict with the controlled IDLM-MDLM protocol")
        if self.cfg.data.separator != generation["separator"]:
            raise ValueError(f"Separator differs from upstream: {self.cfg.data.separator!r}")
        torch.backends.cuda.matmul.allow_tf32 = self.cfg.allow_tf32
        torch.backends.cudnn.benchmark = self.cfg.cudnn_benchmark
        if self.cfg.allow_tf32:
            torch.set_float32_matmul_precision("high")
        self.tokenizer = dataloader.get_tokenizer(self.cfg)
        self.model = upstream._load_from_checkpoint(
            upstream.algo.MDLM, self.cfg, self.tokenizer).to("cuda")
        if self.model.ema is None:
            raise ValueError("EMA missing: expected the published Lightning evaluation checkpoint")
        self.model._eval_mode()
        self.model.requires_grad_(False)
        self.settings = generation
        self.torch = torch
        self.sdpa_backend = backend["sdpa_backend"]
        self.metadata = {"kind": "sflm", "upstream": state,
                         "attention_adapter": attention_metadata,
                         "checkpoint_sha256": file_hash(backend["checkpoint"]),
                         "torch": torch.__version__, "cuda": torch.version.cuda,
                         "gpu": torch.cuda.get_device_name(0),
                         "tokenizer_vocab": len(self.tokenizer),
                         "tokenizer_sha256": fingerprint(
                             self.tokenizer.backend_tokenizer.to_str()
                             if getattr(self.tokenizer, "backend_tokenizer", None) is not None
                             else self.tokenizer.get_vocab()),
                         "package_versions": {name: version(name) for name in
                                              ["torch", "numpy", "transformers", "tokenizers",
                                               "lightning", "torchmetrics", "hydra-core", "timm"]},
                         "special_ids": {k: getattr(self.tokenizer, k, None) for k in
                                         ["bos_token_id", "eos_token_id", "pad_token_id", "mask_token_id"]},
                         "upstream_config": OmegaConf.to_container(self.cfg, resolve=True)}

    def generate(self, prompts, k, seed):
        torch = self.torch
        import numpy as np
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        sep = self.tokenizer(self.settings["separator"], add_special_tokens=False).input_ids
        ids = [[self.tokenizer.bos_token_id] +
               self.tokenizer(p["question"].strip(), add_special_tokens=False).input_ids + sep
               for p in prompts]
        if any(len(p) >= self.settings["length"] for p in ids):
            raise ValueError("Prompt fills the context; no silent truncation is allowed")
        lengths = torch.tensor([len(p) for p in ids], device="cuda")
        # Upstream _pad_prefix_batch uses zeros; projection respects lengths.
        padded = torch.zeros((len(ids), max(map(len, ids))), dtype=torch.long, device="cuda")
        for i, row in enumerate(ids):
            padded[i, :len(row)] = torch.tensor(row, device="cuda")
        count = [0]

        def forward_hook(module, args, kwargs):
            tensors = [v for v in [*args, *kwargs.values()] if torch.is_tensor(v) and v.ndim >= 2]
            if not tensors or tensors[0].shape[0] != len(prompts):
                raise RuntimeError("Variable-size denoiser calls: scalar per-K cost is unsupported")
            count[0] += 1

        hook = self.model.backbone.register_forward_pre_hook(forward_hook, with_kwargs=True)
        self.cfg.sampler.steps = k
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        precision = (torch.autocast("cuda", dtype=torch.bfloat16)
                     if self.settings["precision"] == "bf16" else nullcontext())
        sdpa = nullcontext()
        policy = getattr(self, "sdpa_backend", "auto")
        if policy != "auto":
            from torch.nn.attention import SDPBackend, sdpa_kernel
            kernels = [SDPBackend.MATH]
            if policy == "flash_math":
                kernels.insert(0, SDPBackend.FLASH_ATTENTION)
            sdpa = sdpa_kernel(kernels)
        try:
            with torch.inference_mode(), precision, sdpa:
                samples, metadata = self.model.generate_samples(
                    num_samples=len(ids), num_steps=k, prefix_tokens=padded, prefix_lengths=lengths)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            hook.remove()
        if int(metadata["nfe"]) != count[0] or count[0] < 1:
            raise RuntimeError(f"NFE mismatch: backbone={count[0]}, sampler={metadata}")
        records = []
        for i, prefix in enumerate(ids):
            if samples[i, :len(prefix)].tolist() != prefix:
                raise RuntimeError("Conditional prefix was modified")
            generated = samples[i, len(prefix):].cpu().tolist()
            mask_id = getattr(self.model, "mask_index", getattr(self.tokenizer, "mask_token_id", None))
            records.append({"output": self.tokenizer.decode(generated, skip_special_tokens=True),
                            "prompt_token_ids": prefix, "generated_token_ids": generated,
                            "prompt_length": len(prefix), "generation_length": len(generated),
                            "actual_nfe": count[0], "prefix_preserved": True,
                            "contains_mask": mask_id in generated if mask_id is not None else None})
        return records, {"batch_seconds": elapsed, "sampler_nfe": int(metadata["nfe"]),
                         "peak_memory_bytes": torch.cuda.max_memory_allocated()}


def make_backend(backend, generation):
    return (MockBackend if backend["kind"] == "mock" else SFLMBackend)(backend, generation)
