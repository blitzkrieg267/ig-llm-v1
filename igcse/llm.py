"""Open-model wrapper for Colab: vLLM (fast, default) or transformers+bitsandbytes (slow fallback)."""


class LLM:
    def __init__(self, model: str, backend: str = "vllm", max_len: int = 6144):
        self.backend = backend
        if backend == "vllm":
            from vllm import LLM as V

            self.v = V(model=model, dtype="half", max_model_len=max_len, gpu_memory_utilization=0.90,
                       enforce_eager=True, quantization="awq" if "AWQ" in model.upper() else None)
            self.tok = self.v.get_tokenizer()
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            self.tok = AutoTokenizer.from_pretrained(model)
            self.m = AutoModelForCausalLM.from_pretrained(
                model, device_map="auto", torch_dtype=torch.float16,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"))

    def _prompt(self, messages, thinking):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)

    def generate(self, messages_list, thinking: bool, max_tokens: int, temperature: float, n: int = 1):
        """-> list (per prompt) of list (n) of strings. The <think> block is stripped."""
        prompts = [self._prompt(m, thinking) for m in messages_list]
        if self.backend == "vllm":
            from vllm import SamplingParams

            sp = SamplingParams(temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                                top_k=20 if temperature > 0 else -1, max_tokens=max_tokens, n=n)
            outs = self.v.generate(prompts, sp)
            raw = [[c.text for c in o.outputs] for o in outs]
        else:
            import torch

            raw = []
            for p in prompts:
                ids = self.tok(p, return_tensors="pt").to(self.m.device)
                with torch.no_grad():
                    g = self.m.generate(**ids, max_new_tokens=max_tokens, do_sample=temperature > 0, temperature=temperature or None,
                                        top_p=0.95 if temperature > 0 else None, num_return_sequences=n)
                raw.append([self.tok.decode(x[ids["input_ids"].shape[1]:], skip_special_tokens=True) for x in g])
        return [[strip_think(t) for t in row] for row in raw]


def strip_think(t: str) -> str:
    if "</think>" in t:
        return t.split("</think>")[-1].strip()
    return t.strip() if "<think>" not in t else ""       # unfinished thinking = truncated, treat as empty
