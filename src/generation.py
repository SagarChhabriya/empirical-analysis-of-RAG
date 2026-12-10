"""
Text generation with support for both base LMs (GPT-2/OPT/Falcon era) and
modern instruction-tuned chat models (Qwen2.5-Instruct, Llama-3.2-Instruct,
Phi-3-mini). Key fixes over v1:

  * repetition_penalty + no_repeat_ngram_size  -> stops the "Glacier cave\n
    Glacier cave" degeneration seen throughout v1.
  * chat templates for instruction-tuned models (apply_chat_template).
  * extract_answer() pulls a short span so EM/F1 are meaningful even when the
    model is chatty.
"""

from typing import List, Optional
import re

_MODELS = {}  # cache: name -> (tokenizer, model)


# Models at/above this many params (heuristic from the name) load in 4-bit so
# they fit a 16 GB GPU. Override per-call via Generator(quantize=...).
def _wants_4bit(model_name: str) -> bool:
    n = model_name.lower()
    return any(tag in n for tag in ["7b", "8b", "13b", "mistral-7b", "-7b-"])


def _load(model_name: str, quantize: str = "auto"):
    if model_name in _MODELS:
        return _MODELS[model_name]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .device import get_device
    device = get_device()
    use_4bit = (quantize == "4bit") or (quantize == "auto" and device == "cuda"
                                        and _wants_4bit(model_name))
    # bf16 (not fp16) on GPU: numerically stable for all families incl. Phi-3,
    # which produces gibberish in fp16. Ampere+ supports bf16.
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    if use_4bit:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        model.to(device)
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    # The model's hard context limit (e.g. DistilGPT2 = 1024). Exceeding it
    # overflows the position-embedding table -> CUDA device-side assert that
    # corrupts the whole process. Cache it so generate() can truncate safely.
    max_pos = getattr(model.config, "max_position_embeddings", None) or 2048
    model._v2_max_ctx = int(max_pos)
    _MODELS[model_name] = (tok, model)
    return tok, model


class Generator:
    def __init__(self, model_name: str, max_new_tokens: int = 64,
                 temperature: float = 0.0, instruct: Optional[bool] = None,
                 quantize: str = "auto"):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tok, self.model = _load(model_name, quantize=quantize)
        # auto-detect instruction-tuned models by chat template presence
        if instruct is None:
            instruct = self.tok.chat_template is not None
        self.instruct = instruct

    def _format(self, system: str, user: str) -> str:
        if self.instruct and self.tok.chat_template is not None:
            msgs = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": user})
            return self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
        # base model: plain prompt
        return (f"{system}\n\n" if system else "") + user + "\nAnswer:"

    def generate(self, system: str, user: str) -> str:
        import torch
        prompt = self._format(system, user)
        # leave room for generated tokens within the model's context window
        max_in = min(2048, getattr(self.model, "_v2_max_ctx", 2048) - self.max_new_tokens - 8)
        inputs = self.tok(prompt, return_tensors="pt", truncation=True, max_length=max_in)
        dev = next(self.model.parameters()).device
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        # Adaptive anti-repetition: base LMs (DistilGPT2) loop and need a hard
        # no-repeat-ngram block; instruction-tuned models do NOT loop and are
        # actively harmed by it (no_repeat_ngram_size=3 forbids any repeated
        # trigram, which derails short factual answers — Phi-3/Zephyr produced
        # garbage under it while Qwen tolerated it). Use a mild penalty instead.
        if self.instruct:
            anti_rep = dict(repetition_penalty=1.15)
        else:
            anti_rep = dict(repetition_penalty=1.3, no_repeat_ngram_size=3)
        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tok.pad_token_id,
            **anti_rep,
        )
        if self.temperature and self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1]:],
                               skip_special_tokens=True)
        return text.strip()


def extract_answer(text: str) -> str:
    """Reduce a chatty generation to a short answer span for EM/F1.

    Heuristics: strip a leading 'Answer:' label, drop boilerplate refusals to
    their core, take the first non-empty line and its first sentence.
    """
    text = text.strip()
    if not text:
        return ""
    text = re.split(r"\n\s*(?:question|context|answer)\s*:", text, flags=re.I)[0]
    # first non-empty line
    for line in text.splitlines():
        line = line.strip()
        if line:
            text = line
            break
    text = re.sub(r"^(answer|a)\s*[:\-]\s*", "", text, flags=re.I).strip()
    # first sentence
    m = re.split(r"(?<=[.!?])\s", text)
    return m[0].strip() if m else text
