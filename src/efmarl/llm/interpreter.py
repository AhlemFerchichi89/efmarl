"""LLM interpretation of textual reports (Section 3.3-2, Appendix A).

The reported experiments use Qwen2.5-1.5B-Instruct (frozen), N_s = 5 samples
at temperature 0.70.  Outputs are cached on disk keyed by
(model, revision, prompt, sample index, temperature) so that training across
seeds re-uses identical generations and every raw response is archived for
release (Reviewer 3, "original LLM responses").
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You are a flood-operations analyst. Read the official reports and assess the MOST SEVERE "
    "flood state expected at the given location within the next {H} hours. Use only the "
    "information in the reports. Answer ONLY with a JSON object that follows the schema exactly."
)

USER_TEMPLATE = """Location: {location} (controlled by {dam})
Time window: now -> +{H} h
Flood states: Safe (below warning level), Alert (warning level reached), Critical (danger level / overtopping risk)
Operating rules: {rules}
{numeric_block}Reports issued up to now (most recent last):
{reports}

Return JSON:
{{"support": {{"Safe": s1, "Alert": s2, "Critical": s3, "Alert_or_Critical": s4, "Unknown": s5}},
 "hedge": "certain" | "likely" | "possible" | "unclear",
 "release_adjustment": r}}
Each support score is in [0, 1]. "Unknown" expresses that the reports do not allow a judgement.
"release_adjustment" is a number in [-1, 1]: -1 = reduce release as much as allowed,
+1 = increase release as much as allowed, 0 = keep the release."""

NUMERIC_BLOCK = ("Current state: storage {s:.2f} of active capacity, inflow {qin:.2f} x Q_safe, "
                 "release {qout:.2f} x Q_safe, forecast trend {trend}.\n")


def build_prompt(location, dam, rules, reports, H=48, numeric=None):
    nb = NUMERIC_BLOCK.format(**numeric) if numeric else ""
    rep = "\n".join(f"- {b.text}" for b in reports) or "- (no report issued yet)"
    return SYSTEM_PROMPT.format(H=H), USER_TEMPLATE.format(location=location, dam=dam, rules=rules,
                                                            numeric_block=nb, reports=rep, H=H)


_JSON = re.compile(r"\{.*\}", re.S)


def parse_output(text: str) -> dict | None:
    """Robust parsing (Appendix A.3). Returns None for an invalid sample."""
    m = _JSON.search(text or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        try:
            d = json.loads(m.group(0).replace("'", '"'))
        except json.JSONDecodeError:
            return None
    sup = d.get("support")
    if not isinstance(sup, dict):
        return None
    clean = {}
    for k in ("Safe", "Alert", "Critical", "Alert_or_Critical", "Unknown"):
        v = sup.get(k, 0.0)                       # missing field -> 0
        try:
            clean[k] = min(1.0, max(0.0, float(v)))
        except (TypeError, ValueError):
            return None                           # non-numeric -> invalid sample
    hedge = d.get("hedge", "unclear")
    if hedge not in ("certain", "likely", "possible", "unclear"):
        hedge = "unclear"                         # missing / unknown hedge -> unclear
    try:
        r = float(d.get("release_adjustment", 0.0))
    except (TypeError, ValueError):
        r = 0.0
    return {"support": clean, "hedge": hedge, "release_adjustment": max(-1.0, min(1.0, r))}


@dataclass
class LLMStats:
    calls: int = 0
    retries: int = 0
    invalid: int = 0
    vacuous_steps: int = 0
    gen_seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0


class QwenInterpreter:
    def __init__(self, model="Qwen/Qwen2.5-1.5B-Instruct", revision="main", temperature=0.7,
                 top_p=0.9, max_new_tokens=200, max_retries=2, cache_dir="cache/llm",
                 device=None, dtype="auto"):
        self.model_name, self.revision = model, revision
        self.temperature, self.top_p, self.max_new = temperature, top_p, max_new_tokens
        self.max_retries, self.cache_dir = max_retries, cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.stats = LLMStats()
        self._tok = self._model = None
        self.device, self.dtype = device, dtype

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name, revision=self.revision)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name, revision=self.revision, torch_dtype=self.dtype,
                device_map=self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self._model.eval()

    def _key(self, system, user, n, attempt):
        h = hashlib.sha256(json.dumps([self.model_name, self.revision, system, user, n, attempt,
                                       self.temperature, self.top_p]).encode()).hexdigest()
        return os.path.join(self.cache_dir, h[:2], h + ".json")

    def _generate(self, system, user, seed):
        import torch
        self._load()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self._tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self._model.device)
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self._model.generate(ids, do_sample=True, temperature=self.temperature, top_p=self.top_p,
                                       max_new_tokens=self.max_new, pad_token_id=self._tok.eos_token_id)
        dt = time.perf_counter() - t0
        gen = out[0, ids.shape[1]:]
        self.stats.gen_seconds += dt
        self.stats.prompt_tokens += int(ids.shape[1])
        self.stats.output_tokens += int(gen.shape[0])
        return self._tok.decode(gen, skip_special_tokens=True), dt

    def sample(self, system, user, n_samples):
        """Returns list of parsed samples (invalid ones dropped) and raw records."""
        parsed, raw = [], []
        for n in range(n_samples):
            ok = None
            for attempt in range(self.max_retries + 1):
                path = self._key(system, user, n, attempt)
                if os.path.exists(path):
                    with open(path) as f:
                        rec = json.load(f)
                else:
                    text, dt = self._generate(system, user, seed=1000 * n + attempt)
                    rec = {"model": self.model_name, "revision": self.revision, "system": system,
                           "user": user, "sample": n, "attempt": attempt, "text": text, "seconds": dt}
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w") as f:
                        json.dump(rec, f)
                self.stats.calls += 1
                raw.append(rec)
                ok = parse_output(rec["text"])
                if ok is not None:
                    break
                self.stats.retries += 1
            if ok is None:
                self.stats.invalid += 1
            else:
                parsed.append(ok)
        if not parsed:
            self.stats.vacuous_steps += 1
        return parsed, raw


class KeywordTestInterpreter:
    """Deterministic stand-in used ONLY by unit tests and CPU smoke tests.
    It must NOT be used to produce reported results (the paper uses Qwen)."""

    def __init__(self):
        self.stats = LLMStats()

    def sample(self, system, user, n_samples):
        reps = user.split("Reports issued up to now")[-1]
        last = reps.strip().splitlines()[-1] if reps.strip() else ""
        if "FLOOD WARNING" in last:
            sup = {"Critical": 0.8, "Alert_or_Critical": 0.2}
        elif "FLOOD WATCH" in last:
            sup = {"Alert": 0.7, "Alert_or_Critical": 0.2, "Unknown": 0.1}
        elif "FLOOD STATEMENT" in last:
            sup = {"Safe": 0.85, "Unknown": 0.15}
        else:
            sup = {"Unknown": 1.0}
        hedge = "likely" if ("likely" in last or "expected" in last) else "possible"
        r = 0.5 if "Critical" in sup else 0.0
        self.stats.calls += n_samples
        return [{"support": sup, "hedge": hedge, "release_adjustment": r}] * n_samples, []
