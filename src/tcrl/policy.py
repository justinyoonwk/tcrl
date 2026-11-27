"""LLM policy: a causal LM (+LoRA) that maps a rendered state to an action string.

Two entry points matter for RL:
  sample() - batched, no-grad sampling that records the exact log-probability
             of every generated action under the behaviour policy.
  score()  - differentiable log-probability (and token entropy) of given
             actions, used for the SFT loss and the PPO ratio.

Both apply the LM head only at the positions that matter, which avoids
materialising (batch x seq x vocab) logits and keeps this trainable on a laptop.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a tensor contraction planner. Each line `Tk idx` is a live tensor and its "
    "indices; `dims` gives log2 index sizes; `pairs` lists every legal pair as `i-j:c>r` with "
    "c the log2 step cost and r the log2 size of the tensor it creates. Contracting a pair creates a new tensor holding the indices that are not "
    "shared. Choose the next pair so that the TOTAL cost of the whole contraction is "
    "minimal. Reply with only `i-j`."
)
ACTION_RE = re.compile(r"\s*(\d+)-(\d+)\s*")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_action(text: str) -> tuple[int, int] | None:
    m = ACTION_RE.fullmatch(text)
    return (int(m.group(1)), int(m.group(2))) if m else None


@dataclass
class Sample:
    text: str
    token_ids: list[int]  # generated tokens, including the terminating EOS if any
    logprob: float  # log pi(action | prompt) under the sampling temperature


class LLMPolicy:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter: str | None = None,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.0,
        device: str | None = None,
        trainable: bool = True,
        no_lora: bool = False,
    ):
        self.device = device or pick_device()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        base = AutoModelForCausalLM.from_pretrained(model_name).float()  # fp32 master weights
        if no_lora:
            self.model = base
        elif adapter:
            self.model = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
        else:
            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
            self.model = get_peft_model(base, cfg)
        self.model.to(self.device)
        causal = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        self.body, self.head = causal.model, causal.lm_head  # LoRA layers live inside `body`
        # the KV-cache argument was renamed across transformers versions
        self._cache_kw = "cache" if "cache" in inspect.signature(self.body.forward).parameters else "past_key_values"
        self.amp = self.device == "cuda"  # bf16 autocast on GPU, plain fp32 elsewhere
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eos_id = im_end if isinstance(im_end, int) and im_end >= 0 else self.tok.eos_token_id
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos_id
        self._tok_cache: dict[str, list[int]] = {}

    # -- text <-> tokens ---------------------------------------------------
    def format(self, state_text: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": state_text}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def encode_prompt(self, prompt: str) -> list[int]:
        ids = self._tok_cache.get(prompt)
        if ids is None:
            ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
            if len(self._tok_cache) > 200_000:
                self._tok_cache.clear()
            self._tok_cache[prompt] = ids
        return ids

    def encode_action(self, action: tuple[int, int]) -> list[int]:
        return self.tok(f"{action[0]}-{action[1]}", add_special_tokens=False)["input_ids"] + [self.eos_id]

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp)

    def _forward(self, ids, attn, cache=None, use_cache=False):
        kw = {self._cache_kw: cache} if cache is not None else {}
        with self._autocast():
            res = self.body(input_ids=ids, attention_mask=attn, use_cache=use_cache, **kw)
        return res.last_hidden_state, (getattr(res, self._cache_kw) if use_cache else None)

    def _logp(self, hidden, temperature):
        with self._autocast():
            logits = self.head(hidden)
        return torch.log_softmax(logits.float() / temperature, dim=-1)

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)

    # -- sampling ----------------------------------------------------------
    @torch.no_grad()
    def sample(self, prompts: list[str], temperature: float = 1.0, greedy: bool = False,
               max_new_tokens: int = 8, batch_size: int = 64) -> list[Sample]:
        was_training = self.model.training
        self.model.eval()
        enc = [self.encode_prompt(p) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda k: len(enc[k]))  # bucket by length
        out: list[Sample | None] = [None] * len(prompts)
        for s in range(0, len(order), batch_size):
            chunk = order[s:s + batch_size]
            for k, smp in zip(chunk, self._sample_batch([enc[k] for k in chunk], temperature,
                                                        greedy, max_new_tokens)):
                out[k] = smp
        if was_training:
            self.model.train()
        return out  # type: ignore[return-value]

    def _sample_batch(self, enc, temperature, greedy, max_new_tokens) -> list[Sample]:
        B, L = len(enc), max(len(e) for e in enc)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        for b, e in enumerate(enc):  # left padding so the last position is always real
            ids[b, L - len(e):] = torch.tensor(e)
            attn[b, L - len(e):] = 1
        ids, attn = ids.to(self.device), attn.to(self.device)
        hidden, past = self._forward(ids, attn, use_cache=True)
        hidden = hidden[:, -1]
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        total_lp = torch.zeros(B, device=self.device)
        toks: list[torch.Tensor] = []
        alive: list[torch.Tensor] = []
        for _ in range(max_new_tokens):
            logp = self._logp(hidden, temperature)
            nxt = logp.argmax(-1) if greedy else torch.multinomial(logp.exp(), 1).squeeze(1)
            total_lp += torch.where(done, 0.0, logp.gather(1, nxt[:, None]).squeeze(1))
            toks.append(nxt)
            alive.append(~done)
            done = done | (nxt == self.eos_id)
            if bool(done.all()):
                break
            attn = torch.cat([attn, torch.ones((B, 1), dtype=torch.long, device=self.device)], 1)
            hidden, past = self._forward(nxt[:, None], attn, cache=past, use_cache=True)
            hidden = hidden[:, -1]
        tok_mat = torch.stack(toks, 1).cpu()
        alive_mat = torch.stack(alive, 1).cpu()
        total_lp = total_lp.cpu()
        samples = []
        for b in range(B):
            gen = tok_mat[b][alive_mat[b]].tolist()
            text = self.tok.decode([t for t in gen if t != self.eos_id], skip_special_tokens=True)
            samples.append(Sample(text, gen, float(total_lp[b])))
        return samples

    # -- differentiable scoring -------------------------------------------
    def score(self, prompts: list[str], actions: list[list[int]],
              temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (logprob[B], mean token entropy[B]) of `actions` given `prompts`."""
        enc = [self.encode_prompt(p) for p in prompts]
        B = len(enc)
        L = max(len(p) + len(a) for p, a in zip(enc, actions))
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        rows, cols, tgt, owner = [], [], [], []
        for b, (p, a) in enumerate(zip(enc, actions)):
            seq = p + a
            ids[b, :len(seq)] = torch.tensor(seq)
            attn[b, :len(seq)] = 1
            for t, tok in enumerate(a):
                rows.append(b)
                cols.append(len(p) + t - 1)  # hidden state that predicts this token
                tgt.append(tok)
                owner.append(b)
        hidden, _ = self._forward(ids.to(self.device), attn.to(self.device))
        sel = hidden[torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)]
        logp = self._logp(sel, temperature)
        tgt_t = torch.tensor(tgt, device=self.device)
        owner_t = torch.tensor(owner, device=self.device)
        tok_lp = logp.gather(1, tgt_t[:, None]).squeeze(1)
        tok_ent = -(logp.exp() * logp).sum(-1)
        seq_lp = torch.zeros(B, device=self.device).index_add_(0, owner_t, tok_lp)
        seq_ent = torch.zeros(B, device=self.device).index_add_(0, owner_t, tok_ent)
        n_tok = torch.tensor([len(a) for a in actions], device=self.device, dtype=torch.float32)
        return seq_lp, seq_ent / n_tok
