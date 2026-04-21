"""
AIME 2025 eval with streaming Q-weighted Delta-K quantization.
- Thinking model (Qwen3-8B or DeepSeek-R1-Distill-Qwen-7B)
- Max 60k output tokens
- Streaming quantization: commit oldest group when tail > recent_window + group_size
- Per-problem checkpoint save for resume

Config via env:
  DK_MODEL   = Qwen/Qwen3-8B (default) | deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
  DK_METHOD  = qw | fp16 | standard | none
  DK_G       = 128 (default)
  DK_START   = 0 (problem start index, for splitting across jobs)
  DK_END     = 30 (problem end exclusive)
"""
import os, re, json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_NAME = os.environ.get("DK_MODEL", "Qwen/Qwen3-8B")
METHOD = os.environ.get("DK_METHOD", "qw")       # qw | fp16 | standard
GROUP_SIZE = int(os.environ.get("DK_G", "128"))
IDX_START = int(os.environ.get("DK_START", "0"))
IDX_END = int(os.environ.get("DK_END", "30"))
SKIP_THINKING = os.environ.get("DK_SKIP_THINKING", "0") == "1"
TOP_K_PROTECT = int(os.environ.get("DK_TOP_K_PROTECT", "0"))  # 0 = disabled

RECENT_WINDOW = 32
MAX_NEW_TOKENS = 60000
N_CALIB_PROMPTS = 2
CALIB_SEQ_LEN = 512
# Reused codebook from Qwen2.5-7B - residual distribution should be similar enough
CODEBOOK = [-0.495, -0.123, 0.156, 0.543]
SCALE_CANDIDATES = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]

skip_tag = "_skipth" if SKIP_THINKING else ""
prot_tag = f"_prot{TOP_K_PROTECT}" if TOP_K_PROTECT > 0 else ""
method_tag = f"{METHOD}_G{GROUP_SIZE}{skip_tag}{prot_tag}"
model_tag = MODEL_NAME.replace("/", "_")
OUTPUT_PATH = f"./results/aime25_{model_tag}_{method_tag}_s{IDX_START}e{IDX_END}.json"


# ============================================================
# Quantization (same as delta_k_gsm8k_qweighted.py)
# ============================================================

def quantize_nonuniform_qweighted(x, codebook_tensor, M):
    s_base = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    best_cost = None
    best_recon = None
    for alpha in SCALE_CANDIDATES:
        s = s_base * alpha
        dists = ((x / s).unsqueeze(-1) - codebook_tensor).abs()
        idx = dists.argmin(dim=-1)
        recon = codebook_tensor[idx] * s
        e = x - recon
        Me = torch.einsum('hij,hj->hi', M, e)
        cost = (e * Me).sum(dim=-1)
        if best_cost is None:
            best_cost = cost
            best_recon = recon
        else:
            mask = cost < best_cost
            best_cost = torch.where(mask, cost, best_cost)
            best_recon = torch.where(mask.unsqueeze(-1), recon, best_recon)
    return best_recon


def quantize_nonuniform_standard(x, codebook):
    s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    cb = torch.tensor(codebook, dtype=x.dtype, device=x.device)
    idx = ((x / s).unsqueeze(-1) - cb).abs().argmin(dim=-1)
    return cb[idx] * s


def dpcm_group_qw(K_group, codebook_tensor, M_layer):
    """Quantize a single group [H, G, D] with Q-weighted DPCM."""
    H, G, D = K_group.shape
    K_recon = torch.zeros_like(K_group)
    K_recon[:, 0, :] = K_group[:, 0, :]  # anchor
    for t in range(1, G):
        res = K_group[:, t, :] - K_recon[:, t-1, :]
        rd = quantize_nonuniform_qweighted(res, codebook_tensor, M_layer)
        K_recon[:, t, :] = K_recon[:, t-1, :] + rd
    return K_recon


def dpcm_group_standard(K_group, codebook):
    """Standard Delta-K DPCM on single group."""
    H, G, D = K_group.shape
    K_recon = torch.zeros_like(K_group)
    K_recon[:, 0, :] = K_group[:, 0, :]
    for t in range(1, G):
        res = K_group[:, t, :] - K_recon[:, t-1, :]
        rd = quantize_nonuniform_standard(res, codebook)
        K_recon[:, t, :] = K_recon[:, t-1, :] + rd
    return K_recon


def v_asym(V, n_bits=2):
    qm = 2**n_bits - 1
    mn, mx = V.amin(-1, keepdim=True), V.amax(-1, keepdim=True)
    sc = (mx - mn).clamp(min=1e-8) / qm
    return ((V - mn) / sc).round().clamp(0, qm) * sc + mn


# ============================================================
# Cache helpers
# ============================================================

def get_kv(c, i):
    if hasattr(c, 'layers'): return c.layers[i].keys, c.layers[i].values
    return c.key_cache[i], c.value_cache[i]

def set_kv(c, i, k, v):
    if hasattr(c, 'layers'): c.layers[i].keys, c.layers[i].values = k, v
    else: c.key_cache[i], c.value_cache[i] = k, v

def ensure_dc(p):
    if isinstance(p, tuple):
        from transformers.cache_utils import DynamicCache
        c = DynamicCache()
        for i, (k, v) in enumerate(p): c.update(k, v, i)
        return c
    return p

def n_layers_of(c):
    if hasattr(c, 'layers'): return len(c.layers)
    return len(c.key_cache)


# ============================================================
# Streaming quantizer
# ============================================================

class StreamingQuantizer:
    """Commit oldest group_size tokens to quantized form when tail exceeds
    recent_window + group_size.

    If protected_mask is set (bool tensor of length >= prompt_len), positions
    where mask[i]=True are kept FP16 (attention-sink tokens)."""
    def __init__(self, n_layers, k_fn, v_fn, group_size=128, recent_window=32):
        self.n_layers = n_layers
        self.k_fn = k_fn
        self.v_fn = v_fn
        self.group_size = group_size
        self.recent_window = recent_window
        self.n_committed = 0
        self.protected_mask = None  # 1D bool tensor on CPU, set via set_protected()

    def set_protected(self, mask):
        """mask: 1D bool tensor marking positions to keep FP16."""
        self.protected_mask = mask

    def maybe_commit(self, cache):
        if cache is None: return cache
        k0, _ = get_kv(cache, 0)
        total = k0.shape[2]

        while total - self.n_committed >= self.recent_window + self.group_size:
            g_start = self.n_committed
            g_end = g_start + self.group_size
            # Check which positions in this group are protected
            protect_local = None
            if self.protected_mask is not None:
                pm = self.protected_mask
                if g_end <= len(pm):
                    protect_local = pm[g_start:g_end]  # [G] bool
                    if not protect_local.any():
                        protect_local = None

            for layer_idx in range(self.n_layers):
                k, v = get_kv(cache, layer_idx)
                k_orig_group = k[:, :, g_start:g_end, :]  # keep reference for restore
                v_orig_group = v[:, :, g_start:g_end, :]
                k_group_f = k_orig_group.clone().float()
                v_group_f = v_orig_group.clone().float()
                k_q = self.k_fn(k_group_f[0], layer_idx).unsqueeze(0).to(k.dtype)
                v_q = self.v_fn(v_group_f[0], layer_idx).unsqueeze(0).to(v.dtype)
                # Restore protected positions to original FP16 values
                if protect_local is not None:
                    mask_dev = protect_local.to(k.device)
                    k_q[:, :, mask_dev, :] = k_orig_group[:, :, mask_dev, :]
                    v_q[:, :, mask_dev, :] = v_orig_group[:, :, mask_dev, :]
                # Replace the slice in place
                k_new = torch.cat([k[:, :, :g_start, :], k_q, k[:, :, g_end:, :]], dim=2)
                v_new = torch.cat([v[:, :, :g_start, :], v_q, v[:, :, g_end:, :]], dim=2)
                set_kv(cache, layer_idx, k_new, v_new)
            self.n_committed += self.group_size
            total = k0.shape[2]
        return cache


# ============================================================
# Calibration (Q Gram matrix per layer per KV head)
# ============================================================

def calibrate_q_gram(model, tokenizer, device, n_layers, n_kv_heads, d_head, n_heads_per_kv):
    print(f"[CALIB] Collecting Q Gram from {N_CALIB_PROMPTS} wikitext samples...", flush=True)
    hf = os.environ.get("HF_HOME", "")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test",
                      cache_dir=hf+"/datasets" if hf else None)
    texts = [t for t in ds["text"] if len(t.strip()) > 200]
    all_text = " ".join(texts)
    token_ids = tokenizer.encode(all_text)
    calib_ids = []
    for i in range(N_CALIB_PROMPTS):
        start = i * CALIB_SEQ_LEN
        if start + CALIB_SEQ_LEN > len(token_ids): break
        calib_ids.append(torch.tensor(token_ids[start:start + CALIB_SEQ_LEN]))
    q_outputs = {i: [] for i in range(n_layers)}
    hooks = []
    def make_hook(layer_idx):
        def hook(module, inp, out):
            q_outputs[layer_idx].append(out.detach().float().cpu())
        return hook
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_hook(make_hook(i)))
    try:
        with torch.no_grad():
            for ids in calib_ids:
                model(ids.unsqueeze(0).to(device))
    finally:
        for h in hooks: h.remove()
    M_layers = []
    for l in range(n_layers):
        q_cat = torch.cat([q.view(q.shape[1], -1, d_head) for q in q_outputs[l]], dim=0)
        M_per_kv = torch.zeros(n_kv_heads, d_head, d_head, dtype=torch.float32)
        for kv_idx in range(n_kv_heads):
            qs = kv_idx * n_heads_per_kv
            qe = qs + n_heads_per_kv
            q_group = q_cat[:, qs:qe, :].reshape(-1, d_head)
            M_per_kv[kv_idx] = (q_group.T @ q_group) / q_group.shape[0]
        M_layers.append(M_per_kv)
        q_outputs[l].clear()
    print(f"[CALIB] Done.", flush=True)
    return M_layers


# ============================================================
# AIME prompt + parser
# ============================================================

def build_chat(problem_text, tokenizer):
    """Build Qwen3 chat template with thinking enabled."""
    messages = [{"role": "user", "content":
                 f"Solve the following AIME problem. "
                 f"The answer is an integer between 0 and 999 inclusive. "
                 f"Put your final answer in \\boxed{{N}} format.\n\n{problem_text}"}]
    try:
        # Qwen3-style with enable_thinking
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except Exception:
        # DeepSeek-R1 or fallback
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    return text


def parse_answer(text):
    """Parse AIME answer: integer 0-999. Look for \\boxed{N} first, then last integer."""
    # Try \boxed{N}
    m = re.findall(r'\\boxed\{([^}]+)\}', text)
    if m:
        candidate = m[-1].strip()
        # Extract integer from the boxed content
        num_match = re.search(r'-?\d+', candidate)
        if num_match:
            try:
                v = int(num_match.group(0))
                if 0 <= v <= 9999: return v
            except ValueError: pass
    # Fall back: after "Answer:" or "answer is"
    for pat in [r'[Aa]nswer[:\s]+is[:\s]*(-?\d+)',
                r'[Aa]nswer[:\s]*(-?\d+)',
                r'final answer[:\s]*(-?\d+)']:
        m = re.findall(pat, text)
        if m:
            try:
                v = int(m[-1])
                if 0 <= v <= 9999: return v
            except ValueError: pass
    # Last resort: last integer in text
    nums = re.findall(r'-?\d+', text)
    if nums:
        try:
            v = int(nums[-1])
            if 0 <= v <= 9999: return v
        except ValueError: pass
    return None


# ============================================================
# Generation with streaming quantization
# ============================================================

def gen_streaming(model, tok, input_ids, quantizer, max_new_tokens, dev, problem_idx=0,
                  skip_thinking=False, top_k_protect=0):
    """
    Generate with streaming quantization.
    If skip_thinking=True:
      - Quantize prompt KV cache (as usual)
      - During decode, detect </think> tag; skip quantization while inside <think>...</think>
      - After </think>, advance quantizer pointer past the thinking region (keep it FP16)
        and resume streaming quantization for the answer tail.
    If top_k_protect > 0:
      - Before committing, run attention-output pass on prompt
      - Compute per-token cumulative attention weight received from subsequent queries
      - Mark top-k highest-flow prompt tokens as protected (kept FP16)
    """
    t_gen = time.time()
    protected_info = None
    with torch.no_grad():
        if top_k_protect > 0 and quantizer is not None:
            out = model(input_ids, use_cache=True, output_attentions=True)
            # Aggregate attention flow: for each key position i, sum a_{t,i} over layers, heads, queries
            seq_len = input_ids.shape[1]
            flow = torch.zeros(seq_len, device=dev)
            for layer_att in out.attentions:
                # layer_att: [1, n_heads, seq_len, seq_len]
                flow += layer_att[0].sum(dim=(0, 1))  # sum over heads, queries
            flow_cpu = flow.cpu()
            k_actual = min(top_k_protect, seq_len)
            _, protected_idx = flow_cpu.topk(k_actual)
            protected_mask = torch.zeros(seq_len, dtype=torch.bool)
            protected_mask[protected_idx] = True
            quantizer.set_protected(protected_mask)
            protected_info = {
                "top_k": k_actual,
                "indices": protected_idx.tolist(),
                "flow_values": flow_cpu[protected_idx].tolist(),
            }
            # Free attention tensors
            del out.attentions
            print(f"    [problem {problem_idx}] protecting top-{k_actual} tokens: "
                  f"idx={protected_idx.tolist()[:10]}{'...' if k_actual > 10 else ''}", flush=True)
        else:
            out = model(input_ids, use_cache=True)
    cache = ensure_dc(out.past_key_values)
    # Always commit the prompt
    if quantizer is not None:
        cache = quantizer.maybe_commit(cache)

    nt = out.logits[:, -1, :].argmax(-1, keepdim=True)
    ids = [nt.item()]
    prompt_len = input_ids.shape[1]
    eos_ids = {tok.eos_token_id}
    for eos_name in ["<|im_end|>", "<|endoftext|>"]:
        try:
            eid = tok.convert_tokens_to_ids(eos_name)
            if isinstance(eid, int) and eid > 0: eos_ids.add(eid)
        except Exception: pass

    # Thinking state
    in_thinking = True if skip_thinking else False
    thinking_end_pos = None

    for t in range(max_new_tokens - 1):
        if nt.item() in eos_ids: break
        cp = prompt_len + t + 1
        with torch.no_grad():
            out = model(nt,
                       attention_mask=torch.ones(1, cp, dtype=torch.long, device=dev),
                       past_key_values=cache,
                       cache_position=torch.tensor([cp-1], dtype=torch.long, device=dev),
                       use_cache=True)
        cache = ensure_dc(out.past_key_values)

        # Check if we just exited <think>...</think>
        if skip_thinking and in_thinking:
            recent = tok.decode(ids[-60:] if len(ids) > 60 else ids)
            if "</think>" in recent:
                in_thinking = False
                thinking_end_pos = cp  # cache position where thinking ended
                # Skip quantizer past the thinking region (keep it FP16)
                # n_committed jumps forward so future commits start from post-thinking
                if quantizer is not None:
                    # Advance past thinking: set committed to (current cache len - recent_window)
                    k0, _ = get_kv(cache, 0)
                    total = k0.shape[2]
                    # Mark thinking region as "committed" without actually compressing it
                    quantizer.n_committed = max(quantizer.n_committed,
                                                total - quantizer.recent_window)
                print(f"    [problem {problem_idx}] </think> detected at t={t+1}, "
                      f"thinking region kept FP16 (cache_len={cp})", flush=True)

        # Only quantize outside thinking region
        if quantizer is not None and not in_thinking:
            cache = quantizer.maybe_commit(cache)

        nt = out.logits[:, -1, :].argmax(-1, keepdim=True)
        ids.append(nt.item())
        if (t+1) % 2000 == 0:
            elapsed = time.time() - t_gen
            n_q = quantizer.n_committed if quantizer else 0
            print(f"    [problem {problem_idx}] gen {t+1} tokens, elapsed={elapsed:.0f}s, "
                  f"committed={n_q}, thinking={'Y' if in_thinking else 'N'}", flush=True)

    del cache; torch.cuda.empty_cache()
    gen_time = time.time() - t_gen
    return tok.decode(ids, skip_special_tokens=True), len(ids), gen_time, thinking_end_pos, protected_info


# ============================================================
# Main
# ============================================================

def main():
    t0 = time.time()
    print(f"Model: {MODEL_NAME}", flush=True)
    print(f"Method: {METHOD}, G={GROUP_SIZE}", flush=True)
    print(f"Problem range: [{IDX_START}, {IDX_END})", flush=True)
    print(f"Max new tokens: {MAX_NEW_TOKENS}", flush=True)
    print(f"Skip thinking: {SKIP_THINKING}", flush=True)
    print(f"Top-k protect: {TOP_K_PROTECT}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    # Use eager attention so we can read attention weights when TOP_K_PROTECT>0
    attn_impl = "eager" if TOP_K_PROTECT > 0 else None
    model_kwargs = {"torch_dtype": torch.float16, "device_map": "auto", "trust_remote_code": True}
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **model_kwargs)
    model.eval()
    dev = next(model.parameters()).device

    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_q_heads = cfg.num_attention_heads
    n_kv_heads = getattr(cfg, 'num_key_value_heads', n_q_heads)
    d_head = cfg.hidden_size // n_q_heads
    n_heads_per_kv = n_q_heads // n_kv_heads
    print(f"Arch: {n_layers}L, {n_q_heads}H->{n_kv_heads}KV, d={d_head}, group={n_heads_per_kv}", flush=True)

    # Build quantizer if needed
    quantizer = None
    if METHOD in ("qw", "standard"):
        M_layers = None
        if METHOD == "qw":
            M_layers = calibrate_q_gram(model, tok, dev, n_layers, n_kv_heads, d_head, n_heads_per_kv)
        codebook_tensor = torch.tensor(CODEBOOK, dtype=torch.float32, device=dev)

        if METHOD == "qw":
            def mk_k(l):
                M = M_layers[l].to(dev)
                def fn(K_group, layer_idx):
                    return dpcm_group_qw(K_group, codebook_tensor, M)
                return fn
            # Each layer needs its own M - build k_fn that dispatches by layer_idx
            M_dev = [m.to(dev) for m in M_layers]
            def k_fn_dispatch(K_group, layer_idx):
                return dpcm_group_qw(K_group, codebook_tensor, M_dev[layer_idx])
        else:  # standard
            def k_fn_dispatch(K_group, layer_idx):
                return dpcm_group_standard(K_group, CODEBOOK)

        def v_fn_dispatch(V_group, layer_idx):
            return v_asym(V_group, 2)

        quantizer = StreamingQuantizer(n_layers, k_fn_dispatch, v_fn_dispatch,
                                        group_size=GROUP_SIZE, recent_window=RECENT_WINDOW)

    # Load AIME 2025
    hf = os.environ.get("HF_HOME", "")
    try:
        ds = load_dataset("yentinglin/aime_2025", split="train",
                          cache_dir=hf+"/datasets" if hf else None)
    except Exception as e1:
        print(f"yentinglin/aime_2025 failed: {e1}, trying opencompass/AIME2025...", flush=True)
        ds = load_dataset("opencompass/AIME2025", split="test",
                          cache_dir=hf+"/datasets" if hf else None)
    print(f"AIME 2025 loaded: {len(ds)} problems", flush=True)

    problems = list(ds)[IDX_START:IDX_END]
    os.makedirs("./results", exist_ok=True)

    # Resume: load existing results if present
    results = {"model": MODEL_NAME, "method": method_tag, "range": [IDX_START, IDX_END],
               "per_problem": {}, "n_correct": 0, "n_total": 0}
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH) as f: results = json.load(f)
        print(f"Resumed from {len(results['per_problem'])} existing results", flush=True)

    for local_idx, p in enumerate(problems):
        global_idx = IDX_START + local_idx
        key = str(global_idx)
        if key in results["per_problem"]:
            continue
        # Extract problem text and gold answer (schema differs)
        problem_text = p.get("problem") or p.get("question") or p.get("Problem")
        gold = p.get("answer") or p.get("Answer") or p.get("ground_truth")
        try:
            gold = int(str(gold).strip())
        except Exception:
            print(f"Bad gold for problem {global_idx}: {gold}", flush=True)
            continue

        prompt_text = build_chat(problem_text, tok)
        input_ids = tok(prompt_text, return_tensors="pt").input_ids.to(dev)

        # Reset quantizer state per problem
        if quantizer is not None:
            quantizer.n_committed = 0

        print(f"\n=== Problem {global_idx} (prompt_len={input_ids.shape[1]}) ===", flush=True)
        try:
            output, n_gen, gen_time, think_end_pos, protected_info = gen_streaming(
                model, tok, input_ids, quantizer, MAX_NEW_TOKENS, dev,
                problem_idx=global_idx, skip_thinking=SKIP_THINKING,
                top_k_protect=TOP_K_PROTECT)
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            results["per_problem"][key] = {"error": str(e)}
            with open(OUTPUT_PATH, "w") as f: json.dump(results, f, indent=2)
            continue

        pred = parse_answer(output)
        correct = (pred == gold)
        results["per_problem"][key] = {
            "gold": gold, "pred": pred, "correct": correct,
            "n_gen_tokens": n_gen, "gen_time_s": round(gen_time, 1),
            "thinking_end_pos": think_end_pos,
            "protected_info": protected_info,
            "output_tail": output[-500:],  # last 500 chars for inspection
        }
        results["n_correct"] = sum(1 for v in results["per_problem"].values() if v.get("correct"))
        results["n_total"] = sum(1 for v in results["per_problem"].values() if "correct" in v)
        print(f"  gold={gold}, pred={pred}, {'CORRECT' if correct else 'wrong'}, "
              f"{n_gen} tokens, {gen_time:.0f}s", flush=True)
        print(f"  Running: {results['n_correct']}/{results['n_total']}", flush=True)

        with open(OUTPUT_PATH, "w") as f: json.dump(results, f, indent=2)

    print(f"\n{'='*60}", flush=True)
    print(f"FINAL: {results['n_correct']}/{results['n_total']} "
          f"= {results['n_correct']/max(results['n_total'],1)*100:.1f}% "
          f"({method_tag})", flush=True)
    print(f"Total: {time.time()-t0:.0f}s", flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__": main()
