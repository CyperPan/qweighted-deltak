"""
GSM8K eval with Q-weighted Delta-K DPCM.

Core idea (approach c from research notes):
  Standard Delta-K minimizes ||K - K_hat||^2 per token, treating all channels equally.
  But attention cares about Q(K - K_hat)^T, i.e., the error weighted by the Query matrix.
  We minimize the Q-weighted Mahalanobis distance: e^T M e where M = E[Q^T Q].

Implementation:
  1. Calibration: collect per-layer per-head Q Gram matrix M from a few wikitext samples.
  2. During DPCM quantization, for each token:
     - Try multiple candidate scales
     - Pick the scale that minimizes Q-weighted reconstruction error
     - Standard per-dim codebook assignment within the chosen scale
  3. Compare against baseline Delta-K and KIVI on GSM8K (300 samples).
"""

import os, re, json, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

MODEL_NAME = "Qwen/Qwen2.5-7B"
RECENT_WINDOW = 32
MAX_NEW_TOKENS = 512
N_SHOTS = 8
MAX_SAMPLES = 300
N_CALIB_PROMPTS = 2
CALIB_SEQ_LEN = 512
OUTPUT_PATH = "./results/delta_k_gsm8k_qweighted_results.json"
CODEBOOK = [-0.495198518037796, -0.12346091866493225, 0.1559913009405136, 0.5425395965576172]

# Candidate scale factors for Q-weighted scale selection
SCALE_CANDIDATES = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]


def quantize_nonuniform_standard(x, codebook):
    """Baseline per-dim argmin quantization. x: [..., d]"""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    cb = torch.tensor(codebook, dtype=x.dtype, device=x.device)
    dists = ((x / scale).unsqueeze(-1) - cb).abs()
    return cb[dists.argmin(dim=-1)] * scale


def quantize_nonuniform_qweighted(x, codebook_tensor, M):
    """
    Q-weighted quantization: pick scale that minimizes e^T M e.
    x: [H, D]  (H heads, D d_head)
    codebook_tensor: [4]  (already on device)
    M: [H, D, D] per-head Q Gram matrix
    """
    s_base = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)  # [H, 1]

    best_cost = None
    best_recon = None

    for alpha in SCALE_CANDIDATES:
        s = s_base * alpha
        # per-dim codebook assignment
        dists = ((x / s).unsqueeze(-1) - codebook_tensor).abs()
        idx = dists.argmin(dim=-1)
        recon = codebook_tensor[idx] * s
        e = x - recon  # [H, D]

        # Mahalanobis cost: e^T M e, per head, sum over heads
        # e: [H, D], M: [H, D, D]
        # cost_per_head = e @ M @ e^T along last two dims: [H]
        Me = torch.einsum('hij,hj->hi', M, e)  # [H, D]
        cost = (e * Me).sum(dim=-1)  # [H] per-head cost

        if best_cost is None:
            best_cost = cost
            best_recon = recon
        else:
            mask = cost < best_cost  # [H]
            best_cost = torch.where(mask, cost, best_cost)
            best_recon = torch.where(mask.unsqueeze(-1), recon, best_recon)

    return best_recon


def delta_k_dpcm_standard(K, G, codebook):
    """Standard Delta-K DPCM (baseline). K: [H, S, D]"""
    h, s, d = K.shape
    R = torch.zeros_like(K)
    for st in range(0, s, G):
        e = min(st + G, s)
        R[:, st, :] = K[:, st, :]
        for t in range(1, e - st):
            res = K[:, st+t, :] - R[:, st+t-1, :]
            rd = quantize_nonuniform_standard(res, codebook)
            R[:, st+t, :] = R[:, st+t-1, :] + rd
    return R


def delta_k_dpcm_qweighted(K, G, codebook_tensor, M_layer):
    """
    Q-weighted DPCM. K: [H, S, D], M_layer: [H, D, D]
    """
    h, s, d = K.shape
    R = torch.zeros_like(K)
    for st in range(0, s, G):
        e = min(st + G, s)
        R[:, st, :] = K[:, st, :]
        for t in range(1, e - st):
            res = K[:, st+t, :] - R[:, st+t-1, :]
            rd = quantize_nonuniform_qweighted(res, codebook_tensor, M_layer)
            R[:, st+t, :] = R[:, st+t-1, :] + rd
    return R


def kivi_grouped_asym(K, n_bits, gs=32):
    h, s, d = K.shape
    qm = 2**n_bits - 1
    out = torch.zeros_like(K)
    for st in range(0, s, gs):
        e = min(st+gs, s)
        g = K[:, st:e, :]
        mn, mx = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
        sc = (mx - mn).clamp(min=1e-8) / qm
        out[:, st:e, :] = ((g - mn) / sc).round().clamp(0, qm) * sc + mn
    return out


def v_asym(V, n_bits):
    qm = 2**n_bits - 1
    mn, mx = V.amin(-1, keepdim=True), V.amax(-1, keepdim=True)
    sc = (mx - mn).clamp(min=1e-8) / qm
    return ((V - mn) / sc).round().clamp(0, qm) * sc + mn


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


def fq(cache, kf, vf, W=32):
    n = len(cache.layers) if hasattr(cache, 'layers') else len(cache.key_cache)
    for i in range(n):
        k, v = get_kv(cache, i)
        s = k.shape[2]
        if s <= W: continue
        e = s - W
        kq = kf(k[:,:,:e,:].clone().float()[0], i).unsqueeze(0).to(k.dtype)
        vq = vf(v[:,:,:e,:].clone().float()[0], i).unsqueeze(0).to(v.dtype)
        set_kv(cache, i, torch.cat([kq, k[:,:,e:,:].clone()], 2),
               torch.cat([vq, v[:,:,e:,:].clone()], 2))
    return cache


# ============================================================
# Calibration: collect per-layer per-head Q Gram matrix
# ============================================================

def calibrate_q_gram(model, tokenizer, device, n_layers, n_kv_heads, d_head, n_heads_per_kv):
    """
    Run wikitext calibration prompts, collect Q Gram M = E[q^T q] per layer, per KV head group.
    Since GQA maps multiple Q heads to one KV head, we average M over the Q heads assigned to each KV head.
    Returns: list of [n_kv_heads, d_head, d_head] tensors (one per layer).
    """
    print(f"[CALIB] Collecting Q Gram matrices from {N_CALIB_PROMPTS} wikitext samples...", flush=True)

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

    # Register hooks on q_proj for each layer
    q_outputs = {i: [] for i in range(n_layers)}
    hooks = []

    def make_hook(layer_idx):
        def hook(module, inp, out):
            # out: [batch, seq, n_q_heads * d_head]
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

    # Compute M per layer per KV head
    M_layers = []
    for l in range(n_layers):
        # q_outputs[l]: list of [1, seq, n_q_heads * d_head]
        q_cat = torch.cat([q.view(q.shape[1], -1, d_head) for q in q_outputs[l]], dim=0)  # [total_seq, n_q_heads, d_head]
        # GQA: first n_heads_per_kv Q heads -> KV head 0, etc.
        M_per_kv = torch.zeros(n_kv_heads, d_head, d_head, dtype=torch.float32)
        for kv_idx in range(n_kv_heads):
            q_start = kv_idx * n_heads_per_kv
            q_end = q_start + n_heads_per_kv
            q_group = q_cat[:, q_start:q_end, :].reshape(-1, d_head)  # [total*n_q_per_kv, d_head]
            # M = q^T q / N
            M_per_kv[kv_idx] = (q_group.T @ q_group) / q_group.shape[0]
        M_layers.append(M_per_kv)
        q_outputs[l].clear()  # free memory

    # Print stats for sanity check
    total_diag_mean = torch.stack([M.diagonal(dim1=-2, dim2=-1).mean() for M in M_layers]).mean().item()
    print(f"[CALIB] Done. Avg diagonal of M (per-layer per-head): {total_diag_mean:.4f}", flush=True)
    return M_layers


METHODS_ORDER = [
    "dk_nu_qw_K2V2",       # Q-weighted Delta-K G=32
    "dk_nu_qw_K2V2_G128",  # Q-weighted Delta-K G=128
]


def build_methods(M_layers, codebook_tensor):
    """Build method dispatch using pre-computed M_layers."""
    def mk_dk_qw(G):
        return lambda K, l: delta_k_dpcm_qweighted(K, G, codebook_tensor, M_layers[l].to(K.device))
    return {
        "dk_nu_qw_K2V2":      {"kf": mk_dk_qw(32),   "vf": lambda V,l: v_asym(V,2), "bpv": 2.40},
        "dk_nu_qw_K2V2_G128": {"kf": mk_dk_qw(128),  "vf": lambda V,l: v_asym(V,2), "bpv": 2.40},
    }


def prompt(tr, q, n=8):
    p = ""
    for i in range(n): p += f"Question: {tr[i]['question']}\nAnswer: {tr[i]['answer']}\n\n"
    return p + f"Question: {q}\nAnswer:"


def parse(text):
    m = re.search(r'####\s*(-?[\d,]+\.?\d*)', text)
    if m: return m.group(1).replace(',','').strip()
    nums = re.findall(r'-?\d+\.?\d*', text)
    return nums[-1] if nums else None


def gen(model, tok, pid, kf, vf, dev):
    with torch.no_grad():
        o = model(pid.to(dev), use_cache=True)
        c = ensure_dc(o.past_key_values)
    if kf: c = fq(c, kf, vf, RECENT_WINDOW)
    nt = o.logits[:,-1,:].argmax(-1, keepdim=True)
    ids = [nt.item()]; pl = pid.shape[1]
    for t in range(MAX_NEW_TOKENS-1):
        if nt.item() == tok.eos_token_id: break
        cp = pl+t+1
        with torch.no_grad():
            o = model(nt, attention_mask=torch.ones(1,cp,dtype=torch.long,device=dev),
                     past_key_values=c, cache_position=torch.tensor([cp-1],dtype=torch.long,device=dev),
                     use_cache=True)
        c = o.past_key_values; nt = o.logits[:,-1,:].argmax(-1, keepdim=True); ids.append(nt.item())
    del c; torch.cuda.empty_cache()
    return tok.decode(ids, skip_special_tokens=True)


def evl(model, tok, test, train, name, cfg, dev):
    kf, vf = cfg["kf"], cfg["vf"]
    cor = par = 0
    for i, s in enumerate(test):
        pid = tok.encode(prompt(train, s["question"]), return_tensors="pt")
        try: out = gen(model, tok, pid, kf, vf, dev)
        except Exception as e:
            if i == 0: print(f"    First sample error: {e}", flush=True)
            continue
        p, g = parse(out), parse(s["answer"])
        if p and g:
            par += 1
            if p.rstrip('.0') == g.rstrip('.0'): cor += 1
        if (i+1) % 50 == 0:
            print(f"    [{name}] {i+1}/{len(test)}: {cor}/{par}={cor/max(par,1)*100:.1f}%", flush=True)
    return {"accuracy": round(cor/max(par,1)*100,2), "n_correct": cor, "n_parsed": par, "n_total": len(test)}


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16,
                                                  device_map="auto", trust_remote_code=True)
    model.eval(); dev = next(model.parameters()).device

    # Extract model dims
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_q_heads = cfg.num_attention_heads
    n_kv_heads = cfg.num_key_value_heads
    d_head = cfg.hidden_size // n_q_heads
    n_heads_per_kv = n_q_heads // n_kv_heads
    print(f"Model: {n_layers}L, {n_q_heads}H->{n_kv_heads}KV, d={d_head}, group={n_heads_per_kv}", flush=True)

    # ---- Calibration ----
    M_layers = calibrate_q_gram(model, tok, dev, n_layers, n_kv_heads, d_head, n_heads_per_kv)
    codebook_tensor = torch.tensor(CODEBOOK, dtype=torch.float32, device=dev)

    # ---- Load GSM8K ----
    hf = os.environ.get("HF_HOME", "")
    test = load_dataset("gsm8k","main",split="test",cache_dir=hf+"/datasets" if hf else None)
    train = load_dataset("gsm8k","main",split="train",cache_dir=hf+"/datasets" if hf else None)
    test = test.select(range(MAX_SAMPLES))
    print(f"Test: {len(test)} samples", flush=True)

    METHODS = build_methods(M_layers, codebook_tensor)
    results = {"model": MODEL_NAME, "benchmark": "GSM8K_Q_weighted", "n_test": MAX_SAMPLES,
               "scale_candidates": SCALE_CANDIDATES, "n_calib_prompts": N_CALIB_PROMPTS,
               "results": {}}

    # FP16 baseline
    print(f"\n{'='*60}\nfp16 (300 samples)\n{'='*60}", flush=True)
    t1 = time.time()
    r = evl(model, tok, test, train, "fp16", {"kf": None, "vf": None}, dev)
    r["kv_bpv"] = 16.0; r["time"] = round(time.time()-t1,1)
    results["results"]["fp16"] = r
    print(f"  fp16: {r['accuracy']:.1f}%", flush=True)
    os.makedirs("./results", exist_ok=True)
    with open(OUTPUT_PATH, "w") as f: json.dump(results, f, indent=2)

    for name in METHODS_ORDER:
        cfg = METHODS[name]
        print(f"\n{'='*60}\n{name} (bpv={cfg['bpv']})\n{'='*60}", flush=True)
        t1 = time.time()
        try:
            r = evl(model, tok, test, train, name, cfg, dev)
            r["kv_bpv"] = cfg["bpv"]; r["time"] = round(time.time()-t1,1)
            results["results"][name] = r
            print(f"  {name}: {r['accuracy']:.1f}%", flush=True)
        except Exception as e:
            import traceback
            print(f"  ERROR: {e}", flush=True)
            traceback.print_exc()
        with open(OUTPUT_PATH, "w") as f: json.dump(results, f, indent=2)

    # Summary
    fp16 = results["results"]["fp16"]["accuracy"]
    print(f"\n{'='*70}", flush=True)
    print(f"GSM8K WITH Q-WEIGHTED DELTA-K (n={MAX_SAMPLES})", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"{'Method':<25} {'Acc':>7} {'ΔAcc':>8} {'bpv':>6}", flush=True)
    print("-"*70, flush=True)
    print(f"{'fp16':<25} {fp16:>6.1f}% {'—':>8} {'16.0':>6}", flush=True)
    for m in METHODS_ORDER:
        r = results["results"].get(m, {})
        a = r.get("accuracy", 0)
        d = a - fp16
        bpv = METHODS[m]['bpv']
        print(f"{m:<25} {a:>6.1f}% {d:>+7.1f}% {bpv:>6.2f}", flush=True)

    # Reference: previous baselines (from ./results/delta_k_gsm8k_300_results.json if exists)
    print(f"\n--- Reference (from previous experiment) ---", flush=True)
    print(f"  Standard Delta-K G=32:  55.7%", flush=True)
    print(f"  Standard Delta-K G=128: 57.3%", flush=True)
    print(f"  KIVI g=32:              77.0%", flush=True)
    print(f"  KIVI g=128:             74.0%", flush=True)

    print(f"\nTotal: {time.time()-t0:.0f}s", flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__": main()
