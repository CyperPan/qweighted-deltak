"""
GSM8K — Q-weighted Delta-K G=128 only.
Reuses FP16 baseline (82.0%) from previous experiment.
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
G = 128
OUTPUT_PATH = f"./results/delta_k_gsm8k_qw_G{G}_results.json"
CODEBOOK = [-0.495198518037796, -0.12346091866493225, 0.1559913009405136, 0.5425395965576172]
SCALE_CANDIDATES = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]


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


def delta_k_dpcm_qweighted(K, G, codebook_tensor, M_layer):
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
            q_start = kv_idx * n_heads_per_kv
            q_end = q_start + n_heads_per_kv
            q_group = q_cat[:, q_start:q_end, :].reshape(-1, d_head)
            M_per_kv[kv_idx] = (q_group.T @ q_group) / q_group.shape[0]
        M_layers.append(M_per_kv)
        q_outputs[l].clear()
    print(f"[CALIB] Done.", flush=True)
    return M_layers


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


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16,
                                                  device_map="auto", trust_remote_code=True)
    model.eval(); dev = next(model.parameters()).device

    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_q_heads = cfg.num_attention_heads
    n_kv_heads = cfg.num_key_value_heads
    d_head = cfg.hidden_size // n_q_heads
    n_heads_per_kv = n_q_heads // n_kv_heads
    print(f"Model: {n_layers}L, {n_q_heads}H->{n_kv_heads}KV, d={d_head}, G={G}", flush=True)

    M_layers = calibrate_q_gram(model, tok, dev, n_layers, n_kv_heads, d_head, n_heads_per_kv)
    codebook_tensor = torch.tensor(CODEBOOK, dtype=torch.float32, device=dev)

    hf = os.environ.get("HF_HOME", "")
    test = load_dataset("gsm8k","main",split="test",cache_dir=hf+"/datasets" if hf else None)
    train = load_dataset("gsm8k","main",split="train",cache_dir=hf+"/datasets" if hf else None)
    test = test.select(range(MAX_SAMPLES))

    kf = lambda K, l: delta_k_dpcm_qweighted(K, G, codebook_tensor, M_layers[l].to(K.device))
    vf = lambda V, l: v_asym(V, 2)

    print(f"\n{'='*60}\ndk_nu_qw_K2V2 G={G} (300 samples)\n{'='*60}", flush=True)
    cor = par = 0
    t1 = time.time()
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
            elapsed = time.time() - t1
            eta = elapsed / (i+1) * (len(test) - i - 1)
            print(f"    {i+1}/{len(test)}: {cor}/{par}={cor/max(par,1)*100:.1f}% | elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)
        # Save intermediate every 50 samples
        if (i+1) % 50 == 0:
            results = {"model": MODEL_NAME, "benchmark": "GSM8K_Q_weighted",
                       "G": G, "n_test": MAX_SAMPLES, "progress": i+1,
                       "scale_candidates": SCALE_CANDIDATES,
                       "fp16_reference": 82.0,
                       "results": {f"dk_nu_qw_K2V2_G{G}": {
                           "accuracy": round(cor/max(par,1)*100, 2),
                           "n_correct": cor, "n_parsed": par, "n_total": i+1,
                           "kv_bpv": 2.40}}}
            os.makedirs("./results", exist_ok=True)
            with open(OUTPUT_PATH, "w") as f: json.dump(results, f, indent=2)

    acc = round(cor/max(par,1)*100, 2)
    results = {"model": MODEL_NAME, "benchmark": "GSM8K_Q_weighted",
               "G": G, "n_test": MAX_SAMPLES, "progress": MAX_SAMPLES,
               "scale_candidates": SCALE_CANDIDATES,
               "fp16_reference": 82.0,
               "results": {f"dk_nu_qw_K2V2_G{G}": {
                   "accuracy": acc, "n_correct": cor, "n_parsed": par,
                   "n_total": MAX_SAMPLES, "kv_bpv": 2.40,
                   "time": round(time.time()-t1, 1)}}}
    os.makedirs("./results", exist_ok=True)
    with open(OUTPUT_PATH, "w") as f: json.dump(results, f, indent=2)

    print(f"\n{'='*70}\nGSM8K Q-weighted Delta-K G={G}: {acc:.1f}%", flush=True)
    print(f"  vs FP16: 82.0% (Δ={acc-82.0:+.1f}%)", flush=True)
    print(f"  vs Standard Delta-K G=128: 55.7% (Δ={acc-55.7:+.1f}%)", flush=True)
    print(f"  vs KIVI g=32: 77.0% (Δ={acc-77.0:+.1f}%)", flush=True)
    print(f"\nTotal: {time.time()-t0:.0f}s", flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__": main()
