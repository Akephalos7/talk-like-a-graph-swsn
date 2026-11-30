"""CPU BF16 Qwen scaling extension with exact token-prefix KV reuse.
Each graph/encoding group has eight prompt rows. Prefill their longest common
token prefix once, then generate each full prompt's unique suffix, cropping
the cache back to the shared prefix after every response. This preserves the
prompt, model and greedy decoding. Timings are not directly comparable to M4
or M5; correctness/actual tokenizer length are the main outcomes.
"""
import argparse, hashlib, json, random, re, time
from pathlib import Path
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from m56_scale import ROOT, MODEL, MODEL_REVISION, SEED, KEYS, bank, hash_df, write_csv_atomic, summarize
import networkx as nx
from huggingface_hub import hf_hub_download

def main(out, threads):
    torch.set_num_threads(threads); torch.set_num_interop_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    costs,q=bank(sizes=(50,100))
    tok=AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REVISION)
    tok.padding_side='left';tok.pad_token=tok.eos_token
    chats=[tok.apply_chat_template([{'role':'system','content':'Use only the given graph. Return yes or no.'},{'role':'user','content':r.prompt}],tokenize=False,add_generation_prompt=True) for r in q.itertuples()]
    ids=tok(chats,add_special_tokens=False)['input_ids']
    lengths=list(map(len,ids))
    assert max(lengths)+5<=32768
    weight_file=Path(hf_hub_download(MODEL,'model.safetensors',revision=MODEL_REVISION))
    def sha_file(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        return h.hexdigest()
    config=dict(seed=SEED,model=MODEL,model_revision=MODEL_REVISION,model_weights_sha256=sha_file(weight_file),device='cpu',dtype='torch.bfloat16',threads=threads,torch=str(torch.__version__),transformers=transformers.__version__,networkx=nx.__version__,max_new_tokens=5,do_sample=False,sizes=[50,100],expected_responses=len(q),question_bank_sha256=hash_df(q),raw_sha256={p.name:sha_file(p) for p in sorted((ROOT/'data/raw').glob('*.gz'))},inference_strategy='exact longest-common-token-prefix KV cache; per-response greedy suffix; group checkpoints',batch_size=1)
    cfg=out/'run_config.json';partial=out/'llm_predictions_partial.csv';final=out/'llm_predictions.csv'
    if cfg.exists():assert json.loads(cfg.read_text())==config,'Cannot resume changed run configuration.'
    elif partial.exists() or final.exists():raise RuntimeError('Existing evidence has no run configuration.')
    else:cfg.write_text(json.dumps(config,indent=2))
    write_csv_atomic(costs,out/'snap_encoding_costs.csv');write_csv_atomic(q,out/'question_bank.csv')
    if final.exists():summarize(out,q);return
    rows=[]
    if partial.exists():
        old=pd.read_csv(partial,keep_default_na=False)
        assert not old.duplicated(KEYS).any()
        reference=q.drop(columns=['prompt'])
        checked=old.merge(reference,on=KEYS,suffixes=('_old','_ref'),validate='one_to_one')
        assert len(checked)==len(old)
        for c in reference.columns.difference(KEYS):
            assert (checked[c+'_old']==checked[c+'_ref']).all(),f'Resume mismatch: {c}'
        assert old.prediction.isin(['yes','no','invalid']).all()
        rows=old.to_dict('records')
    done={tuple(r[k] for k in KEYS) for r in rows}
    groups=[list(g.index) for _,g in q.groupby(['graph_id','encoding'],sort=True)]
    # All groups exactly eight rows; no prompt is removed.
    assert len(groups)==32 and all(len(x)==8 for x in groups)
    groups.sort(key=lambda idx:max(lengths[i] for i in idx))
    print(f'[PRECHECK] {len(q)} responses | longest {max(lengths)} tokens | {sum(lengths)} total prompt tokens | {len(done)} resumed',flush=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=MODEL_REVISION,dtype=torch.bfloat16).eval()
    kw=dict(max_new_tokens=5,do_sample=False,pad_token_id=tok.eos_token_id,temperature=None,top_p=None,top_k=None)
    with torch.inference_mode():
        warm=tok('Answer yes or no: Is water wet?',return_tensors='pt')
        model.generate(**warm,**kw)
    for gi,idx in enumerate(groups,1):
        idx=[i for i in idx if tuple(q.iloc[i][k] for k in KEYS) not in done]
        if not idx:continue
        seq=[ids[i] for i in idx]
        prefix_len=next((j for j in range(min(map(len,seq))) if len({v[j] for v in seq})>1),min(map(len,seq)))-1
        assert prefix_len>0 and all(ids[i][:prefix_len]==seq[0][:prefix_len] for i in idx)
        g0=q.iloc[idx[0]]
        print(f'[GROUP {gi}/32] {g0.graph_id} {g0.encoding} | prefix {prefix_len} tokens | {len(idx)} questions',flush=True)
        with torch.inference_mode():
            start=time.perf_counter()
            pre=model(input_ids=torch.tensor([seq[0][:prefix_len]]),use_cache=True,logits_to_keep=1)
            cache=pre.past_key_values
            prefix_time=time.perf_counter()-start
            assert cache.get_seq_length()==prefix_len
            del pre
            for i in idx:
                full=torch.tensor([ids[i]])
                start=time.perf_counter()
                generated=model.generate(input_ids=full,attention_mask=torch.ones_like(full),past_key_values=cache,**kw)
                suffix_time=time.perf_counter()-start
                a=tok.decode(generated[0,lengths[i]:],skip_special_tokens=True).strip()
                match=re.fullmatch(r'(yes|no)[.!]?',a.lower())
                pred=match.group(1) if match else 'invalid'
                r=q.iloc[i].drop('prompt').to_dict()
                rows.append(dict(**r,prediction=pred,raw_answer=a,correct=pred==r['truth'],prompt_tokens=lengths[i],batch_id=gi,batch_size=1,batch_latency_s=suffix_time,amortized_latency_s=suffix_time+prefix_time/len(idx),shared_prefix_tokens=prefix_len,shared_prefix_seconds=prefix_time,model=MODEL,device='cpu',dtype='torch.bfloat16'))
                cache.crop(prefix_len);assert cache.get_seq_length()==prefix_len
            del cache
        write_csv_atomic(pd.DataFrame(rows),partial)
        print(f'[PROGRESS] {len(rows)}/{len(q)} | prefill {prefix_time:.2f}s',flush=True)
    d=pd.DataFrame(rows)
    assert len(d)==len(q) and not d.duplicated(KEYS).any()
    write_csv_atomic(d,final)
    summarize(out,q)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results'/'scaling_50_100_cpu_cached')
    p.add_argument('--threads',type=int,default=8)
    a=p.parse_args()
    if a.threads<1:p.error('threads must be positive')
    main(a.out,a.threads)
