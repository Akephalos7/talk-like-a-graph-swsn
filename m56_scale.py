"""Additional 50/100-node paired SNAP edge-QA scaling experiment.

Run from repo root. Original M4 outputs never overwritten. CPU batches use
amortized wall time, not per-example GPU generation latency.
"""
import argparse, hashlib, itertools, json, random, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from m34 import encode, decode, normalize, pairs, synthetic_graph, FORMATS
from swsn_m2.pipeline import load_real_graphs

ROOT=Path(__file__).resolve().parent
SEED=2027
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
MODEL_REVISION='7ae557604adf67be50417f59c2c2f167def9a775'

def sample(g,n,seed):
    rng=random.Random(seed); ug=g.to_undirected() if g.is_directed() else g
    for _ in range(100):
        start=rng.choice(sorted(ug)); queue=[start]; seen={start}
        for u in queue:
            adj=sorted(ug.neighbors(u));rng.shuffle(adj)
            for v in adj:
                if v not in seen:
                    seen.add(v);queue.append(v)
                    if len(seen)>=n:break
            if len(seen)>=n:break
        if len(seen)!=n:continue
        sub=normalize(g.subgraph(seen)); universe=list(itertools.permutations(range(n),2) if g.is_directed() else itertools.combinations(range(n),2))
        yes=[p for p in universe if sub.has_edge(*p)]; no=[p for p in universe if not sub.has_edge(*p)]
        if len(yes)>=2 and len(no)>=2:return sub,sorted(seen)
    raise RuntimeError('Could not obtain a balanced connected sample')

def bank(root=ROOT, sizes=(50,100)):
    graphs=load_real_graphs(root,download=True); records=[]; questions=[]; seen=set()
    for fi,(family,g) in enumerate(graphs.items()):
        for n in sizes:
            for i in range(2):
                seed=SEED+fi*10000+n*100+i
                for retry in range(100):
                    sub,nodes=sample(g,n,seed+100000*retry)
                    key=(family,tuple(nodes))
                    if key not in seen:break
                else:raise RuntimeError('Duplicate sample')
                seen.add(key); gid=f'{family}-{n}-{i}'
                possible=list(itertools.permutations(range(n),2) if sub.is_directed() else itertools.combinations(range(n),2))
                rng=random.Random(seed); selected=rng.sample([p for p in possible if sub.has_edge(*p)],2)+rng.sample([p for p in possible if not sub.has_edge(*p)],2); rng.shuffle(selected)
                for fmt in FORMATS:
                    s=encode(sub,fmt); restored=decode(s,fmt)
                    assert restored.is_directed()==sub.is_directed() and set(restored)==set(sub) and pairs(restored)==pairs(sub)
                    records.append(dict(graph_id=gid,family=family,n=n,edges=len(pairs(sub)),encoding=fmt,bytes=len(s.encode()),lexical_units=len(re.findall(r'\w+|[^\w\s]',s)),roundtrip=True))
                    for qi,(u,v) in enumerate(selected):
                        # Random endpoint order for undirected queries; exact semantics explicitly stated.
                        if not sub.is_directed() and random.Random(seed+qi).random()<.5:u,v=v,u
                        label='yes' if sub.has_edge(u,v) else 'no'
                        assert label==('yes' if restored.has_edge(u,v) else 'no')
                        query=f'Is there a direct edge from node {u} to node {v}?' if sub.is_directed() else f'Are nodes {u} and {v} directly connected?'
                        semantics='Directed graph: an edge u to v does not imply v to u.' if sub.is_directed() else 'Undirected graph: an edge u to v also connects v to u.'
                        for style in ('neutral','verify'):
                            hint='' if style=='neutral' else ' Check the exact two node IDs in the graph. Do not infer an edge from a path or the presence of both nodes. If no matching edge is listed, answer no.'
                            prompt=f'{s}\n{semantics}{hint}\n{query} Answer yes or no only.'
                            questions.append(dict(question_id=f'{gid}-q{qi}',graph_id=gid,family=family,n=n,encoding=fmt,style=style,u=u,v=v,truth=label,prompt=prompt))
    q=pd.DataFrame(questions); c=pd.DataFrame(records)
    expected=2*len(sizes)*2*4
    assert len(q)==expected*len(FORMATS)*2 and q.question_id.nunique()==expected
    assert (q.groupby(['encoding','style','truth']).size()==expected//2).all()
    return c,q

def write_csv_atomic(df,path):
    tmp=path.with_suffix('.tmp')
    df.to_csv(tmp,index=False)
    tmp.replace(path)

def hash_df(df):
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()

KEYS=['question_id','encoding','style']

def summarize(out, q):
    d=pd.read_csv(out/'llm_predictions.csv')
    assert len(d)==len(q) and not d.duplicated(KEYS).any()
    expected=q.drop(columns=['prompt'])
    found=d[expected.columns]
    assert expected.sort_values(KEYS).reset_index(drop=True).equals(found.sort_values(KEYS).reset_index(drop=True)), 'Prediction keys/ground truth do not match the question bank'
    assert d.prediction.isin(['yes','no','invalid']).all()
    d['correct']=d.prediction==d.truth
    d['invalid']=d.prediction=='invalid'
    d['yes_response']=d.prediction=='yes'
    adaptive=d[((d.family.str.startswith('Facebook'))&(d.encoding=='compact'))|((d.family.str.startswith('Email'))&(d.encoding=='adjacency'))].copy()
    assert len(adaptive)==len(d)//len(FORMATS)
    adaptive['encoding']='adaptive'
    combined=pd.concat([d,adaptive],ignore_index=True)
    for keys,name in [(['style','encoding'],'final_comparison.csv'),(['style','encoding','n'],'comparison_by_size.csv'),(['style','encoding','family','n'],'comparison_by_dataset_size.csv')]:
        summary=combined.groupby(keys).agg(questions=('correct','size'),correct=('correct','sum'),accuracy=('correct','mean'),mean_prompt_tokens=('prompt_tokens','mean'),yes_rate=('yes_response','mean'),invalid=('invalid','sum')).reset_index()
        write_csv_atomic(summary,out/name)
    print('\nCOMPLETE: comparison by graph size',flush=True)
    print(pd.read_csv(out/'comparison_by_size.csv').to_string(index=False),flush=True)
    from zipfile import ZipFile, ZIP_DEFLATED
    archive=out/'SWSN_Scaling_Results.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for name in ('question_bank.csv','snap_encoding_costs.csv','run_config.json','llm_predictions.csv','final_comparison.csv','comparison_by_size.csv','comparison_by_dataset_size.csv'):
            z.write(out/name,name)
    print(f'[UPLOAD THIS FILE] {archive.resolve()}',flush=True)

def run(out, device, batch_size, sizes):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers
    torch.set_num_threads(min(8,torch.get_num_threads()))
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use the existing CUDA-enabled Python environment or run CPU with a DIFFERENT output directory.')
    costs,q=bank(sizes=sizes)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REVISION)
    tok.padding_side='left';tok.pad_token=tok.eos_token
    texts=[tok.apply_chat_template([{'role':'system','content':'Use only the given graph. Return yes or no.'},{'role':'user','content':r.prompt}],tokenize=False,add_generation_prompt=True) for r in q.itertuples()]
    lengths=[len(v) for v in tok(texts,add_special_tokens=False)['input_ids']]
    # Never silently truncate input: this would destroy graph information.
    print(f'[PRECHECK] {len(q)} responses, {q.question_id.nunique()} distinct questions, longest prompt {max(lengths)} tokens',flush=True)
    if max(lengths)+5>32768:
        raise RuntimeError('A prompt exceeds the recorded Qwen context window. No prompts were truncated; no inference was run.')
    dtype=torch.float16 if device=='cuda' else torch.bfloat16
    config=dict(seed=SEED,model=MODEL,model_revision=MODEL_REVISION,device=device,dtype=str(dtype),batch_size=batch_size,torch=str(torch.__version__),transformers=transformers.__version__,networkx=nx.__version__,max_new_tokens=5,sizes=list(sizes),expected_responses=len(q),question_bank_sha256=hash_df(q),raw_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'data/raw').glob('*.gz'))})
    cfg=out/'run_config.json';partial=out/'llm_predictions_partial.csv';final=out/'llm_predictions.csv'
    if cfg.exists():
        if json.loads(cfg.read_text(encoding='utf-8'))!=config:
            raise RuntimeError('Existing run configuration differs. Use another --out folder; never mix devices or configurations.')
    elif partial.exists() or final.exists():
        raise RuntimeError('Run evidence exists without a configuration. Use another --out folder.')
    else:
        cfg.write_text(json.dumps(config,indent=2),encoding='utf-8')
    write_csv_atomic(costs,out/'snap_encoding_costs.csv')
    write_csv_atomic(q,out/'question_bank.csv')
    if final.exists():
        summarize(out,q)
        return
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
    print(f'[RESUME] {len(done)}/{len(q)} complete',flush=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=MODEL_REVISION,dtype=dtype).to(device).eval()
    order=sorted(range(len(q)),key=lambda i:lengths[i])
    batches=[order[i:i+batch_size] for i in range(0,len(order),batch_size)]
    random.Random(SEED).shuffle(batches)
    for bi,idx in enumerate(batches):
        idx=[i for i in idx if tuple(q.iloc[i][k] for k in KEYS) not in done]
        if not idx:continue
        x=tok([texts[i] for i in idx],padding=True,return_tensors='pt',add_special_tokens=False).to(device)
        if device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            y=model.generate(**x,max_new_tokens=5,do_sample=False,pad_token_id=tok.eos_token_id,temperature=None,top_p=None,top_k=None)
        if device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        ans=tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        for i,a in zip(idx,ans):
            r=q.iloc[i].drop('prompt').to_dict();a=a.strip();match=re.fullmatch(r'(yes|no)[.!]?',a.lower())
            pred=match.group(1) if match else 'invalid'
            rows.append(dict(**r,prediction=pred,raw_answer=a,correct=pred==r['truth'],prompt_tokens=lengths[i],batch_id=bi,batch_size=len(idx),batch_latency_s=elapsed,amortized_latency_s=elapsed/len(idx),model=MODEL,device=device,dtype=str(dtype)))
        write_csv_atomic(pd.DataFrame(rows),partial)
        print(f'{len(rows)}/{len(q)} responses | batch {elapsed:.2f}s | {max(lengths[i] for i in idx)} tokens',flush=True)
    d=pd.DataFrame(rows)
    assert len(d)==len(q) and not d.duplicated(KEYS).any()
    write_csv_atomic(d,final)
    summarize(out,q)

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Paired SNAP graph scaling extension; existing project results are not modified.')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--sizes',type=int,nargs='+',default=[50,100],choices=[12,25,50,100])
    p.add_argument('--out',type=Path,default=ROOT/'results'/'scaling_50_100')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.batch_size<1 or len(set(a.sizes))!=len(a.sizes):p.error('Batch size must be positive and sizes must be unique.')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.check_only:
        c,q=bank(sizes=tuple(a.sizes))
        assert not (a.out/'llm_predictions.csv').exists() and not (a.out/'llm_predictions_partial.csv').exists(), 'Use a fresh output folder for check-only.'
        write_csv_atomic(c,a.out/'snap_encoding_costs.csv');write_csv_atomic(q,a.out/'question_bank.csv')
        print(f'Validated {len(c)} lossless encodings, {q.question_id.nunique()} questions, {len(q)} planned responses.')
    else:run(a.out,a.device,a.batch_size,tuple(a.sizes))
