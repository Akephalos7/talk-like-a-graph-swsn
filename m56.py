"""Second iteration: paired SNAP edge QA + exact semantic and encoding-cost checks.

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

def bank(root=ROOT):
    graphs=load_real_graphs(root,download=True); records=[]; questions=[]; seen=set()
    for fi,(family,g) in enumerate(graphs.items()):
        for n in (12,25):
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
    assert len(q)==256 and q.question_id.nunique()==32 and (q.groupby(['encoding','style','truth']).size()==16).all()
    return c,q

def synthetic(out):
    records=[]
    for family in ('ER','BA','SBM','Directed ER'):
        for n in (12,25,50):
            for i in range(5):
                g=normalize(synthetic_graph(family,n,SEED+n*100+i))
                for fmt in FORMATS:
                    s=encode(g,fmt); restored=decode(s,fmt)
                    assert set(g)==set(restored) and g.is_directed()==restored.is_directed() and pairs(g)==pairs(restored)
                    records.append(dict(family=family,n=n,sample=i,edges=g.number_of_edges(),encoding=fmt,bytes=len(s.encode()),lexical_units=len(re.findall(r'\w+|[^\w\s]',s)),roundtrip=True))
    df=pd.DataFrame(records);df.to_csv(out/'synthetic_costs.csv',index=False)
    print('Synthetic:',len(df),'lossless representations')

def run(out,model_path,device,batch_size):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(min(8,torch.get_num_threads()))
    costs,q=bank();costs.to_csv(out/'snap_encoding_costs.csv',index=False)
    q.to_csv(out/'question_bank.csv',index=False)
    synthetic(out)
    model_kwargs={"revision":MODEL_REVISION} if model_path==MODEL else {}
    tok=AutoTokenizer.from_pretrained(model_path,**model_kwargs)
    tok.padding_side='left';tok.pad_token=tok.eos_token
    dtype=torch.float16 if device=='cuda' else torch.bfloat16
    model=AutoModelForCausalLM.from_pretrained(model_path,dtype=dtype,**model_kwargs).to(device).eval()
    print('Loaded',MODEL,device,str(dtype),flush=True)
    texts=[tok.apply_chat_template([{'role':'system','content':'Use only the given graph. Return yes or no.'},{'role':'user','content':r.prompt}],tokenize=False,add_generation_prompt=True) for r in q.itertuples()]
    lengths=[len(x) for x in tok(texts,add_special_tokens=False)['input_ids']]
    # Sort by length to minimize padding, then shuffle equal-sized batches.
    order=sorted(range(len(q)),key=lambda x:lengths[x]); batches=[order[i:i+batch_size] for i in range(0,len(order),batch_size)];random.Random(SEED).shuffle(batches)
    # Warmup unrelated prompt, exclude time from measurements.
    def infer(texts):
        x=tok(texts,padding=True,return_tensors='pt',add_special_tokens=False).to(device)
        if device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            y=model.generate(**x,max_new_tokens=5,do_sample=False,pad_token_id=tok.eos_token_id,temperature=None,top_p=None,top_k=None)
        if device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        return tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True),elapsed
    infer(['Answer yes or no: Is water wet?'])
    rows=[]
    for bi,idx in enumerate(batches):
        ans,elapsed=infer([texts[i] for i in idx])
        for i,a in zip(idx,ans):
            r=q.iloc[i].drop('prompt').to_dict();a=a.strip();match=re.fullmatch(r'(yes|no)[.!]?',a.lower())
            pred=match.group(1) if match else 'invalid'
            rows.append(dict(**r,prediction=pred,raw_answer=a,correct=pred==r['truth'],prompt_tokens=lengths[i],batch_id=bi,batch_size=len(idx),batch_latency_s=elapsed,amortized_latency_s=elapsed/len(idx),model=MODEL,device=device,dtype=str(dtype)))
        tmp=out/'llm_predictions_partial.tmp';pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(out/'llm_predictions_partial.csv')
        print(f'{len(rows)}/{len(q)} responses, batch {elapsed:.2f}s',flush=True)
    df=pd.DataFrame(rows);assert len(df)==len(q) and not df.duplicated(['question_id','encoding','style']).any()
    df.to_csv(out/'llm_predictions.csv',index=False)
    config=dict(seed=SEED,model=MODEL,model_source=str(model_path),model_revision=MODEL_REVISION if model_path==MODEL else None,device=device,dtype=str(dtype),batch_size=batch_size,torch=torch.__version__,transformers=__import__('transformers').__version__,networkx=nx.__version__,max_new_tokens=5,raw_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data/raw').glob('*.gz')})
    (out/'run_config.json').write_text(json.dumps(config,indent=2))
    summarize(out)
def summarize(out):
    d=pd.read_csv(out/'llm_predictions.csv')
    assert len(d)==256 and d.question_id.nunique()==32 and not d.duplicated(['question_id','encoding','style']).any()
    assert (d.groupby(['style','encoding','truth']).size()==16).all()
    d['correct']=d.prediction==d.truth;d['invalid']=d.prediction=='invalid'
    d['yes_response']=d.prediction=='yes'
    for keys,filename in [(['style','encoding'],'llm_summary.csv'),(['style','encoding','family'],'llm_by_dataset.csv'),(['style','encoding','n'],'llm_by_size.csv'),(['style','encoding','truth'],'llm_by_truth.csv')]:
        s=d.groupby(keys).agg(questions=('correct','size'),accuracy=('correct','mean'),mean_prompt_tokens=('prompt_tokens','mean'),mean_amortized_s=('amortized_latency_s','mean'),invalid=('invalid','sum'),yes_rate=('yes_response','mean')).reset_index()
        s.to_csv(out/filename,index=False)
    print(pd.read_csv(out/'llm_summary.csv').to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['check','llm','summary'],default='llm');p.add_argument('--model',default=MODEL);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--out',type=Path,default=ROOT/'results/m56');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='llm':run(a.out,a.model,a.device,a.batch_size)
    elif a.mode=='summary':summarize(a.out)
    else:
        c,q=bank();c.to_csv(a.out/'snap_encoding_costs.csv',index=False);q.to_csv(a.out/'question_bank.csv',index=False);synthetic(a.out);print('SNAP:',len(c),'lossless encodings,',q.question_id.nunique(),'paired questions')
