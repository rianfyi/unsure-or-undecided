#!/usr/bin/env python3
"""S531 multi-call methods on the frozen transfer serving stack.
Call rows are fsynced before an item summary; a completed call is never repeated on resume.
"""
from __future__ import annotations
import argparse, asyncio, collections, hashlib, importlib.metadata, inspect, json, os, pathlib, sys, time
from frozen_split import split_harmony, split_thinking
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
MODELS={
 "anchor":{"repo":"RedHatAI/Qwen3.8-27B-INT4","revision":"2fb0debc365fb6c1683d7d3ad7722470919627a8","temperature":.6,"think_kwargs":{"enable_thinking":True},"format":"think-tag"},
 "20b":{"repo":"openai/gpt-oss-20b","revision":"6cee5e81ee83917806bbde320786a8fb61efebee","temperature":1.,"think_kwargs":{"reasoning_effort":"high"},"format":"harmony"},
 "120b":{"repo":"openai/gpt-oss-120b","revision":"b5c939de8f754692c1647ca79fbf85e8c1e70f8a","temperature":1.,"think_kwargs":{"reasoning_effort":"high"},"format":"harmony"}}
MAX_MODEL_LEN=131072
MAX_TOKENS=126976

def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write_json(p,obj):
 p=pathlib.Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n'); tmp.replace(p)
def read_rows(p):
 if not pathlib.Path(p).exists(): return []
 rows=[]
 for line in pathlib.Path(p).read_text().splitlines():
  if line.strip(): rows.append(json.loads(line))
 return rows

def cell_key(t): return (t['population'],t['method'],t['cell'])
def select_smoke(tasks,n=20):
 groups=collections.defaultdict(list)
 for t in tasks: groups[cell_key(t)].append(t)
 out=[]
 for key,group in sorted(groups.items()):
  group.sort(key=lambda t:t['task_id'])
  # Fixed deterministic spread; select before any model output.
  if len(group)<n: raise ValueError('fewer than 20 rows in cell '+str(key))
  out.extend(group[(i*len(group))//n] for i in range(n))
 return out

def visible_text(text,fmt):
 from frozen.clean_hf1 import clean_text
 if fmt=='harmony':
  reasoning,answer,closed=split_harmony(text)
  return reasoning,clean_text(answer or ''),closed
 if '</think>' in text:
  reasoning,answer=split_thinking(text)
  return reasoning,clean_text(answer),True
 return text,'',False

def render(tok,messages,cfg):
 text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**cfg['think_kwargs'])
 ids=tok.encode(text,add_special_tokens=False)
 if len(ids)>=MAX_MODEL_LEN:
  raise ValueError('prompt reaches the fixed context limit: prompt=%d >= %d; no truncation'%(len(ids),MAX_MODEL_LEN))
 return text,ids

class Runner:
 def __init__(self,tasks,out,model_key,model,mode,engine=None,tok=None,concurrency=32):
  self.tasks=tasks; self.out=pathlib.Path(out); self.out.mkdir(parents=True,exist_ok=True)
  self.rows_path=self.out/'rows.jsonl'; self.model_key=model_key; self.model=model; self.mode=mode
  self.cfg=MODELS[model_key]; self.engine=engine; self.tok=tok; self.sem=asyncio.Semaphore(concurrency)
  old=read_rows(self.rows_path)
  self.calls={r['call_id']:r for r in old if r['row_type']=='call'}
  self.summaries={r['task_id']:r for r in old if r['row_type']=='summary'}
  self.fh=self.rows_path.open('a'); self.start=time.time()
 def append(self,row):
  self.fh.write(json.dumps(row,ensure_ascii=False)+'\n'); self.fh.flush(); os.fsync(self.fh.fileno())
 def base(self,t): return {k:t[k] for k in ('task_id','item_key','population','method','cell','rep','seed')}
 async def call(self,t,messages,stage,index):
  cid=t['task_id']+':'+stage
  if cid in self.calls: return self.calls[cid]
  prompt,ids=render(self.tok,messages,self.cfg)
  t0=time.time(); seed=int(t['seed'])+index
  if self.mode=='stub':
   value=str(t['candidates'][0])
   if t['method']=='MADAM':
    answer=('All Correct Answers: '+json.dumps([value])+'. Explanation: Synthetic.' if 'aggregate' in stage else 'Answer: '+value+'. Explanation: Synthetic.')
   elif t['method']=='ASTUTE':
    answer=('<ANSWER>'+value+'</ANSWER>' if stage=='final' else 'Synthetic internal knowledge.')
   else: answer='ANSWER: '+value
   text=('reasoning</think>'+answer if self.model_key=='anchor' else '<|channel|>analysis<|message|>reasoning<|end|><|channel|>final<|message|>'+answer+'<|return|>')
   ctids=self.tok.encode(text,add_special_tokens=False); finish='stop'; ptids=ids
  else:
   from vllm import SamplingParams
   sp=SamplingParams(max_tokens=MAX_TOKENS,temperature=self.cfg['temperature'],top_p=1.,top_k=0,seed=seed)
   async with self.sem:
    final=None
    async for result in self.engine.generate(prompt,sp,cid): final=result
   if final is None: raise RuntimeError('serving returned no final object')
   output=final.outputs[0]; ctids=list(output.token_ids); text=self.tok.decode(ctids); finish=output.finish_reason; ptids=final.prompt_token_ids or ids
  reason,answer,closed=visible_text(text,self.cfg['format'])
  rt=(len(ctids) if self.cfg['format']=='think-tag' and not closed
      else len(self.tok.encode(reason)) if reason else 0)
  row=dict(self.base(t),row_type='call',call_id=cid,stage=stage,call_index=index,call_seed=seed,
   model_key=self.model_key,model=self.model,format=self.cfg['format'],messages=messages,text=text,visible_answer=answer,
   think_closed=closed,input_tokens=len(ptids),prompt_tokens=len(ptids),completion_tokens=len(ctids),reasoning_tokens=rt,
   finish_reason=finish,capped=(finish=='length' or len(ctids)>=MAX_TOKENS),wall_s=time.time()-t0)
  self.append(row); self.calls[cid]=row; return row
 async def item(self,t):
  if t['task_id'] in self.summaries: return
  from published import methods as pm
  method=t['method']; calls=[]; final=None; stop_reason='single_call'
  async def ask(messages,stage):
   row=await self.call(t,messages,stage,len(calls)); calls.append(row); return row
  if method in ('U','ET','AG'):
   final=await ask(t['baseline_messages'],'final')
  elif method=='ASTUTE':
   internal=await ask(pm.build_astute_internal_messages(t['question']),'internal')
   final=await ask(pm.build_astute_finalize_messages(t['question'],internal['visible_answer'],t['documents']),'final')
   stop_reason='published_t1'
  elif method=='MADAM':
   previous=None; history=[]
   for round_index in range(pm.MADAM_MAX_ROUNDS):
    current=[]
    # Calls execute concurrently, but call indexes and seeds depend only on their fixed stage.
    start_idx=len(calls)
    messages=[pm.build_madam_agent_messages(t['question'],doc,
       previous_response=previous[i] if previous else None,
       other_responses=[(j+1,v) for j,v in enumerate(previous) if j!=i] if previous else None)
       for i,doc in enumerate(t['documents'])]
    rows=await asyncio.gather(*(self.call(t,m,'r%d_agent%d'%(round_index+1,i),start_idx+i) for i,m in enumerate(messages)))
    calls.extend(rows); current=[r['visible_answer'] for r in rows]; history.append(current)
    if previous is not None and pm.madam_should_stop({'previous':previous,'current':current}):
     stop_reason='published_stable_agent_answers'; break
    final=await ask(pm.build_madam_aggregate_messages(t['question'],current),'r%d_aggregate'%(round_index+1))
    previous=current
   else: stop_reason='published_round_limit'
  else: raise ValueError('unknown method '+method)
  if final is None: raise RuntimeError('method produced no final call')
  from mapping import grade_summary
  grade=grade_summary(t,final['text'],self.model_key,capped=final['capped'])
  ct=sum(r['completion_tokens'] for r in calls)
  row=dict(self.base(t),row_type='summary',model_key=self.model_key,model=self.model,meta=t['meta'],
    candidates=t['candidates'],final_call_id=final['call_id'],final_text=final['text'],visible_answer=final['visible_answer'],
    capped=final['capped'],any_call_capped=any(r['capped'] for r in calls),calls=len(calls),
    input_tokens=sum(r['input_tokens'] for r in calls),completion_tokens=ct,
    reasoning_tokens=sum(r['reasoning_tokens'] for r in calls),C=max(1,ct),stop_reason=stop_reason,grade=grade)
  self.append(row); self.summaries[t['task_id']]=row
 async def run(self):
  # Bounded item pool; call semaphore enforces the frozen 32-sequence scheduler cap.
  pool=asyncio.Semaphore(32)
  async def one(t):
   async with pool: await self.item(t)
  try: await asyncio.gather(*(one(t) for t in self.tasks))
  finally: self.fh.close()
  allrows=read_rows(self.rows_path)
  summaries=[r for r in allrows if r['row_type']=='summary']; calls=[r for r in allrows if r['row_type']=='call']
  expected={t['task_id'] for t in self.tasks}
  actual={r['task_id'] for r in summaries}
  if actual!=expected or len(actual)!=len(summaries): raise ValueError('summary key/count mismatch')
  for r in summaries:
   own=[c for c in calls if c['task_id']==r['task_id']]
   if len(own)!=r['calls'] or sum(c['completion_tokens'] for c in own)!=r['completion_tokens']: raise ValueError('cost reconciliation failed')
  done={'sha256':sha(self.rows_path),'rows':len(allrows),'call_rows':len(calls),'summary_rows':len(summaries),
    'expected_items':len(self.tasks),'wall_s':time.time()-self.start,'total_completion_tokens':sum(c['completion_tokens'] for c in calls)}
  write_json(self.out/'DONE',done); return done

def cpu_gate(tasks,tok,cfg,out):
 from published import methods as pm
 receipt={'status':'PASS','rendered':0,'lengths':{},'note':'Dynamic debate/aggregate prompts checked at runtime too; no truncation.'}
 lengths=collections.defaultdict(list)
 for t in tasks:
  msgs=[]
  if t['method'] in ('U','ET','AG'): msgs=[t['baseline_messages']]
  elif t['method']=='MADAM':
   msgs=[pm.build_madam_agent_messages(t['question'],d) for d in t['documents']]
   synthetic=['The answer is '+str(t['candidates'][i%len(t['candidates'])]) for i in range(len(t['documents']))]
   msgs+=[pm.build_madam_aggregate_messages(t['question'],synthetic)]
   msgs += [pm.build_madam_agent_messages(t['question'],d,previous_response=synthetic[i],other_responses=[(j+1,v) for j,v in enumerate(synthetic) if j!=i]) for i,d in enumerate(t['documents'])]
  elif t['method']=='ASTUTE':
   msgs=[pm.build_astute_internal_messages(t['question']),pm.build_astute_finalize_messages(t['question'],'Synthetic internal knowledge.',t['documents'])]
  for m in msgs:
   _,ids=render(tok,m,cfg); lengths['/'.join(cell_key(t))].append(len(ids)); receipt['rendered']+=1
 for k,v in lengths.items(): receipt['lengths'][k]={'n':len(v),'min':min(v),'max':max(v),'mean':sum(v)/len(v)}
 write_json(pathlib.Path(out)/'cpu_gate.json',receipt); return receipt

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--model-key',choices=MODELS,required=True); ap.add_argument('--model',required=True)
 ap.add_argument('--tasks',required=True); ap.add_argument('--out-dir',required=True); ap.add_argument('--mode',choices=['cpu','smoke','full','stub'],required=True)
 ap.add_argument('--methods',default='MADAM,U,ET,AG,ASTUTE'); ap.add_argument('--populations',default='P1,P2,P3'); ap.add_argument('--attention-backend')
 a=ap.parse_args(); process_start=time.time(); out=pathlib.Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
 tasks=[t for t in read_rows(a.tasks) if t['method'] in a.methods.split(',') and t['population'] in a.populations.split(',')]
 if not tasks: raise ValueError('no selected tasks')
 if a.mode in ('smoke','stub'): tasks=select_smoke(tasks)
 cfg=MODELS[a.model_key]
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
 cpu=cpu_gate(tasks,tok,cfg,out)
 cpu.update(tasks_sha256=sha(a.tasks),runner_sha256=sha(__file__),model_key=a.model_key,model_spec=cfg,transformers_version=importlib.metadata.version('transformers'))
 write_json(out/'cpu_gate.json',cpu)
 if a.mode=='cpu': print(json.dumps(cpu)); return
 engine=None
 if a.mode!='stub':
  from vllm.engine.arg_utils import AsyncEngineArgs
  from vllm.engine.async_llm_engine import AsyncLLMEngine
  kw=dict(model=a.model,tensor_parallel_size=1,max_model_len=MAX_MODEL_LEN,max_num_seqs=32,gpu_memory_utilization=.90,enable_prefix_caching=True,trust_remote_code=True)
  if a.attention_backend:
   from vllm.v1.attention.backends.registry import AttentionBackendEnum
   kw['attention_backend']=AttentionBackendEnum[a.attention_backend.upper()]
  engine=AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**kw)); tok=engine.get_tokenizer()
 header={'model_key':a.model_key,'model':a.model,'model_spec':cfg,'mode':a.mode,'tasks_sha256':sha(a.tasks),
  'runner_sha256':sha(__file__),'max_model_len':MAX_MODEL_LEN,'max_tokens':MAX_TOKENS,'max_num_seqs':32,'seed_base':5700,
  'sampling':{'temperature':cfg['temperature'],'top_p':1.,'top_k':0},'selected_items':len(tasks),'selected_cells':dict(collections.Counter('/'.join(cell_key(t)) for t in tasks))}
 manifest_path=out/'stage_manifest.json'
 if manifest_path.exists():
  old=json.loads(manifest_path.read_text())
  if old!=header: raise ValueError('resume manifest mismatch')
 write_json(manifest_path,header)
 try:
  done=asyncio.run(Runner(tasks,out,a.model_key,a.model,a.mode,engine,tok).run())
  done['process_wall_s']=time.time()-process_start
  done['finished_at_unix']=time.time()
  write_json(out/'DONE',done)
 finally:
  if engine is not None:
   try: engine.shutdown()
   except Exception: pass
 print('DONE '+json.dumps(done))
if __name__=='__main__': main()
