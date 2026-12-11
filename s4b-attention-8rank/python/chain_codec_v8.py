"""Object snapshots for attention-only replay, with content-addressed tensor storage.

The runtime image is required. The full model/ModelRunner is intentionally excluded.
Only use trusted snapshots produced by this repository (Python pickle).
"""
from pathlib import Path
import pickle,hashlib,os,io,types,threading,json,zlib
import cloudpickle
import torch

class DoneWork:
 def wait(self,*a,**kw):return True
 def is_completed(self):return True
 def synchronize(self):return None

def rebuild(cls,state):
 obj=cls.__new__(cls)
 for k,v in state.items():object.__setattr__(obj,k,v)
 return obj

def new_event():
 e=torch.cuda.Event();e.record();return e

def fields(obj):
 state=dict(vars(obj)) if hasattr(obj,'__dict__') else {}
 for cls in type(obj).__mro__:
  slots=getattr(cls,'__slots__',())
  if isinstance(slots,str):slots=(slots,)
  for n in slots:
   if n not in ('__dict__','__weakref__') and hasattr(obj,n):state[n]=getattr(obj,n)
 return state

class Writer(cloudpickle.CloudPickler):
 def __init__(self,file,directory,*,layer,pool,backend,group_names):
  super().__init__(file,protocol=5)
  self.directory=Path(directory);(self.directory/'blobs').mkdir(parents=True,exist_ok=True)
  self.layer=layer;self.pool=pool;self.backend=backend;self.group_names=group_names
  self.storages={};self.storage_ids={};self.skip=set();self.empty_storages=set();self.saved_bytes=0
  self.main_stream=torch.cuda.current_stream().cuda_stream
  current=layer.layer_id
  # Preserve current layer's owned SWA tensor; other owned layers cannot be read.
  local=pool._swa_global_to_local.get(current,-1)
  for i,t in enumerate(pool.swa_kv_pool.kv_buffer):
   if i!=local:self.skip.add(id(t))
  ratio=int(layer.compress_ratio)
  for r,p in pool.kv_pools.items():
   if r!=ratio:
    for t in p.kv_buffer:self.skip.add(id(t))
  for r,p in pool.index_pools.items():
   if r!=ratio:
    for t in p.index_k_with_scale_buffer:self.skip.add(id(t))
  # Dense materialization workspace is write-before-read scratch, not model state.
  workspace=getattr(backend,'sparse_prefill_workspace',None)
  scratch=getattr(workspace,'_buffer',None)
  if scratch is not None:
   s=scratch.untyped_storage();self.empty_storages.add((s.data_ptr(),s.nbytes(),str(scratch.device)))

 def persistent_id(self,obj):
  if isinstance(obj,torch.Tensor):
   if id(obj) in self.skip:return ('unused_tensor',str(obj.dtype))
   s=obj.untyped_storage();key=(s.data_ptr(),s.nbytes(),str(obj.device))
   if key not in self.storage_ids:self.storage_ids[key]=len(self.storage_ids)
   alias=self.storage_ids[key]
   if key in self.empty_storages:return ('scratch_v2',alias,s.nbytes(),tuple(obj.shape),tuple(obj.stride()),obj.storage_offset(),str(obj.dtype),obj.device.type)
   if key not in self.storages:
    raw=torch.empty(0,dtype=torch.uint8,device=obj.device).set_(s,0,(s.nbytes(),),(1,)).cpu()
    data=raw.numpy().tobytes();sha=hashlib.sha256(data).hexdigest();target=self.directory/'blobs'/(sha+'.json')
    if not target.exists() and not target.with_suffix('.bin').exists():
     chunks=[]
     for start in range(0,len(data),4*1024*1024):
      block=data[start:start+4*1024*1024];digest=hashlib.sha256(block).hexdigest();part=self.directory/'blobs'/(digest+'.z')
      if not part.exists():
       compressed=zlib.compress(block,1);temp=part.with_name(part.name+'.%d.tmp'%os.getpid());temp.write_bytes(compressed)
       try:os.link(temp,part);self.saved_bytes+=len(compressed)
       except FileExistsError:pass
       temp.unlink()
      chunks.append([digest,len(block)])
     temp=target.with_name(target.name+'.%d.tmp'%os.getpid());temp.write_text(json.dumps(dict(bytes=len(data),chunks=chunks)))
     try:os.link(temp,target)
     except FileExistsError:pass
     temp.unlink()
    self.storages[key]=sha
   attrs={k:v for k,v in getattr(obj,'__dict__',{}).items() if v is None or isinstance(v,(bool,str,int,float))}
   return ('tensor_v2',alias,self.storages[key],s.nbytes(),tuple(obj.shape),tuple(obj.stride()),obj.storage_offset(),str(obj.dtype),obj.device.type,attrs)
  if id(obj) in self.group_names:return ('group',self.group_names[id(obj)])
  if isinstance(obj,torch.cuda.Stream):return ('stream',int(obj.cuda_stream),obj.cuda_stream==self.main_stream)
  return None

 def reducer_override(self,obj):
  if obj is self.backend:
   state=fields(obj);runner=obj.model_runner
   state['model_runner']=types.SimpleNamespace(spec_algorithm=runner.spec_algorithm,model_config=types.SimpleNamespace(hf_text_config=runner.model_config.hf_text_config,head_dim=runner.model_config.head_dim))
   return rebuild,(type(obj),state)
  if type(obj).__name__=='ForwardBatch':
   state=fields(obj)
   for name in ['sampling_info','hidden_states','residual','_attn_output','aux_hidden_states_buffer','mm_inputs','engram_history','ngram_embedding_info']:
    if name in state:state[name]=None
   return rebuild,(type(obj),state)
  if obj is self.pool:
   state=fields(obj)
   # All other layer compression state is irrelevant to this isolated invocation.
   for name in ('compress_state_pools','indexer_compress_state_pools'):
    if name in state:state[name]=[v if i==self.layer.layer_id else None for i,v in enumerate(state[name])]
   return rebuild,(type(obj),state)
  if isinstance(obj,torch.cuda.Event):return new_event,()
  if type(obj).__module__.startswith('torch.distributed') and 'Work' in type(obj).__name__:return DoneWork,()
  if isinstance(obj,type(threading.Lock())):return threading.Lock,()
  if type(obj).__name__=='FlashMLASchedMeta':return type(obj),()
  return super().reducer_override(obj)

class Reader(pickle.Unpickler):
 def __init__(self,file,directory,*,device='cuda',groups=None,host_cache=None):
  super().__init__(file);self.directory=Path(directory);self.device=device;self.groups=groups or {};self.storages={};self.streams={};self.host_cache=host_cache if host_cache is not None else {}
 def persistent_load(self,key):
  tag,*a=key
  if tag in ('tensor','tensor_v2'):
   alias=None
   if tag=='tensor_v2':alias,*a=a
   sha,size,shape,stride,offset,dtype,old_device,attrs=a
   where=self.device if old_device=='cuda' else 'cpu';k=(('alias',alias) if tag=='tensor_v2' else ('legacy-sha',sha),where)
   if k not in self.storages:
    if sha not in self.host_cache:
     file=self.directory/'blobs'/(sha+'.bin')
     if size==0:raw=torch.empty(0,dtype=torch.uint8,device='cpu')
     elif file.exists():raw=torch.from_file(str(file),shared=False,size=size,dtype=torch.uint8,device='cpu').clone()
     else:
      parts=json.loads(file.with_suffix('.json').read_bytes())['chunks']
      data=bytearray().join(zlib.decompress((self.directory/'blobs'/(digest+'.z')).read_bytes()) for digest,n in parts)
      raw=torch.frombuffer(data,dtype=torch.uint8)
     self.host_cache[sha]=raw
    raw=self.host_cache[sha]
    if where!='cpu':
     target=torch.empty(size,dtype=torch.uint8,device=where)
     for start in range(0,size,64*1024**2):target[start:start+64*1024**2].copy_(raw[start:start+64*1024**2])
     self.storages[k]=target
    else:self.storages[k]=raw.clone()
   result=self.storages[k].view(getattr(torch,dtype.removeprefix('torch.'))).as_strided(shape,stride,offset)
   for n,v in attrs.items():setattr(result,n,v)
   return result
  if tag=='unused_tensor':return torch.empty(0,dtype=getattr(torch,a[0].removeprefix('torch.')),device=self.device)
  if tag=='scratch_v2':
   alias,size,shape,stride,offset,dtype,old_device=a;where=self.device if old_device=='cuda' else 'cpu';k=(('alias',alias),where)
   if k not in self.storages:self.storages[k]=torch.empty(size,dtype=torch.uint8,device=where)
   return self.storages[k].view(getattr(torch,dtype.removeprefix('torch.'))).as_strided(shape,stride,offset)
  if tag=='scratch_tensor':
   shape,stride,dtype,old_device=a;return torch.empty_strided(shape,stride,dtype=getattr(torch,dtype.removeprefix('torch.')),device=self.device if old_device=='cuda' else 'cpu')
  if tag=='group':return self.groups[a[0]]
  if tag=='stream':
   identity,main=a
   if identity not in self.streams:self.streams[identity]=torch.cuda.current_stream() if main else torch.cuda.Stream()
   return self.streams[identity]
  raise ValueError(key)

def dump(value,path,directory,**kw):
 with Path(path).open('wb') as stream:
  writer=Writer(stream,directory,**kw);writer.dump(value)
 return dict(bytes_new=writer.saved_bytes,storages=len(writer.storages))

def load(path,directory,**kw):
 with Path(path).open('rb') as stream:return Reader(stream,directory,**kw).load()

def functional_state(layer,pool,backend):
 current=layer.layer_id;ratio=int(layer.compress_ratio);local=pool._swa_global_to_local.get(current,-1)
 core=backend.forward_metadata.core_attn_metadata
 selection={n:getattr(core,n) for n in ['c%d_sparse_raw_indices'%ratio,'c%d_sparse_page_indices'%ratio,'c%d_sparse_topk_lengths'%ratio] if hasattr(core,n)}
 return dict(swa=[t for i,t in enumerate(pool.swa_kv_pool.kv_buffer) if i==local],kv={r:p.kv_buffer for r,p in pool.kv_pools.items() if r==ratio},index={r:p.index_k_with_scale_buffer for r,p in pool.index_pools.items() if r==ratio},compression_state=pool.compress_state_pools[current],selection=selection,candidates=backend.forward_metadata.candidate_metadata)
