"""Replay one frozen attention invocation on the original CP8 topology."""
from pathlib import Path
import argparse,json,os,sys,time,statistics,traceback,gc
from stage_chain_runtime import require_chain_module
parser=argparse.ArgumentParser()
parser.add_argument('--repository',required=True)
parser.add_argument('--case',default='length-4096-v6/layer0')
parser.add_argument('--suite',action='store_true')
parser.add_argument('--warmup',type=int,default=0)
parser.add_argument('--repeats',type=int,default=1)
parser.add_argument('--output',default='prototype-replay')
parser.add_argument('--result-root',type=Path,required=True,
                    help='Directory for new replay records')
args=parser.parse_args();repo=Path(args.repository).resolve()
source_root=Path(__file__).resolve().parents[1]
if args.warmup < 0 or args.repeats < 1:
 parser.error('warmup must be nonnegative and repeats must be positive')
if Path(args.output).name != args.output or args.output in ('', '.', '..'):
 parser.error('output must be a single new run name')
rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
if world != 8:
 parser.error('The captured attention chain requires eight ranks')
if args.suite:
 rows=json.loads((repo/'case-manifest.json').read_bytes())['rows']
 case_names=[f"length-{row['length']}-v6/layer{row['layer']}" for row in rows]
else:
 case_names=[args.case]
if args.suite and os.getenv('CP8_CASES'):
 case_names=os.environ['CP8_CASES'].split(',')
if os.getenv('CP8_SHARDS'):
 case_names=case_names[int(os.environ['CP8_SHARD'])::int(os.environ['CP8_SHARDS'])]
case=repo/'cases'/case_names[0]/('rank%d'%rank)
metadata=json.loads((case/'metadata.json').read_bytes())
env_file=os.environ.get('FLASHMLA_REPLAY_ENV_FILE')
if env_file is None:
 parser.error('Use run_case.sh to prepare portable replay controls')
overrides=json.loads(Path(env_file).read_bytes())
excluded={
 'NCCL_TOPO_FILE', 'NCCL_NET_PLUGIN', 'NCCL_IB_HCA', 'NCCL_SOCKET_IFNAME',
 'SCNET_C1_ROUTE_DIR', 'SCNET_SEVEN_ROOT',
}
for key in excluded:
 os.environ.pop(key,None)
for key,value in metadata['environment'].items():
 if key in excluded or key in overrides:
  continue
 if value.startswith('/') and key!='HIP_PATH':
  raise ValueError(f'Unexpected captured path for {key}: {value}')
 os.environ[key]=value
os.environ.update(overrides)
devices=os.environ['FLASHMLA_REPLAY_DEVICES'].split(',')
os.environ.update(
 OMP_NUM_THREADS='1', SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS='1',
 ROCR_VISIBLE_DEVICES=devices[int(os.environ['LOCAL_RANK'])],
 HIP_VISIBLE_DEVICES='0', CUDA_VISIBLE_DEVICES='0',
 SGLANG_HOST_IP='127.0.0.1', NCCL_SOCKET_IFNAME='lo', NCCL_IB_DISABLE='1',
 NCCL_NET='Socket',
)
staged_root=Path(env_file).resolve().parent
staged_vendor=staged_root/'vendor'
source_identity=json.loads((staged_root/'chain-source-identity.json').read_bytes())
sys.path[:0]=[str(staged_root/'overlay'),str(staged_vendor),
              str(source_root/'python'),str(source_root/'src'),str(repo/'python')]
import torch,cloudpickle
torch.set_num_threads(1);torch.cuda.set_device(0)
allowed=sorted(os.sched_getaffinity(0))
if len(allowed)>=2*world:os.sched_setaffinity(0,allowed[2*rank:2*rank+2])
def allocation_probe(stage):
 print('PROBE_BEGIN',rank,stage,torch.cuda.mem_get_info(),flush=True)
 t=torch.empty(256*1024**2,dtype=torch.uint8,device='cuda');t.fill_(5);torch.cuda.synchronize();del t;torch.cuda.empty_cache()
 print('PROBE_OK',rank,stage,flush=True)
import subchain_entry  # Install the same retained import transformations as P.
runtime=cloudpickle.loads((case/'runtime.pkl').read_bytes())
from sglang.srt.runtime_context import get_context,get_parallel
ctx=get_context();ctx.set_server_args(runtime['server_args']);get_parallel()._stamp.update(runtime['parallel'])
from sglang.srt.distributed.parallel_state import init_distributed_environment,initialize_model_parallel
# The extracted CP8 / attention-TP1 chain never calls a custom TP all-reduce.
# Do not construct unused MoE/TP peer-IPC scratch alongside the live D service.
from sglang.srt.distributed.parallel_state import set_custom_all_reduce,set_custom_all_reduce_backend
set_custom_all_reduce(False);set_custom_all_reduce_backend('off')
init_distributed_environment(world_size=world,rank=rank,local_rank=0,backend='nccl',timeout=180)
initialize_model_parallel(backend='nccl')
torch.cuda.set_device(0)
# Match the live service's order: BLAS handles exist before KV buffers fill HBM.
# The Full compressor uses Torch's CP all-gather, whose communicator is lazy.
# Materialize its transport before restoring the large KV/Indexer arenas.
print('CP_PRIME_BEGIN',rank,flush=True)
torch.distributed.barrier()
cp=get_parallel().attn_cp_group
small=torch.ones(1,device='cuda')
gathered=torch.empty(world,device='cuda')
torch.distributed.all_gather_into_tensor(gathered,small,group=cp.device_group)
torch.cuda.synchronize();del small,gathered
print('CP_PRIME_DONE',rank,torch.cuda.mem_get_info(),flush=True)
print('BLAS_PRIME_BEGIN',rank,torch.cuda.mem_get_info(),flush=True)
with torch.inference_mode():
 for dtype in [torch.bfloat16,torch.float32]:
  a=torch.ones((32,32),dtype=dtype,device='cuda');b=a@a;torch.cuda.synchronize();del a,b
torch.cuda.empty_cache()
print('BLAS_PRIME_DONE',rank,torch.cuda.mem_get_info(),flush=True)
print('PHYSICAL_GPU',rank,os.environ['ROCR_VISIBLE_DEVICES'],'visible_count',torch.cuda.device_count(),flush=True)
print('READY',rank,'device',torch.cuda.current_device(),'free_total',torch.cuda.mem_get_info(),flush=True)
groups={n:getattr(get_parallel(),n) for n in runtime['group_names']}
import chain_codec_v8 as chain_codec
import attention_chain
_find_class=chain_codec.Reader.find_class
def local_device(kind,index=None):
 return torch.device('cuda',torch.cuda.current_device()) if kind=='cuda' else torch.device(kind,index)
def find_class(self,module,name):
 return local_device if module=='torch' and name=='device' else _find_class(self,module,name)
chain_codec.Reader.find_class=find_class
from sglang.srt.model_executor.forward_context import ForwardContext,forward_context
import subchain_runtime as control
plan=control.spec();flash=control.plugin('FLASHMLA-R20',plan)
flash.library(dict(plan['flashmla_r20'],allow_library_load=True,library_ack=None),torch.device('cuda',torch.cuda.current_device()))
native_flash_invoke=flash.invoke
tail=None
source_flash_calls=0
def count_source_flash(spec, values):
 global source_flash_calls
 if use_pack and cp8_r4.angular_input is not None and values["indices"].shape[-1]==pack_width:
  result=cp8_r4.flash_to_woa(native_flash_invoke,spec,values,fusion.audit)
 else:
  result=native_flash_invoke(spec, values)
 if os.getenv("CP8_PACK_CHECK") and i == args.warmup:
  cp8_r4.pending=(native_flash_invoke,spec,values,result)
 if tail is not None:
  # The packed path returns a handle. Probe native attention twice on the
  # identical tensors, leaving its outputs out of the actual model path.
  probe=native_flash_invoke(spec,values) if os.getenv("CP8_R8_TRACE")=="tail" else result
  tail.check(values,probe)
  again=native_flash_invoke(spec,values)
  tail.data['same_input']=[int((a!=b).sum()) for a,b in zip(probe,again)]
  tail.data['row_delta']=(probe[0].float()-tail.first['attention'].float()).abs().flatten(1).amax(1).tolist()
  if os.getenv("CP8_R8_TRACE")=="tail":
   tail.data['same_rows']=(probe[0]!=again[0]).flatten(1).any(1).tolist()
 source_flash_calls+=1
 return result
flash.invoke=count_source_flash
flash.setup()
dg=control.plugin('DG-THREE',plan)
import r14_attention_live_entry as scores
scores.compute_score=dg.wrap_score(scores.compute_score)
import cp8_r5
scores.compute_score=cp8_r5.wrap(scores.compute_score,dg,plan['three'])
outdir=args.result_root / args.output
if rank == 0:
 outdir.mkdir(parents=True,exist_ok=False)
torch.distributed.barrier()
records=[]
from compare_state import compare
import cp8_fusion as fusion
import cp8_query
import cp8_r4
import hashlib
pack_library=Path(cp8_r4.__file__).resolve().parents[2]/'build/libcp8_pack.so'
pack_sha=hashlib.sha256(pack_library.read_bytes()).hexdigest() if pack_library.exists() else None
order_sha={name:hashlib.sha256(path.read_bytes()).hexdigest()
           for name in ('csa','replay')
           if (path:=pack_library.with_name(f'libcp8_{name}.so')).exists()}
if os.getenv("CP8_TUNE_MM") or set(os.getenv('CP8_PAIR', fusion.variant).split(',')) & {'r3','r3cp','r3q','r3final','r4','r4pipe','r4pack','r5','r5csa','r6','r6final','r7','r8'}:
 import cp8_tune
 cp8_tune.install()
variants=os.getenv('CP8_PAIR',fusion.variant).split(',')
import cp8_r6
if os.getenv('CP8_R6_TILES'):
 import cp8_r6_tiles
 cp8_r6_tiles.install()
if os.getenv('CP8_R6_SCREEN') or {'r6','r6final','r7','r8'}.intersection(variants):
 cp8_r6.install()
import cp8_r7
r8_run='r8' in variants
uses_r7='r7' in variants or r8_run
if uses_r7:
 cp8_r7.install(scores,dg,plan["three"])
if os.getenv("CP8_R8_BANDS"):
 from cp8_r8_trace import bands
 bands()
if r8_run:
 import cp8_r8
 if variants not in (['r7','r8'],['baseline','r8'],['r8']):
  parser.error('use r7,r8 or baseline,r8 for R8 pairs')
 cp8_r8.install()
if set(variants) & {'r3','r3cp','r3q'} and not os.getenv("CP8_REJECTED_DIAGNOSTIC"):
 parser.error("Discarded small WqA trials require CP8_REJECTED_DIAGNOSTIC=1. Use r3safe.")
if 'r7control' in variants and (variants!=['r7control','r7'] or not os.getenv('CP8_R7_BAND')):
 parser.error('r7control is only for a paired R7 band experiment')
if len(variants)>1 and (variants[0] not in ('baseline','bfwide','r2paired','r3','r3final','r4','r5','r6final','r7control','r7') or not args.warmup):
 parser.error('paired runs require baseline or bfwide first and at least one warm-up')
try:
 default_warmup=args.warmup
 keep_cache=os.getenv('CP8_R7_KEEP_CACHE')=='1'
 for index,case_name in enumerate(case_names):
  args.warmup=max(default_warmup,int(os.getenv('CP8_FIRST_WARM','0'))) if index==0 else default_warmup
  case=repo/'cases'/case_name/('rank%d'%rank);host_cache={}
  paired={name:[] for name in variants}
  if os.getenv('CP8_TAIL'):
   from cp8_r4 import Tail
   tail=Tail()
   by_variant={v:Tail() for v in variants} if os.getenv('CP8_R8_SEPARATE')=='1' else {}
  for ordinal in range((args.warmup+args.repeats)*len(variants)):
   i,slot=divmod(ordinal,len(variants))
   label=variants[(slot+i)%len(variants)]
   if tail is not None and by_variant:
    tail=by_variant[label]
   fusion.variant='r2paired' if label=='r2control' else label
   cp8_r7.begin('r7' if label=='r8' else label)
   if r8_run:
    cp8_r8.begin(label)
   cp8_r6.enabled=label in ('r6','r6final','r7','r7control','r8')
   cp8_r6.final=label in ('r6final','r7','r7control','r8')
   cp8_r6.hits=[]
   round5=label in ('r5','r5csa') or cp8_r6.enabled
   cp8_r5.enabled=label=='r5' or cp8_r6.enabled
   cp8_r5.hits=0
   use_pack=cp8_r4.begin('r4' if round5 else label,case_name)
   pack_width=128
   if round5 and case_name.endswith(('/layer2','/layer3')):
    use_pack=True
    pack_width=640
   if cp8_r4.mode in ('r4pipe','r4pack','r4','r4topk'):
    fusion.variant='r3final'
   fusion.audit=i==0
   fusion.hits=0
   cp8_query.hits=0
   fusion.small_hits=fusion.overlap_hits=0
   records=paired[label]
   print('LOADING',case_name,rank,i,'current_device',torch.cuda.current_device(),flush=True)
   import sglang.srt.models.deepseek_v4 as model
   for name in ['_FREQS_CIS_TO_COS_SIN','_fused_qnorm_rope_cos_sin_cache']:
    cache=getattr(model,name,None)
    if isinstance(cache,dict):cache.clear()
   gc.collect()
   state=chain_codec.load(case/'input.pkl',repo,device='cuda',groups=groups,host_cache=host_cache)
   if i==0:
    layer=state['layer'];backend=state['backend']
    if r8_run:
     cp8_r8.bind(layer)
     if os.getenv('CP8_R8_CPG')=='1':
      import cp8_r8_cpg
      cp8_r8_cpg.install()
     if os.getenv('CP8_R8_READ')=='1':
      import cp8_r8_read
      cp8_r8_read.install(backend)
     if os.getenv("CP8_R8_SWA")=="early":
      import cp8_r8_prefetch
      cp8_r8_prefetch.install(layer,backend)
    model_modules={name:require_chain_module(value,staged_vendor) for name,value in (
      ('layer',layer),('backend',backend),('pool',backend.token_to_kv_pool),
      ('wo_a',layer.wo_a),('wo_b',layer.wo_b),('compressor',layer.compressor),
      ('indexer',layer.indexer)) if value is not None}
    del layer,backend
   reference=torch.load(case/'expected.pt',map_location='cuda',weights_only=True)
   torch.cuda.synchronize();torch.distributed.barrier()
   start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
   if uses_r7:
    torch.cuda.reset_peak_memory_stats()
    live_before=torch.cuda.memory_allocated()
   flash_calls_before=source_flash_calls
   if os.getenv('CP8_R8_EDGES'):
    import cp8_r8_edges
    cp8_r8_edges.start(state,flash,scores)
   if os.getenv('CP8_PROFILE'):
    import cp8_r3
    cp8_r3.profile(state['layer'],state['backend'],flash,scores)
   start.record();wall=time.perf_counter()
   with torch.inference_mode(),forward_context(ForwardContext(state['backend'])):
    if os.getenv('CP8_R7_KV') and i==args.warmup:
     from cp8_r7_kv import trace as kv_trace
     result,kv_records=kv_trace(attention_chain.run,state)
     (outdir/(case_name.replace('/','-')+'-'+label+'-rank%d.kv'%rank)).write_text(
         json.dumps(kv_records,indent=2))
    elif os.getenv('CP8_R8_DEVICE') and i==args.warmup:
     from cp8_r8_trace import device_profile
     result=device_profile(attention_chain.run,state,outdir,case_name,rank)
    elif os.getenv('CP8_R7_CPU') and i==args.warmup:
     import cProfile
     host_prof=cProfile.Profile()
     result=host_prof.runcall(attention_chain.run,state)
     host_prof.dump_stats(str(outdir/(case_name.replace('/','-')+'-'+label+'-rank%d.prof'%rank)))
    elif os.getenv('CP8_TRACE') and i==args.warmup:
     from cp8_trace import trace
     result=trace(attention_chain.run,state,outdir,case_name,rank)
    else:
     result=attention_chain.run(state)
   end.record();torch.cuda.synchronize();wall_ms=(time.perf_counter()-wall)*1000
   if uses_r7:
    live_peak=torch.cuda.max_memory_allocated()
   if not isinstance(result,torch.Tensor):result=result.x
   delta=(result.float()-reference.float()).abs()
   records.append(dict(iteration=i,warm=i<args.warmup,bitwise_equal=bool(torch.equal(result.contiguous().view(torch.uint8),reference.contiguous().view(torch.uint8))),max_abs=float(delta.max()),finite=bool(torch.isfinite(result).all()),shape=list(result.shape),gpu_event_ms=start.elapsed_time(end),wall_ms=wall_ms))
   records[-1]['source_flashmla_calls']=source_flash_calls-flash_calls_before
   if os.getenv("CP8_R8_TRACE")=="repeat" and i==0:
    import cp8_r8_repeat
    records[-1]['csa_repeats']=cp8_r8_repeat.take()
   if os.getenv('CP8_R8_EDGES'):
    records[-1]['r8_edges']=cp8_r8_edges.rows(start,wall)
   if tail is not None:
    tail.capture('output',result)
    records[-1]['tail']=tail.data.copy()
   if os.getenv('CP8_PROFILE'):
    records[-1]['stages']=[(name,a.elapsed_time(b),stream) for name,a,b,stream in cp8_r3.events]
   records[-1].update(variant=label,hits=fusion.hits,q_hits=cp8_query.hits)
   records[-1].update(linears=fusion.small_hits,overlap=fusion.overlap_hits)
   records[-1]['pipe_tiles']=cp8_r4.tiles
   records[-1]['score_hits']=cp8_r5.hits
   records[-1]['r6_hits']=cp8_r6.hits
   records[-1]['r7_hits']=cp8_r7.hits
   records[-1]['r7_workspace_bytes']=sum(x.numel()*x.element_size() for x in cp8_r7.workspace.values())
   if r8_run:
    records[-1].update(r8_hits=cp8_r8.hits,slot=slot)
   if uses_r7:
    records[-1].update(torch_peak_bytes=live_peak,torch_before_bytes=live_before)
   records[-1]['r6_tuned']=(cp8_r6.tuned or cp8_r6.final) and cp8_r6.enabled
   assert cp8_r4.prepared is None
   records[-1]['packed']=cp8_r4.pack_hits
   records[-1]['csa_pack']=cp8_r4.pack_hits if pack_width==640 else 0
   records[-1]['topk_hits']=cp8_r4.topk_hits
   if len(variants)>1:
    if slot==0:
     first=result.detach().clone()
    records[-1]['equal_to_first']=torch.equal(first,result)
    records[-1]['delta_to_first']=float((first.float()-result.float()).abs().max())
    if os.getenv('CP8_R7_ROWS')=='1':
     batch=state["batch"]
     cache=getattr(state["backend"].forward_metadata,"sparse_prefill_cache",None)
     actual=getattr(cache,"real_query_seq_lens",None)
     extents=getattr(batch,"extend_seq_lens_cpu",None)
     if actual is not None:
      real=int(actual.sum())
      source="cache"
     elif extents is not None and len(extents)==1 and batch.forward_mode.is_context_parallel_extend():
      real=(int(extents[0])+7-rank)//8
      source="cp"
     else:
      real=len(result)
      source="all"
     if not 0<=real<=len(result):
      real=len(result)
      source="all"
     records[-1].update(real_rows=real,row_source=source)
     for key,diff in (("capture",delta),("pair",(first.float()-result.float()).abs())):
      records[-1][key+"_real"]=float(diff[:real].max()) if real else 0.
      records[-1][key+"_pad"]=float(diff[real:].max()) if real<len(result) else 0.
     del diff,cache,actual,batch
    if slot==len(variants)-1: del first
   if i==0 or i==args.warmup+args.repeats-1:
    expected_state=chain_codec.load(case/'expected_state.pkl',repo,device='cpu',groups=groups)
    actual_state=chain_codec.functional_state(state['layer'],state['backend'].token_to_kv_pool,state['backend'])
    records[-1]['persistent_state']=compare(actual_state,expected_state)
    del expected_state,actual_state
   print('RESULT',case_name,rank,records[-1],flush=True)
   del state,result,reference,delta;gc.collect()
   if not keep_cache:
    torch.cuda.empty_cache()
  cp8_r7.workspace.clear()
  if r8_run and os.getenv("CP8_R8_FRONT"):
   import cp8_r8_graph
   cp8_r8_graph.programs.clear()
  if keep_cache:
   torch.cuda.empty_cache()
  result_file=outdir/(case_name.replace('/','--')+'--rank%d.json'%rank)
  result_file.write_text(json.dumps(dict(rank=rank,case=case_name,records=paired[variants[0]],
      candidates={k:paired[k] for k in variants[1:]},
      flashmla_library_sha256=plan['flashmla_r20']['library_sha256'],
      pack_library_sha256=pack_sha,
      order_sha256=order_sha,
      flashmla_source_revision=plan['flashmla_r20']['source_revision'],
      indexer_score_sha256=plan['three']['hash']['score.so'],
      r7_libraries=cp8_r7.hashes, r7_options=cp8_r7.options,
      **(cp8_r8.metadata() if r8_run else {}),
      chain_source=source_identity,chain_modules=model_modules),indent=2))
 torch.distributed.barrier()
finally:
 torch.distributed.destroy_process_group()
