"""V4.2 long reference conditioning; paired comparison, no F0 postprocess."""
import sys,hashlib,json,time,shutil,subprocess,wave,math
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
root=Path.cwd()
sys.path.insert(0,str(root/'voice_qc_v2'))
from voice_qc import sha,load,track,summarize,profile,inspect,normalize,edit
work=Path('/tmp/female_cpu_v42');work.mkdir()
src=work/'src'
models={'qwen-talker-1.7b-base-BF16.gguf':'7f4567113f3aa07e842fac6d17a10a98cf3d0068c0871ac245ac9befc63affa5','qwen-tokenizer-12hz-BF16.gguf':'cc04d7352ff4cb339435cdccf59cf38e6e92f3cf789bc94a6a1b467093bafa18'}
revision='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
binary=src/'build/qwen-tts'
base,codec=[work/n for n in models]
out=root/'voice_qc_v42_results';out.mkdir()
anchor=root/'r11_results/BF16_PHONETIC.wav'
anchor_text=work/'selected_ref_text.txt'; anchor_text.write_text('곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.',encoding='utf-8')
baseline=root/'voice_qc_v4_results/INDEPENDENT_RAW.wav'
old_report=root/'voice_qc_v4_resume_results/REPORT.json'
protected={anchor:'9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3',baseline:'fbb2c3fe012bd158acb8a8b2cc717332d76a01d6203905f65b92299e46106a23',root/'r12_results/S03_BF16.wav':'cbd517bf741cb42bdce8a2166459865c4806d49e5ae5db26bca222b61d9710b7',root/'r12_results/S04_BF16.wav':'35e1ffe255c5390b835d9f64899c83707d9736f7844dd650fa302dff31ad9b9c',root/'r08_results/S01.wav':'a9f31c9d4c630904fcf00f4d11de2fea6396366540f7ad03f1bb5e5162a0199c',root/'r08_results/S06.wav':'72a54e12566d2d0070ca2910d715366803d1915c7644169e0369f899ddc2fa9d'}
for p,h in protected.items():assert sha(p)==h
prior_report=root/'voice_qc_v41_results/REPORT.json'
assert sha(prior_report)=='ff2708c18b9d9c32693ff817cb7b83f05ae049336ee3050030a92297ca675c47'
protected[prior_report]=sha(prior_report)
# Stream model hashes rather than loading multi-GB weights into memory.
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(a,**kw):
 print('RUN',a,flush=True);return subprocess.run(list(map(str,a)),check=True,**kw)
def pcm(path):
 with wave.open(str(path),'rb') as w:
  assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getcomptype())==(1,3,24000,'NONE')
  n=w.getnframes();b=w.readframes(n)
 assert len(b)==n*3 and n>4800
 return b
def info(path):
 b=pcm(path);a=np.frombuffer(b,dtype=np.uint8).reshape(-1,3).astype(np.int32)
 x=((a[:,0]|a[:,1]<<8|a[:,2]<<16)^0x800000)-0x800000
 return {'duration_s':len(x)/24000,'sample_rate':24000,'channels':1,'bit_depth':24,'frames':len(x),'peak':float(np.max(np.abs(x)))/8388608,'clipping_samples':int(np.sum((x<=-8388608)|(x>=8388607))),'sha256':sha(path)}

def synth(name,text,reference,reftext):
 p=out/(name+'.wav');assert not p.exists();start=time.monotonic()
 run([binary,'--model',base,'--codec',codec,'--device','CPU','--lang','Korean','--ref-wav',reference,'--ref-text',reftext,'--seed','5290','--temp','0.72','--sub-temp','0.8','--format','wav24','-o',p],input=text.encode('utf-8'),timeout=240)
 d=info(p);assert d['peak']>1e-5 and not d['clipping_samples']
 return p,dict(d,text=text,seed=5290,temp=.72,sub_temp=.8,anchor_sha256=sha(reference),elapsed_s=time.monotonic()-start)
engine_ready=False
engine_preparation_attempted=False
def prepare():
 global engine_ready,engine_preparation_attempted
 if engine_ready:return
 if engine_preparation_attempted:raise RuntimeError("previous build/download failure; no repeated infrastructure setup")
 engine_preparation_attempted=True
 run(['git','clone','--recurse-submodules','https://github.com/ServeurpersoCom/qwentts.cpp.git',src])
 run(['git','-C',src,'checkout','--detach','f7e9ad57e01b2fb6a3f55785d683e09a19cc0153'])
 run(['git','-C',src,'submodule','update','--init','--recursive'])
 run(['cmake','-S',src,'-B',src/'build','-DCMAKE_BUILD_TYPE=Release','-DGGML_BLAS=OFF','-DGGML_CUDA=OFF','-DGGML_VULKAN=OFF'])
 run(['cmake','--build',src/'build','--config','Release','-j','4'])
 assert shutil.disk_usage(work).free>5_000_000_000
 for n,h in models.items():
  p=work/n;run(['curl','-fL','--silent','--show-error','-o',p,'https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/'+revision+'/'+n])
  assert p.read_bytes()[:4]==b'GGUF' if p.stat().st_size<4096 else p.open('rb').read(4)==b'GGUF'
  assert sha(p)==h
 engine_ready=True
whisper=None
def recognize(path):
 global whisper
 if whisper is None:whisper=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=4)
 with wave.open(str(path),'rb') as f:
  assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,3,24000)
  b=np.frombuffer(f.readframes(f.getnframes()),dtype=np.uint8).reshape(-1,3).astype(np.int32)
 pcm=b[:,0]|(b[:,1]<<8)|(b[:,2]<<16);pcm=(pcm^0x800000)-0x800000
 audio=resample_poly(pcm.astype(np.float32)/8388608,2,3).astype(np.float32)
 s,_=whisper.transcribe(audio,language='ko',beam_size=5,condition_on_previous_text=False)
 return ' '.join(x.text for x in s)


old=profile(anchor);previous=json.loads(prior_report.read_text());multi=previous['multi_profile']
assert multi and previous['old_profile']==old
report={'scope':'V4.2 research; no MASTER; long reference conditioning, not direct pitch command','previous_report_sha256':sha(prior_report),'settings':{'seed':5290,'temp':.72,'sub_temp':.8,'models':models,'source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153'},'old_profile':old,'multi_profile':multi,'refs':[],'stages':{},'protected':{str(p.relative_to(root)):h for p,h in protected.items()},'frozen_gates':{'reference':'exact ASR; both pitch gates; no clipping; primary BF16 coherent composite, fallback existing R08 S01 only if reference screen fails (Q8 origin documented)','development':'same old baseline text & settings, one TTS only; exact ASR; both pitch gates; >=5pp reduction old high; duration 0.65..1.45; spread >=55% old; jump <=baseline+2pp; no clipping','holdout':'one fresh full paragraph only if development passes; same reference/settings; exact ASR, both pitch gates, spread, no clip, jump <= development baseline+2pp; no correction'},'paid_api_used':False}
def save():
 for p,h in protected.items():assert sha(p)==h
 (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'MANIFEST.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='MANIFEST.json'},indent=2))
 print(json.dumps(report,ensure_ascii=False),flush=True)
def measure(p,text,trans=None):
 tr=recognize(p) if trans is None else trans
 a=normalize(text)
 return {'audio':info(p),'text':text,'transcript':tr,'errors':edit(a,normalize(tr)),'chars':len(a),'old':inspect(p,old),'multi':inspect(p,multi)}
def screen(m):
 return m['errors']==0 and not m['audio']['clipping_samples'] and m['old']['status']=='measured' and not m['old'].get('pitch_review',True) and not m['multi'].get('pitch_review',True)
def assess(m,bm=None):
 checks={'dual_screen':screen(m),'spread_preserved':m['old'].get('spread_st',0)>=max(1.5,old['spread_st']*.55),'jump_bounded':m['old'].get('jump_pct',999)<=previous['development_baseline']['old']['jump_pct']+2}
 if bm:
  checks['high_reduction_5pp']=bm['old']['high_pct']-m['old']['high_pct']>=5
  checks['duration_ratio_ok']=.65<=m['audio']['duration_s']/bm['audio']['duration_s']<=1.45
 return checks
try:
 # exact PCM extraction from clean first sentence + selected anchor sentence; cut in near-silent gap.
 first=root/'r12_results/S03_BF16.wav';b1=pcm(first)[:round(4.36*24000)*3]; b2=pcm(anchor)
 _,x=load(first);cut=round(4.36*24000);guard=x[cut-1200:cut+1200]
 assert np.max(np.abs(guard))<.002,'cut not in quiet boundary'
 ref=out/'LONG_BF16_REFERENCE.wav'
 with wave.open(str(ref),'wb') as w:w.setnchannels(1);w.setsampwidth(3);w.setframerate(24000);w.writeframes(b1+b2)
 assert pcm(ref)==b1+b2
 rt='우리는 때로 소중한 순간을 너무 쉽게 지나칩니다. 곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.'
 m=measure(ref,rt);report['refs'].append({'type':'BF16 same voice composite; first sentence exact slice + selected anchor exact PCM','cut_s':4.36,'boundary_abs_peak':float(np.max(np.abs(guard))),'measurement':m,'pass':screen(m),'source_precision':'BF16'})
 if not screen(m):
  ref=root/'r08_results/S01.wav';rt='상주시의 아침은 조용한 강물처럼 흘러갑니다. 오래된 골목마다 지난 시간의 흔적이 남아 있습니다.'
  m=measure(ref,rt);report['refs'].append({'type':'fallback coherent existing same synthetic voice lineage, exact earlier ASR; source Q8, output BF16','measurement':m,'pass':screen(m),'source_precision':'Q8'})
 report['chosen_reference']={'path':str(ref.relative_to(root)),'sha256':sha(ref),'text':rt} if screen(m) else None
 txt='저녁 노을이 지는 길을 천천히 걸었습니다. 오래도록 기억하고 싶은 순간이었지요.'
 bm=measure(baseline,txt,previous['development_baseline']['transcript'])
 report['development_baseline']=bm;save()
 if report['chosen_reference']:
  rf=work/'long_ref_text.txt';rf.write_text(rt,encoding='utf-8')
  prepare()
  p,g=synth('DEV_LONGREF',txt,ref,rf)
  cm=measure(p,txt);checks=assess(cm,bm);ok=all(checks.values())
  report['stages']['DEV']={'generation':g,'measurement':cm,'checks':checks,'decision':'PASS acoustic/ASR candidate only' if ok else 'HOLD'}
  save()
  if ok:
   ht='새벽 공기는 맑고 서늘했습니다. 작은 창문으로 부드러운 햇살이 들어왔습니다.'
   p,g=synth('HOLDOUT_LONGREF',ht,ref,rf);hm=measure(p,ht);checks=assess(hm);report['stages']['HOLDOUT']={'generation':g,'measurement':hm,'checks':checks,'decision':'PASS acoustic/ASR candidate only' if all(checks.values()) else 'HOLD'}
  else:report['stages']['HOLDOUT']={'decision':'HOLD not generated; development gate failed'}
 else:report['stages']['DEV']={'decision':'HOLD no qualified reference'}
except Exception as e:
 report['execution_error']=str(e);raise
finally:save()
