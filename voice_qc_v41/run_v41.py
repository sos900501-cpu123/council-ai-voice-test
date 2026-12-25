"""V4.1 paired development trial, native WAV validation, fixed seed and speaker; no F0 postprocess."""
import sys,hashlib,json,time,shutil,subprocess,wave,math
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
root=Path.cwd()
sys.path.insert(0,str(root/'voice_qc_v2'))
from voice_qc import sha,load,track,summarize,profile,inspect,normalize,edit
work=Path('/tmp/female_cpu_v41');work.mkdir()
src=work/'src'
models={'qwen-talker-1.7b-base-BF16.gguf':'7f4567113f3aa07e842fac6d17a10a98cf3d0068c0871ac245ac9befc63affa5','qwen-tokenizer-12hz-BF16.gguf':'cc04d7352ff4cb339435cdccf59cf38e6e92f3cf789bc94a6a1b467093bafa18'}
revision='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
binary=src/'build/qwen-tts'
base,codec=[work/n for n in models]
out=root/'voice_qc_v41_results';out.mkdir()
anchor=root/'r11_results/BF16_PHONETIC.wav'
anchor_text=work/'selected_ref_text.txt'; anchor_text.write_text('곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.',encoding='utf-8')
baseline=root/'voice_qc_v4_results/INDEPENDENT_RAW.wav'
old_report=root/'voice_qc_v4_resume_results/REPORT.json'
protected={anchor:'9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3',baseline:'fbb2c3fe012bd158acb8a8b2cc717332d76a01d6203905f65b92299e46106a23',root/'r12_results/S03_BF16.wav':'cbd517bf741cb42bdce8a2166459865c4806d49e5ae5db26bca222b61d9710b7',root/'r12_results/S04_BF16.wav':'35e1ffe255c5390b835d9f64899c83707d9736f7844dd650fa302dff31ad9b9c',root/'r08_results/S01.wav':'a9f31c9d4c630904fcf00f4d11de2fea6396366540f7ad03f1bb5e5162a0199c',root/'r08_results/S06.wav':'72a54e12566d2d0070ca2910d715366803d1915c7644169e0369f899ddc2fa9d'}
for p,h in protected.items():assert sha(p)==h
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
def synth(name,text):
 p=out/(name+'.wav'); assert not p.exists();start=time.monotonic()
 run([binary,'--model',base,'--codec',codec,'--device','CPU','--lang','Korean','--ref-wav',anchor,'--ref-text',anchor_text,'--seed','5290','--temp','0.72','--sub-temp','0.8','--format','wav24','-o',p],input=text.encode('utf-8'),timeout=240)
 d=info(p);assert d['peak']>1e-5 and not d['clipping_samples']
 return p,dict(d,text=text,seed=5290,temp=.72,sub_temp=.8,anchor_sha256=sha(anchor),elapsed_s=time.monotonic()-start)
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

old=profile(anchor)
# Fixed calibration pool: distinct historic utterances, no current development or held-out text.
# Exclude candidates already flagged by the old profile; retain the old gate in all decisions.
pool=[(anchor,0,None,'selected R11; ASR exact'),(root/'r12_results/S03_BF16.wav',0,4.36,'historical ASR first sentence exact'),(root/'r12_results/S04_BF16.wav',0,5.30,'historical ASR first sentence exact'),(root/'r08_results/S01.wav',0,None,'historical R08 exact ASR'),(root/'r08_results/S06.wav',0,None,'historical R08 exact ASR')]
cal=[];weighted=[]; voiced_count=0;seconds=0
for path,start,end,note in pool:
 m=inspect(path,old,start,end)
 eligible=m['status']=='measured' and not m.get('pitch_review',True) and not m['clip_samples']
 cal.append({'source':str(path.relative_to(root)),'basis':note,'eligible':eligible,'metrics':m})
 if eligible:
  sr,x=load(path);x=x[round(start*sr):None if end is None else round(end*sr)]
  t,f=track(sr,x);v=f[np.isfinite(f)];weighted.append(np.quantile(v,np.linspace(0,1,201)));voiced_count+=len(v);seconds+=len(x)/sr
multi=None
if len(weighted)>=3:
 v=np.concatenate(weighted);multi=summarize(np.arange(len(v))*.01,v)
 multi.update(version='4.1 equal-utterance quantile pool',upper_hz=round(multi['p90_hz']*2**(1.5/12),2),lower_hz=round(multi['p10_hz']*2**(-1.5/12),2),calibration_sources=len(weighted),actual_voiced_frames=voiced_count,calibration_seconds=round(seconds,3))
 multi['reference_high_pct']=round(float(np.mean(v>multi['upper_hz'])*100),2);multi['reference_low_pct']=round(float(np.mean(v<multi['lower_hz'])*100),2)
 multi['voiced_frames_weighted_grid']=multi.pop('voiced_frames');multi.pop('voiced_fraction',None)
report={'scope':'V4.1 research; no voice approval / MASTER','settings':{'seed':5290,'temp':.72,'sub_temp':.8,'anchor_sha256':sha(anchor),'models':models,'source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153'},'frozen_gates':{'development':'exact ASR on every component and join; no clipping; old+multi no pitch_review on join and each; old high reduction >=5 pp; join duration ratio 0.65..1.45; join spread >= 55% of old profile; no waveform pitch edit','holdout':'only if development passes; new text, same settings, no edits; exact ASR and both pitch gates; no clipping; no flattened join'},'old_profile':old,'calibration':cal,'multi_profile':multi,'multi_status':'candidate only' if multi else 'HOLD fewer than 3 eligible utterances','protected':{str(p.relative_to(root)):h for p,h in protected.items()},'stages':{},'paid_api_used':False}
def save():
 for p,h in protected.items():assert sha(p)==h
 (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'MANIFEST.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='MANIFEST.json'},indent=2))
 print(json.dumps(report,ensure_ascii=False),flush=True)
def measure(p,text,trans=None):
 tr=recognize(p) if trans is None else trans
 a=normalize(text)
 return {'audio':info(p),'text':text,'transcript':tr,'errors':edit(a,normalize(tr)),'chars':len(a),'old':inspect(p,old),'multi':inspect(p,multi) if multi else None}
def screen(m):
 return m['errors']==0 and not m['audio']['clipping_samples'] and m['old']['status']=='measured' and not m['old'].get('pitch_review',True) and bool(m['multi']) and not m['multi'].get('pitch_review',True)
def pair(stage,sentences,baseline_m=None):
 result={'parts':[],'decision':'HOLD incomplete'};report['stages'][stage]=result
 parts=[]
 for i,text in enumerate(sentences,1):
  p,gen=synth(stage+'_S'+str(i),text);parts.append(p)
  m=measure(p,text);result['parts'].append({'generation':gen,'measurement':m});save()
 # Exact byte concatenation; no speed/pitch edit, no silent trimming. Boundary gap and naturalness listening review.
 dest=out/(stage+'_JOIN.wav')
 b=[pcm(p) for p in parts]
 with wave.open(str(dest),'wb') as w:w.setnchannels(1);w.setsampwidth(3);w.setframerate(24000);w.writeframes(b''.join(b))
 assert pcm(dest)==b''.join(b)
 result['join_boundary_s']=len(b[0])/72000
 joined=measure(dest,' '.join(sentences)); result['joined']=joined
 checks={'part_screens':all(screen(m['measurement']) for m in result['parts']),'joined_screen':screen(joined),'spread_preserved':joined['old'].get('spread_st',0)>=max(1.5,old['spread_st']*.55),'exact_pcm_concat':True}
 if baseline_m:
  checks['high_reduction_5pp']=baseline_m['old']['high_pct']-joined['old']['high_pct']>=5
  checks['duration_ratio_ok']=.65<=joined['audio']['duration_s']/baseline_m['audio']['duration_s']<=1.45
 result['checks']=checks;result['decision']='PASS acoustic/ASR candidate only' if all(checks.values()) else 'HOLD'
 save()
 return result
try:
 old_q=json.loads(old_report.read_text());assert old_q['pitch']['sha256']==sha(baseline)
 texts=['저녁 노을이 지는 길을 천천히 걸었습니다.','오래도록 기억하고 싶은 순간이었지요.']
 bm=measure(baseline,' '.join(texts),old_q['transcript']);report['development_baseline']=bm;save()
 prepare()
 dev=pair('DEV_SPLIT',texts,bm)
 if dev['decision'].startswith('PASS'):
  pair('HOLDOUT',['새벽 공기는 맑고 서늘했습니다.','작은 창문으로 부드러운 햇살이 들어왔습니다.'])
 else:report['stages']['HOLDOUT']={'decision':'HOLD not generated; development gate failed'}
except Exception as exc:
 report['execution_error']=str(exc);raise
finally:save()
