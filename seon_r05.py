import sys,os,json,time,hashlib,subprocess,tempfile,traceback,shutil,importlib.metadata as md
from pathlib import Path
root=Path.cwd();out=root/'seon_r05_results';out.mkdir()
work=Path(tempfile.mkdtemp(prefix='seon_r05_'))
sys.path[:0]=[str(root/'voice_qc_v2'),str(root/'voice_qc_v44')]
from voice_qc import profile,inspect,normalize,edit,load
from engine import read_pcm,POLICY
import numpy as np,parselmouth
from scipy.signal import resample_poly,welch
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(a,**kw):print('RUN',a,flush=True);return subprocess.run(list(map(str,a)),check=True,**kw)
r03dir=root/'voice_tech_recovery_r03_retry_results';r04dir=root/'voice_tech_recovery_r04_results'
r03file=r03dir/'REPORT.json';r04file=r04dir/'REPORT.json'
assert sha(r03file)=='812e64f408183aace0ab2803c75cf7259298e44edabf3fcb7551f3d195d7c86b'
assert sha(r04file)=='9100d359eec6542cb47d5bceb6da58b0a665fa39a721533717aea184ca7c33e8'
r03=json.loads(r03file.read_text());r04=json.loads(r04file.read_text())
protected={**r03['protected_expected'],**{str((r03dir/n).relative_to(root)):h for n,h in json.loads((r03dir/'MANIFEST.json').read_text()).items()},**{str((r04dir/n).relative_to(root)):h for n,h in json.loads((r04dir/'MANIFEST.json').read_text()).items()}}
for d in (r03dir,r04dir):protected[str((d/'MANIFEST.json').relative_to(root))]=sha(d/'MANIFEST.json')
def verify():return {n:sha(root/n) for n in protected}==protected
assert verify()
anchor=root/'r11_results/BF16_PHONETIC.wav';anchor_text='곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.'
pr=json.loads((root/'voice_qc_v41_results/REPORT.json').read_text());profiles=[pr[k] for k in ('old_profile','multi_profile')]
assert profile(anchor)==profiles[0]
assert POLICY==json.loads((root/'voice_qc_v44_results/REPORT.json').read_text())['policy']
# One independent passage, one variable, no post-processing, fixed before evaluation.
expected='새벽의 골목은 고요했습니다. 창문 너머 작은 불빛이 하나둘 켜지고, 오래된 나무 아래에는 바람이 불어왔습니다. 그 평범한 순간도 소중한 기억으로 남습니다.'
settings={'A_BASE':{'seed':5281,'temp':.72,'sub_temp':.8},'B_SUBTEMP':{'seed':5281,'temp':.72,'sub_temp':.60}}
report={'project':'female A01 / SEON R05','scope':'C0 technical trial; no DAMON; new actual same-text A/B synthesis; no waveform pitch correction','expected':expected,'settings':settings,'source_commit':r03['source_commit'],'model_revision':r03['model_revision'],'protected_expected':protected,'policy':POLICY,'profiles':profiles,'fixed_test_plan':{'only_changed_variable':'sub_temp 0.8 -> 0.60, same seed 5281 and main temp .72; chosen before listening or metrics; experimental not a proven prosody knob','goal':'15–20 sec target; 10–25 sec hard pilot duration gate; exact both ASRs, both frozen pitch profiles normal, no clip; preserve pitch spread floor and jump/low safety; for B adoption relative to A require 5 pp high excess drop or A failed and B passes all gates, no additional ASR errors; no adoption or identity claim until human listening and independent check','stop':'two new samples maximum; no same-input retuning; no long synthesis'},'stages':{},'samples':{},'asr':{},'decisions':{},'human_listening':'HOLD','voice_identity':'HOLD','commercial_rights':'HOLD','long_form':'HOLD','durable_weight_storage':'HOLD','paid_api_used':False,'runtime':{k:md.version(k) for k in ['numpy','scipy','praat-parselmouth','faster-whisper','ctranslate2','huggingface-hub']}}
def save():
 report['protected_unchanged']=verify()
 (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'MANIFEST.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'},indent=2))
def stage(n,fn):
 try:report['stages'][n]={'status':'PASS','result':fn()}
 except Exception as e:report['stages'][n]={'status':'FAIL','error':str(e),'traceback':traceback.format_exc()};print(traceback.format_exc(),flush=True)
 finally:save()
 return report['stages'][n]['status']=='PASS'
save()
src=work/'src'
def build():
 run(['git','clone','--recurse-submodules','https://github.com/ServeurpersoCom/qwentts.cpp.git',src]);run(['git','-C',src,'checkout','--detach',report['source_commit']]);run(['git','-C',src,'submodule','update','--init','--recursive'])
 run(['cmake','-S',src,'-B',src/'build','-DCMAKE_BUILD_TYPE=Release','-DGGML_BLAS=OFF','-DGGML_CUDA=OFF','-DGGML_VULKAN=OFF']);run(['cmake','--build',src/'build','--config','Release','-j','4'])
 return {'binary_sha256':sha(src/'build/qwen-tts'),'commit':subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()}
modelnames=['qwen-talker-1.7b-base-BF16.gguf','qwen-tokenizer-12hz-BF16.gguf']
def download(n):
 expected=r03['stages'][n]['result'];p=work/n
 run(['curl','-fL','--silent','--show-error','--max-time','360','-o',p,'https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/'+report['model_revision']+'/'+n])
 with p.open('rb') as f:assert f.read(4)==b'GGUF'
 assert sha(p)==expected['sha256'] and p.stat().st_size==expected['bytes']
 return expected
def acoustics(p):
 sr,z=read_pcm(p);assert sr==24000 and len(z)>0
 x=z.astype(float)/8388608
 snd=parselmouth.Sound(x,sampling_frequency=sr)
 f=snd.to_pitch(time_step=.01,pitch_floor=75,pitch_ceiling=450).selected_array['frequency'];f=f[f>0];assert len(f)>25
 h=snd.to_harmonicity_cc(time_step=.01,minimum_pitch=75).values.flatten();h=h[np.isfinite(h)&(h>-100)]
 hz,pow=welch(x,sr,nperseg=1024);tot=pow.sum();assert tot>0
 bands=[{'hz':[a,b],'fraction':float(pow[(hz>=a)&(hz<b)].sum()/tot)} for a,b in [(0,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000)]]
 return {'sha256':sha(p),'duration_s':len(z)/sr,'peak':float(np.max(np.abs(x))),'rms_dbfs':float(20*np.log10(np.sqrt(np.mean(x*x)))),'praat_f0_median_hz':float(np.median(f)),'praat_f0_p10_hz':float(np.quantile(f,.1)),'praat_f0_p90_hz':float(np.quantile(f,.9)),'hnr_median_db':float(np.median(h)) if len(h) else None,'ltas_band_energy_fraction':bands,'dual_profiles':[inspect(p,q) for q in profiles],'note':'F0/HNR/spectral proxy only; not speaker identity or perceived naturalness'}
def synth(n):
 cfg=settings[n];ref=work/'ref.txt';ref.write_text(anchor_text,encoding='utf-8');p=out/(n+'.wav');start=time.monotonic()
 run([src/'build/qwen-tts','--model',work/modelnames[0],'--codec',work/modelnames[1],'--device','CPU','--lang','Korean','--ref-wav',anchor,'--ref-text',ref,'--seed',str(cfg['seed']),'--temp',str(cfg['temp']),'--sub-temp',str(cfg['sub_temp']),'--format','wav24','-o',p],input=expected.encode(),timeout=300)
 row=acoustics(p);row['elapsed_s']=time.monotonic()-start;report['samples'][n]=row;return row
b=stage('qwentts_build',build);m=[stage(n,lambda n=n:download(n)) for n in modelnames]
if b and all(m):
 stage('A_BASE_synthesis',lambda:synth('A_BASE'));stage('B_SUBTEMP_synthesis',lambda:synth('B_SUBTEMP'))
else:report['decisions']['no_synthesis']='build or weights failed'
report['anchor_acoustics']=acoustics(anchor);save()
def asr(key):
 old=r03['stages'][key]['result'];p=Path(snapshot_download(repo_id=old['repo'],revision=old['revision'],cache_dir=work/'hf',allow_patterns=list(old['files'])))
 for n,v in old['files'].items():assert sha(p/n)==v['sha256'] and (p/n).stat().st_size==v['bytes'],n
 model=WhisperModel(str(p),device='cpu',compute_type='int8',cpu_threads=4)
 def rec(wav,target):
  sr,z=read_pcm(wav);audio=resample_poly(z.astype(np.float32)/8388608,2,3).astype(np.float32)
  ss,_=model.transcribe(audio,language='ko',beam_size=5,condition_on_previous_text=False)
  rows=[{'start_s':s.start,'end_s':s.end,'text':s.text,'avg_logprob':s.avg_logprob} for s in ss]
  txt=' '.join(s['text'] for s in rows);n=len(normalize(target));e=edit(normalize(target),normalize(txt))
  return {'transcript':txt,'chars':n,'errors':e,'cer':e/n,'segments':rows}
 d={'revision':old['revision'],'weights_verified':True,'control':rec(anchor,anchor_text),'results':{}}
 for n in settings:
  f=out/(n+'.wav')
  if f.exists():d['results'][n]=rec(f,expected)
 report['asr'][key]=d;return d
for k in ('whisper_small','whisper_large_v3'):stage(k,lambda k=k:asr(k))
try:
 ctl=all(report['asr'][k]['control']['errors']==0 for k in ['whisper_small','whisper_large_v3'])
 a=report['samples']['A_BASE'];base=a['dual_profiles']
 for n,s in report['samples'].items():
  ms=s['dual_profiles'];errors=[report['asr'][k]['results'][n]['errors'] for k in ('whisper_small','whisper_large_v3')]
  checks={'control_exact':ctl,'dual_asr_exact':all(e==0 for e in errors),'duration_10_25s':10<=s['duration_s']<=25,'dual_pitch':all(x['status']=='measured' and not x.get('pitch_review',True) for x in ms),'no_clip':all(x['clip_samples']==0 for x in ms),'spread':all(x.get('spread_st',0)>=max(1.5,q['spread_st']*POLICY['min_spread_ratio']) for x,q in zip(ms,profiles)),'jump_no_regression':all(x.get('jump_pct',100)<=v['jump_pct']+POLICY['max_jump_regression_pp'] for x,v in zip(ms,base)),'low_no_regression':all(x.get('low_pct',100)<=max(v['low_pct']+5,q['reference_low_pct']+8) for x,v,q in zip(ms,base,profiles))}
  report['decisions'][n]={'checks':checks,'technical_gate':all(checks.values()),'asr_errors':errors,'target_duration_15_20s':15<=s['duration_s']<=20}
 a=report['decisions']['A_BASE'];b=report['decisions']['B_SUBTEMP']
 rel=base[0]['high_pct']-report['samples']['B_SUBTEMP']['dual_profiles'][0]['high_pct']
 report['decisions']['B_vs_A']={'high_pct_reduction_pp':rel,'eligible_for_listening':bool(b['technical_gate'] and (rel>=5 or not a['technical_gate'])),'identity':'HOLD'}
 report['decision']='B_TECHNICAL_CANDIDATE_LISTENING_HOLD' if report['decisions']['B_vs_A']['eligible_for_listening'] else 'NO_NEW_ADOPTION_RETAIN_SELECTED_ANCHOR_HOLD'
except Exception as e:report['decision']='HOLD_INCOMPLETE';report['decision_error']=str(e)
save()
assert report['protected_unchanged']
print(json.dumps(report['decisions'],ensure_ascii=False),flush=True)
