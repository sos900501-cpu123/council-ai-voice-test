import sys,os,json,time,hashlib,subprocess,tempfile,traceback,shutil,wave,importlib.metadata as md
from pathlib import Path
root=Path.cwd();out=root/'seon_r06_results';out.mkdir()
work=Path(tempfile.mkdtemp(prefix='seon_r06_'))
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
r05dir=root/'seon_r05_results'
assert sha(r05dir/'REPORT.json')=='34c7d9da8859a4dfc708bd1c154389dc2416563a86787c08065f76b2a852bf0e'
protected.update({str((r05dir/n).relative_to(root)):h for n,h in json.loads((r05dir/'MANIFEST.json').read_text()).items()})
for d in (r03dir,r04dir,r05dir):protected[str((d/'MANIFEST.json').relative_to(root))]=sha(d/'MANIFEST.json')
def verify():return {n:sha(root/n) for n in protected}==protected
assert verify()
anchor=root/'r11_results/BF16_PHONETIC.wav';anchor_text='곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.'
pr=json.loads((root/'voice_qc_v41_results/REPORT.json').read_text());profiles=[pr[k] for k in ('old_profile','multi_profile')]
assert profile(anchor)==profiles[0]
assert POLICY==json.loads((root/'voice_qc_v44_results/REPORT.json').read_text())['policy']
# New passage; two predetermined same-speaker samples. Canonical text is immutable.
sentences=['비가 그친 뒤 작은 꽃잎이 길가에 떨어져 있었습니다.','오래된 책을 읽는 아이가 창가에 앉아 있었습니다.','그 아이는 문득 생각했습니다.','우리는 어떤 순간을 오래 기억하게 될까요?']
expected=' '.join(sentences)
speech={'A_BASE':expected,'B_PHON_PROSODY':'비가 그친 뒤, 작은 꼰닙이 길가에 떨어져 있었습니다. 오래된 책을 잉는 아이가 창가에 앉아 있었습니다. 그 아이는 문득 생각했습니다. 우리는, 어떤 순간을 오래 기억하게 될까요?'}
settings={n:{'seed':5281,'temp':.72,'sub_temp':.8} for n in speech}
# Two known Korean phonetic spellings; written original, meaning, endings retained.
report={'project':'female A01 / SEON R06','scope':'C0 new synthetic female same-speaker comparison; no DAMON voice or data copied; no waveform pitch correction','expected':expected,'sentences':sentences,'speech_input':speech,'settings':settings,'source_commit':r03['source_commit'],'model_revision':r03['model_revision'],'protected_expected':protected,'policy':POLICY,'profiles':profiles,'reuse':{'SEON_R05':'pinned CPU engine and dual ASR/QC, anchor protected; do not reuse failed low sub-temperature setting','DAMON_P03_R07':'transfer validated reference protection, same-text comparison, F0 spread and low-level silence measurement only; different engine: x-vector-only synthesis not supported/validated here; DAMON raw/embedding not uploaded or used','DAMON_P03_R05':'meaning-unit punctuation and sentence ending design; direct emotion parameter unverified'},'fixed_test_plan':{'variable':'joint front-end bundle: 꽃잎→꼰닙, 읽는→잉는; commas at two meaningful pause positions; A and B canonical same, all engine parameters fixed. No claim of attribution to either component separately.','expression_design':'statement: restrained warmth; third sentence reflective; question: natural curiosity and ending. No stage directions fed to TTS, no explicit emotion parameter assumed.','goal':'15–20 sec target; 10–25 sec hard pilot duration gate; exact both ASRs against canonical spelling; both frozen pitch profiles normal; no clipped samples; preserve spread and jump/low safety. B relative A require 5 pp high excess drop or A failed and B passes all gates; no adoption without human listening.','sentence_probe':'Large-v3 word timestamps; sequential ending token match, per-sentence pitch using frozen tracking, ending final voiced 300ms F0, inter-sentence gap; unmatched HOLD. Not proof of emotion or naturalness.','stop':'two samples maximum, no retune, no long synthesis'},'stages':{},'samples':{},'asr':{},'sentence_probes':{},'decisions':{},'human_listening':'HOLD','voice_identity':'HOLD','actual_emotion_and_ending_quality':'HOLD','commercial_rights':'HOLD','long_form':'HOLD','durable_weight_storage':'HOLD','paid_api_used':False,'runtime':{k:md.version(k) for k in ['numpy','scipy','praat-parselmouth','faster-whisper','ctranslate2','huggingface-hub']}}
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
 run([src/'build/qwen-tts','--model',work/modelnames[0],'--codec',work/modelnames[1],'--device','CPU','--lang','Korean','--ref-wav',anchor,'--ref-text',ref,'--seed',str(cfg['seed']),'--temp',str(cfg['temp']),'--sub-temp',str(cfg['sub_temp']),'--format','wav24','-o',p],input=speech[n].encode(),timeout=300)
 row=acoustics(p);row['elapsed_s']=time.monotonic()-start
 # Smaller listening copy derived via exact 24-to-16 bit truncation; raw remains untouched.
 sr,z=read_pcm(p);listen=out/(n+'_LISTEN16.wav')
 with wave.open(str(listen),'wb') as w:
  w.setparams((1,2,sr,0,'NONE','not compressed'));w.writeframes((z>>8).astype('<i2').tobytes())
 row['listen16_sha256']=sha(listen);report['samples'][n]=row;return row
b=stage('qwentts_build',build);m=[stage(n,lambda n=n:download(n)) for n in modelnames]
if b and all(m):
 stage('A_BASE_synthesis',lambda:synth('A_BASE'));stage('B_PHON_PROSODY_synthesis',lambda:synth('B_PHON_PROSODY'))
else:report['decisions']['no_synthesis']='build or weights failed'
report['anchor_acoustics']=acoustics(anchor);save()
def asr(key):
 old=r03['stages'][key]['result'];p=Path(snapshot_download(repo_id=old['repo'],revision=old['revision'],cache_dir=work/'hf',allow_patterns=list(old['files'])))
 for n,v in old['files'].items():assert sha(p/n)==v['sha256'] and (p/n).stat().st_size==v['bytes'],n
 model=WhisperModel(str(p),device='cpu',compute_type='int8',cpu_threads=4)
 def rec(wav,target):
  sr,z=read_pcm(wav);audio=resample_poly(z.astype(np.float32)/8388608,2,3).astype(np.float32)
  ss,_=model.transcribe(audio,language='ko',beam_size=5,condition_on_previous_text=False,word_timestamps=True)
  rows=[{'start_s':s.start,'end_s':s.end,'text':s.text,'avg_logprob':s.avg_logprob,'words':[{'start_s':w.start,'end_s':w.end,'word':w.word,'probability':w.probability} for w in (s.words or [])]} for s in ss]
  txt=' '.join(s['text'] for s in rows);n=len(normalize(target));e=edit(normalize(target),normalize(txt))
  return {'transcript':txt,'chars':n,'errors':e,'cer':e/n,'segments':rows}
 d={'revision':old['revision'],'weights_verified':True,'control':rec(anchor,anchor_text),'results':{}}
 for n in settings:
  f=out/(n+'.wav')
  if f.exists():d['results'][n]=rec(f,expected)
 report['asr'][key]=d;return d
for k in ('whisper_small','whisper_large_v3'):stage(k,lambda k=k:asr(k))
# Sentence-level prosody timing, based on ASR word alignment (diagnostic only).
from voice_qc import track
def sentence_probe(n):
 row=report['asr']['whisper_large_v3']['results'][n]
 words=[w for s in row['segments'] for w in s['words']]
 sr,z=read_pcm(out/(n+'.wav'));x=z.astype(float)/8388608;t,f=track(sr,x)
 endings=['있었습니다','있었습니다','생각했습니다','될까요'];cursor=0;prev_end=0.;result=[]
 for i,end in enumerate(endings):
  matches=[j for j in range(cursor,len(words)) if normalize(words[j]['word']).endswith(end)]
  if not matches:
   result.append({'sentence_index':i+1,'status':'HOLD unmatched ending'});continue
  j=matches[0];ww=words[j];a=float(words[cursor]['start_s']);b=float(ww['end_s'])
  if b<=a:result.append({'sentence_index':i+1,'status':'HOLD invalid alignment'});cursor=j+1;continue
  valid=np.isfinite(f)&(t>=a)&(t<=b);v=f[valid];tail=f[np.isfinite(f)&(t>=max(a,b-.45))&(t<=b)]
  entry={'sentence_index':i+1,'canonical':sentences[i],'recognized':' '.join(w['word'] for w in words[cursor:j+1]),'start_s':a,'end_s':b,'gap_from_previous_s':max(0.,a-prev_end),'voiced_frames':len(v),'sentence_median_hz':float(np.median(v)) if len(v) else None,'sentence_range_st':float(12*np.log2(np.quantile(v,.9)/np.quantile(v,.1))) if len(v)>10 else None,'ending_token':ww['word'],'ending_probability':ww['probability'],'last_450ms_voiced_frames':len(tail),'ending_f0_median_hz':float(np.median(tail)) if len(tail)>0 else None,'ending_f0_change_st':float(12*np.log2(np.median(tail[-min(5,len(tail)):])/np.median(tail[:min(5,len(tail))]))) if len(tail)>=10 else None,'status':'measured alignment proxy'}
  result.append(entry);cursor=j+1;prev_end=b
 # DAMON R07 documented -45 dBFS/250ms low-level diagnostic. No claim of pause quality.
 hop=round(sr*.01);N=len(x)//hop;v=x[:N*hop].reshape(N,hop);low=np.sqrt(np.mean(v*v,axis=1))<10**(-45/20)
 idx=np.flatnonzero(low);groups=np.split(idx,np.where(np.diff(idx)>1)[0]+1);intervals=[{'start_s':float(g[0]*hop/sr),'end_s':float((g[-1]+1)*hop/sr)} for g in groups if len(g)>=25]
 return {'sentences':result,'low_level_intervals':intervals,'low_level_s':sum(q['end_s']-q['start_s'] for q in intervals),'limitation':'ASR alignment and F0, not proof of emotion or actual sentence ending sound'}
for n in settings:
 try:
  report['sentence_probes'][n]=sentence_probe(n)
 except Exception as e:report['sentence_probes'][n]={'status':'HOLD','error':str(e)}
save()
try:
 ctl=all(report['asr'][k]['control']['errors']==0 for k in ['whisper_small','whisper_large_v3'])
 a=report['samples']['A_BASE'];base=a['dual_profiles']
 for n,s in report['samples'].items():
  ms=s['dual_profiles'];errors=[report['asr'][k]['results'][n]['errors'] for k in ('whisper_small','whisper_large_v3')]
  checks={'control_exact':ctl,'dual_asr_exact':all(e==0 for e in errors),'duration_10_25s':10<=s['duration_s']<=25,'dual_pitch':all(x['status']=='measured' and not x.get('pitch_review',True) for x in ms),'no_clip':all(x['clip_samples']==0 for x in ms),'spread':all(x.get('spread_st',0)>=max(1.5,q['spread_st']*POLICY['min_spread_ratio']) for x,q in zip(ms,profiles)),'jump_no_regression':all(x.get('jump_pct',100)<=v['jump_pct']+POLICY['max_jump_regression_pp'] for x,v in zip(ms,base)),'low_no_regression':all(x.get('low_pct',100)<=max(v['low_pct']+5,q['reference_low_pct']+8) for x,v,q in zip(ms,base,profiles))}
  report['decisions'][n]={'checks':checks,'technical_gate':all(checks.values()),'asr_errors':errors,'target_duration_15_20s':15<=s['duration_s']<=20}
 a=report['decisions']['A_BASE'];b=report['decisions']['B_PHON_PROSODY']
 rel=base[0]['high_pct']-report['samples']['B_PHON_PROSODY']['dual_profiles'][0]['high_pct']
 report['decisions']['B_vs_A']={'high_pct_reduction_pp':rel,'eligible_for_listening':bool(b['technical_gate'] and (rel>=5 or not a['technical_gate'])),'identity':'HOLD'}
 report['decision']='B_TECHNICAL_CANDIDATE_LISTENING_HOLD' if report['decisions']['B_vs_A']['eligible_for_listening'] else 'NO_NEW_ADOPTION_RETAIN_SELECTED_ANCHOR_HOLD'
except Exception as e:report['decision']='HOLD_INCOMPLETE';report['decision_error']=str(e)
save()
assert report['protected_unchanged']
print(json.dumps(report['decisions'],ensure_ascii=False),flush=True)
