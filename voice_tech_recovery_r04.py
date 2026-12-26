import sys,json,hashlib,os,traceback,tempfile,shutil,math,importlib.metadata as md
from pathlib import Path
root=Path.cwd(); out=root/'voice_tech_recovery_r04_results';out.mkdir()
sys.path[:0]=[str(root/'voice_qc_v2'),str(root/'voice_qc_v44')]
from voice_qc import normalize,edit,track,inspect
from engine import POLICY,read_pcm,correct
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download
prior=root/'voice_tech_recovery_r03_retry_results'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(prior/'REPORT.json')=='812e64f408183aace0ab2803c75cf7259298e44edabf3fcb7551f3d195d7c86b'
r03=json.loads((prior/'REPORT.json').read_text());manifest=json.loads((prior/'MANIFEST.json').read_text())
protected={**r03['protected_expected'],**{str((prior/n).relative_to(root)):h for n,h in manifest.items()}}
protected[str((prior/'MANIFEST.json').relative_to(root))]=sha(prior/'MANIFEST.json')
def verify():return {n:sha(root/n) for n in protected}==protected
assert verify()
raw=prior/'FEMALE_R03_RAW.wav'; anchor=root/'r11_results/BF16_PHONETIC.wav'
expected=r03['expected']; reftext='곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.'
pr=json.loads((root/'voice_qc_v41_results/REPORT.json').read_text());profiles=[pr[k] for k in ['old_profile','multi_profile']]
assert POLICY==json.loads((root/'voice_qc_v44_results/REPORT.json').read_text())['policy']
report={'scope':'R04 existing R03 waveform cross-examination, no TTS, no DAMON, no source modifications','inputs':protected,'expected':expected,'human_listening':'HOLD','identity_and_perceptual_pronunciation':'HOLD','rights':'HOLD','long_form':'HOLD','paid_api_used':False,'runtime':{k:md.version(k) for k in ['numpy','scipy','praat-parselmouth','faster-whisper','ctranslate2','huggingface-hub']},'fixed_test_plan':{'asr':'same Korean beam=5, no previous text context, both models exact normalized character gate; controls anchor and raw must pass both','new_candidates':'at most 2; unbridged contiguous voiced sustained run >=120ms; no padding; 20ms cosine fade; threshold max of profile medians +1.5 st; no modification outside mask; first slope 0.45 then 0.2; frozen V44 correction functions and all V44 numeric gates; new mask must be narrower than R03 mask','decision':'both ASRs plus dual pitch, clip, exact PCM and duration, existing spread/jump/low gates; no substitution of listening; no new synthesis'},'asr':{},'measurements':{},'candidates':{},'decision':'HOLD'}
def save():
 report['protected_unchanged']=verify()
 (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'MANIFEST.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'},indent=2))
save()
work=Path(tempfile.mkdtemp(prefix='r04_'))
names={'ANCHOR':anchor,'RAW':raw,'SOFT':prior/'V44_QC/SOFT.wav','TIGHT':prior/'V44_QC/TIGHT.wav'}
try:
 models={}
 for key in ['whisper_large_v3','whisper_small']:
  previous=r03['stages'][key]['result']
  p=Path(snapshot_download(repo_id=previous['repo'],revision=previous['revision'],cache_dir=work,allow_patterns=list(previous['files'])))
  for n,v in previous['files'].items():assert (p/n).stat().st_size==v['bytes'] and sha(p/n)==v['sha256'],n
  models[key]=WhisperModel(str(p),device='cpu',compute_type='int8',cpu_threads=4)
  report['asr'][key]={'revision':previous['revision'],'weights_sha256_verified':True,'results':{}}
  save()
 def recognize(p,key,target):
  sr,z=read_pcm(p);assert sr==24000
  a=resample_poly(z.astype(np.float32)/8388608,2,3).astype(np.float32)
  segs,info=models[key].transcribe(a,language='ko',beam_size=5,condition_on_previous_text=False,word_timestamps=True)
  rows=[{'start_s':s.start,'end_s':s.end,'text':s.text,'avg_logprob':s.avg_logprob,'words':[{'start_s':w.start,'end_s':w.end,'word':w.word,'probability':w.probability} for w in (s.words or [])]} for s in segs]
  txt=' '.join(s['text'] for s in rows);e=edit(normalize(target),normalize(txt))
  return {'text':txt,'errors':e,'chars':len(normalize(target)),'cer':e/len(normalize(target)),'segments':rows}
 def both(n,p,target=expected):
  for key in models:
   report['asr'][key]['results'][n]=recognize(p,key,target)
  save()
  return all(report['asr'][k]['results'][n]['errors']==0 for k in models)
 for n,p in names.items():
  both(n,p,reftext if n=='ANCHOR' else expected)
  report['measurements'][n]=[inspect(p,q) for q in profiles]
  save()
 controls=all(report['asr'][k]['results'][n]['errors']==0 for k in models for n in ('ANCHOR','RAW'))
 report['controls_pass']=controls
 report['old_candidate_diagnosis']={}
 for n in ('SOFT','TIGHT'):
  errs={k:report['asr'][k]['results'][n]['errors'] for k in models}
  report['old_candidate_diagnosis'][n]={'errors':errs,'classification':('both ASR exact; no ASR evidence of damage' if all(v==0 for v in errs.values()) else 'ASR disagreement; possible recognition sensitivity, no definitive pronunciation finding' if any(v==0 for v in errs.values()) else 'both ASR nonzero; suspected phonetic degradation or shared recognition issue; listening required'),'prior_small_errors':next(c['errors'] for c in r03['stages']['whisper_small']['result']['frozen_v44']['candidates'] if c['candidate']==n+'.wav')}
 save()
 if controls:
  sr,z=read_pcm(raw);t,f=track(sr,z.astype(float)/8388608)
  threshold=max(p['median_hz'] for p in profiles)*2**(1.5/12)
  ix=np.flatnonzero(np.isfinite(f)&(f>threshold));groups=np.split(ix,np.where(np.diff(ix)>1)[0]+1)
  mask=np.zeros(len(z));regions=[]
  for g in groups:
   if len(g)<12:continue
   # No extra context/padding. Center-to-center only; avoid unvoiced boundaries.
   a=max(0,round(t[g[0]]*sr));b=min(len(z),round(t[g[-1]]*sr))
   if b<=a:continue
   w=np.ones(b-a);fade=min(round(.020*sr),len(w)//2)
   if fade:
    r=.5-.5*np.cos(np.linspace(0,np.pi,fade));w[:fade]=r;w[-fade:]=r[::-1]
   mask[a:b]=np.maximum(mask[a:b],w);regions.append({'start_s':a/sr,'end_s':b/sr,'voiced_frames':len(g)})
  frac=float(np.mean(mask>0));oldfrac=r03['stages']['whisper_small']['result']['frozen_v44']['mask_fraction']
  report['minimal_mask']={'fraction':frac,'previous_fraction':oldfrac,'threshold_hz':threshold,'regions':regions}
  baseline=report['measurements']['RAW'];selected=None
  if 0<frac<oldfrac and frac<=POLICY['mask_max_fraction']:
   for n,slope in [('MIN_SOFT',.45),('MIN_TIGHT',.2)]:
    p=out/(n+'.wav')
    try:
     e=correct(raw,p,profiles,mask,slope);m=[inspect(p,q) for q in profiles]
     asr=both(n,p)
     checks={'both_asr_exact':asr,'outside_pcm_exact':e['outside_mask_changed']==0,'duration_exact':e['duration_exact'],'dual_pitch':all(a['status']=='measured' and not a.get('pitch_review',True) for a in m),'no_clip':all(a['clip_samples']==0 for a in m),'high_reduction':baseline[0]['high_pct']-m[0].get('high_pct',100)>=POLICY['min_high_improvement_pp'],'spread':all(a.get('spread_st',0)>=max(1.5,q['spread_st']*POLICY['min_spread_ratio']) for a,q in zip(m,profiles)),'jump':all(a.get('jump_pct',100)<=b['jump_pct']+POLICY['max_jump_regression_pp'] for a,b in zip(m,baseline)),'low':all(a.get('low_pct',100)<=max(b['low_pct']+5,q['reference_low_pct']+8) for a,b,q in zip(m,baseline))}
     report['measurements'][n]=m;report['candidates'][n]={'edit':e,'checks':checks}
     if all(checks.values()):selected=p;break
    except Exception as exc:report['candidates'][n]={'error':str(exc),'traceback':traceback.format_exc()}
    finally:save()
  else:report['mask_skip_reason']='non-narrow or empty mask'
  shutil.copyfile(selected or raw,out/'OUTPUT.wav')
  report['selected']=selected.name if selected else None;report['output_sha256']=sha(out/'OUTPUT.wav');report['decision']='TECHNICAL_CANDIDATE_LISTENING_HOLD' if selected else 'ORIGINAL_RETAINED_QUALITY_HOLD'
 else:
  report['decision']='CONTROL_FAILED_NO_EDIT';shutil.copyfile(raw,out/'OUTPUT.wav');report['output_sha256']=sha(raw)
except Exception as e:
 report['execution_error']=str(e);report['traceback']=traceback.format_exc()
 raise
finally:
 save();assert report['protected_unchanged']
 print(json.dumps({'decision':report['decision'],'controls_pass':report.get('controls_pass'),'protected_unchanged':report['protected_unchanged'],'old':report.get('old_candidate_diagnosis')},ensure_ascii=False),flush=True)
