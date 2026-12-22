import json,pathlib,wave,shutil,sys
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
import parselmouth
from parselmouth.praat import call
sys.path.insert(0,str(pathlib.Path.cwd()/'voice_qc_v2'))
from voice_qc import sha,profile,inspect,choose
root=pathlib.Path.cwd();prev=root/'voice_qc_v2_results';out=root/'voice_qc_v3_results';out.mkdir()
manifest=json.loads((prev/'MANIFEST.json').read_text())
for n,h in manifest.items():assert sha(prev/n)==h,n
src=prev/'PITCH_TARGET_OUTPUT.wav';ref=prev/'CONTROL_OUTPUT.wav'
assert sha(src)=='d89802423bbb4e839222edec6afda7ec115feeeb6dd21703e2ea984b24576f27'
assert sha(ref)=='9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3'
text='그때야 비로소 평범했던 하루의 가치를 깨닫습니다.'
pr=profile(ref);base=inspect(src,pr)
model=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=4)
def asr(p):
 with wave.open(str(p),'rb') as f:
  assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,3,24000)
  b=np.frombuffer(f.readframes(f.getnframes()),dtype=np.uint8).reshape(-1,3).astype(np.int32)
 pcm=b[:,0]|(b[:,1]<<8)|(b[:,2]<<16);pcm=(pcm^0x800000)-0x800000
 a=resample_poly(pcm.astype(np.float32)/8388608,2,3).astype(np.float32)
 s,_=model.transcribe(a,language='ko',beam_size=5,condition_on_previous_text=False)
 return ' '.join(x.text for x in s)
def wav24(p,x,sr):
 x=np.asarray(x);assert x.ndim==1 and np.all(np.isfinite(x));assert np.max(np.abs(x))<1.0
 z=np.rint(x*8388607).astype(np.int32);b=np.column_stack([z&255,(z>>8)&255,(z>>16)&255]).astype(np.uint8)
 with wave.open(str(p),'wb') as w:w.setnchannels(1);w.setsampwidth(3);w.setframerate(sr);w.writeframes(b.tobytes())
def correct(name,slope):
 sound=parselmouth.Sound(str(src))
 manip=call(sound,'To Manipulation',0.01,75,450)
 tier=call(manip,'Extract pitch tier')
 n=call(tier,'Get number of points')
 points=[(call(tier,'Get time from index',i),call(tier,'Get value at index',i)) for i in range(1,n+1)]
 assert len(points)>20
 border=pr['p90_hz']*.9
 call(tier,'Remove points between',sound.xmin,sound.xmax)
 altered=0
 for t,f in points:
  target=f if f<=border else max(f*2**(-4.5/12),border+slope*(f-border))
  altered+=int(abs(f-target)>0.01)
  call(tier,'Add point',float(t),float(target))
 assert altered>0
 call([tier,manip],'Replace pitch tier')
 modified=call(manip,'Get resynthesis (overlap-add)')
 a=modified.values[0];assert abs(len(a)-len(sound.values[0]))<=1
 p=out/(name+'.wav');wav24(p,a,24000)
 return p,{'pitch_tier_points':n,'modified_points':altered,'slope':slope,'border_hz':border,'max_down_st':4.5}
baseline_transcript=asr(src);candidates=[];logs=[]
for name,slope in [('SOFT_CONTOUR',.45),('TIGHT_CONTOUR',.2)]:
 try:
  p,details=correct(name,slope);m=inspect(p,pr);tr=asr(p)
  c={'name':name,'measurement':m,'transcript':tr};candidates.append(c);logs.append({'name':name,**details,'sha256':sha(p)})
 except Exception as exc:logs.append({'name':name,'error':str(exc)})
d=choose(base,candidates,text,baseline_transcript,pr)
passing=[x for x in d['candidate_results'] if x['score'] is not None and not x['measurement']['pitch_review']]
passing.sort(key=lambda x:x['score'])
selected=out/(passing[0]['name']+'.wav') if passing else src
dst=out/'PITCH_TARGET_OUTPUT.wav';shutil.copyfile(selected,dst)
assert sha(dst)==sha(selected)
for n,h in manifest.items():assert sha(prev/n)==h,n
q={'status':'V3 actual waveform re-synthesis via pitch-tier overlap-add after V2 TTS resynthesis failed; not new voice-model synthesis','profile':pr,'baseline':base,'baseline_transcript':baseline_transcript,'candidate_details':logs,'decision':d,'qualified_candidate':selected.name if passing else None,'output_sha256':sha(dst),'changed':sha(dst)!=sha(src),'original_preserved':True,'paid_api_used':False,'limits':'isolated sentence only; automatic ASR and F0 do not prove identity or perceptual naturalness; human listening required; no MASTER'}
(out/'REPORT.json').write_text(json.dumps(q,ensure_ascii=False,indent=2));print(json.dumps(q,ensure_ascii=False),flush=True)
assert len(candidates)>0,'pitch tier re-synthesis failed'
