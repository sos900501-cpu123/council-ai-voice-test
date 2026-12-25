"""V4.6 independent CTC diagnosis, bounded pronunciation-only TTS input trial."""
import sys,hashlib,json,time,shutil,subprocess,wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
root=Path.cwd()
sys.path.insert(0,str(root/'voice_qc_v2'))
sys.path.insert(0,str(root/'voice_qc_v44'))
from voice_qc import profile,inspect,normalize,edit
from engine import process,read_pcm,POLICY
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(a,**kw):
 print('RUN',a,flush=True);return subprocess.run(list(map(str,a)),check=True,**kw)
work=Path('/tmp/female_cpu_v46');work.mkdir()
src=work/'src'
models={'qwen-talker-1.7b-base-BF16.gguf':'7f4567113f3aa07e842fac6d17a10a98cf3d0068c0871ac245ac9befc63affa5','qwen-tokenizer-12hz-BF16.gguf':'cc04d7352ff4cb339435cdccf59cf38e6e92f3cf789bc94a6a1b467093bafa18'}
revision='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
binary=src/'build/qwen-tts'
base,codec=[work/n for n in models]
out=root/'voice_qc_v46_results';out.mkdir()
anchor=root/'r11_results/BF16_PHONETIC.wav'
anchor_text=work/'selected_ref_text.txt'; anchor_text.write_text('곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.',encoding='utf-8')
prior_report=root/'voice_qc_v41_results/REPORT.json'
engine_file=root/'voice_qc_v44/engine.py'
v44_report=root/'voice_qc_v44_results/REPORT.json'
protected={anchor:'9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3',prior_report:'ff2708c18b9d9c32693ff817cb7b83f05ae049336ee3050030a92297ca675c47',engine_file:'899957f61424a734fd3891964f90e2919f1d0d84c07fcc80541cab08438c3b15',v44_report:'c4d72d7896336e1da924572424149a9c34d0129aae1b71f3968438a93248e671'}
for p,h in protected.items():assert sha(p)==h
previous=json.loads(prior_report.read_text());profiles=[previous['old_profile'],previous['multi_profile']]
assert profile(anchor)==profiles[0]
assert POLICY==json.loads(v44_report.read_text())['policy']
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
 sr,z=read_pcm(path);assert sr==24000
 audio=resample_poly(z.astype(np.float32)/8388608,2,3).astype(np.float32)
 s,_=whisper.transcribe(audio,language='ko',beam_size=5,condition_on_previous_text=False)
 return ' '.join(x.text for x in s)
from difflib import SequenceMatcher
import unicodedata, gc
from huggingface_hub import HfApi
from transformers import AutoProcessor, AutoModelForCTC
import torch
raw=root/'voice_qc_v45_results/SHORT_RAW.wav'
r45=root/'voice_qc_v45_results/REPORT.json'
control=root/'r08_results/S05.wav'
protected.update({raw:'ed0641cbb4a685f562b2ff357af63a7eab5a5b0da2b51e57cbd967dca9b8d0fa',r45:'9040285f7aff372b0ea09485688fbe92d2e2ff76c191924f3dd0459f6887cbf7',control:'520ec88f7688b2aa69ee07d0dc7ce84f439b8bd6e046b946b3ff9896989981b5'})
for p,h in protected.items():assert sha(p)==h
old=json.loads(r45.read_text());expected=old['texts']['SHORT']
reftext=anchor_text.read_text()
ctc_id='kresnik/wav2vec2-large-xlsr-korean'
report={'scope':'V4.6 independent CTC evidence and conditional minimal phonetic spelling trial; no MASTER','model':ctc_id,'ctc_license_card':'apache-2.0; https://huggingface.co/kresnik/wav2vec2-large-xlsr-korean','protected':{str(p.relative_to(root)):h for p,h in protected.items()},'policy':POLICY,'profiles':profiles,'diagnosis':{},'stages':{},'paid_api_used':False,'limits':'CTC+Whisper overlap is corroboration not human pronunciation truth. Primary exact ASR and V4.4 gates unchanged. CTC exact required on selected candidate. No new TTS when controls or evidence fail.'}
def save():
 for p,h in protected.items():assert sha(p)==h
 (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'MANIFEST.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'},indent=2))
def norm(s):return normalize(unicodedata.normalize('NFC',s))
def score(exp,tr):
 a,b=norm(exp),norm(tr);n=edit(a,b)
 ops=[{'op':op,'start':i,'end':j,'expected':a[i:j],'recognized':b[k:l]} for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
 return {'text':tr,'errors':n,'chars':len(a),'cer':n/max(1,len(a)),'edits':ops}
proc=ctc=None
def load_ctc():
 global proc,ctc
 info=HfApi().model_info(ctc_id)
 report['ctc_revision']=info.sha;save()
 torch.set_num_threads(4)
 proc=AutoProcessor.from_pretrained(ctc_id,revision=info.sha,trust_remote_code=False)
 ctc=AutoModelForCTC.from_pretrained(ctc_id,revision=info.sha,trust_remote_code=False,use_safetensors=True).eval()
def ctc_recognize(path):
 sr,z=read_pcm(path);assert sr==24000
 a=resample_poly(z.astype(np.float32)/8388608,2,3).astype(np.float32)
 # Whole short clips; long clips use regular chunks with contextual overlap through pipeline.
 if len(a)>16000*20:
  from transformers import pipeline
  pipe=pipeline('automatic-speech-recognition',model=ctc,tokenizer=proc.tokenizer,feature_extractor=proc.feature_extractor,device=-1,chunk_length_s=15,stride_length_s=2)
  return pipe({'array':a,'sampling_rate':16000})['text']
 inp=proc(a,sampling_rate=16000,return_tensors='pt')
 with torch.inference_mode():ids=ctc(**inp).logits.argmax(-1)
 return proc.batch_decode(ids)[0]
def touched(sc,phrase):
 x=norm(expected);p=norm(phrase);i=x.index(p);j=i+len(p)
 return any((e['start']<j and e['end']>i) or (e['start']==e['end'] and i<=e['start']<j) for e in sc['edits'])
def stage(k,canonical,spoken):
 p=out/(k+'_RAW.wav');start=time.monotonic()
 run([binary,'--model',base,'--codec',codec,'--device','CPU','--lang','Korean','--ref-wav',anchor,'--ref-text',anchor_text,'--seed','5290','--temp','0.72','--sub-temp','0.8','--format','wav24','-o',p],input=spoken.encode('utf-8'),timeout=480 if k=='LONG' else 240)
 sr,z=read_pcm(p);assert sr==24000
 row={'canonical':canonical,'spoken':spoken,'generation':{'duration_s':len(z)/sr,'elapsed_s':time.monotonic()-start,'sha256':sha(p)},'duration_target_pass':(30<=len(z)/sr<=60) if k=='LONG' else (3<=len(z)/sr<=20)}
 report['stages'][k]=row;save()
 r=process(p,out/k,profiles,canonical,recognize);row['qc']=r
 normal=r['baseline_errors']==0 and all(m.get('status')=='measured' and not m.get('pitch_review',True) and m['clip_samples']==0 for m in r['baseline'])
 result=out/k/'OUTPUT.wav';row['secondary']=score(canonical,ctc_recognize(result))
 row['technical_pass']=bool(row['duration_target_pass'] and (r['selected'] or normal) and row['secondary']['errors']==0)
 save();return row
try:
 save();load_ctc()
 # Two same-lineage previously exact Whisper control clips, no reference text supplied to CTC.
 for name,p,txt in [('ANCHOR',anchor,reftext),('CONTROL_S05',control,'꽃잎이 떨어진 자리에도 다시 봄은 찾아옵니다. 시간이 흐르면 우리의 작은 슬픔 역시 소중한 기억이 되겠지요.')]:
  report['diagnosis'][name]=score(txt,ctc_recognize(p))
 secondary=score(expected,ctc_recognize(raw))
 primary=score(expected,old['stages']['SHORT']['qc']['baseline_transcript'])
 # Compare independent free decoding, not prompting with expected transcript.
 report['diagnosis']['V45']={'primary':primary,'secondary':secondary}
 controls=[report['diagnosis'][k] for k in ('ANCHOR','CONTROL_S05')]
 adequate=sum(q['errors'] for q in controls)/sum(q['chars'] for q in controls)<=.10
 suspects={'작은 정원에':'자근 정워네','잎사귀에':'입싸귀에'}
 overlaps=[p for p in suspects if touched(primary,p) and touched(secondary,p)]
 report['diagnosis']['gate']={'control_pooled_cer':sum(q['errors'] for q in controls)/sum(q['chars'] for q in controls),'controls_adequate':adequate,'overlap':overlaps,'repair_allowed':bool(adequate and overlaps and secondary['errors']>=2)}
 save()
 if not report['diagnosis']['gate']['repair_allowed']:
  report['stages']['REPAIR']={'decision':'HOLD independent evidence or controls insufficient'}
 else:
  spoken=expected
  for p in overlaps:spoken=spoken.replace(p,suspects[p])
  prepare();s=stage('REPAIR',expected,spoken)
  if s['technical_pass']:
   new='작은 정원에 봄이 찾아왔습니다. 잎사귀에 내린 빗물이 반짝였습니다.'
   new_spoken=new
   for p in overlaps:new_spoken=new_spoken.replace(p,suspects[p])
   h=stage('INDEPENDENT',new,new_spoken)
   if h['technical_pass']:stage('LONG',old['texts']['LONG'],old['texts']['LONG'])
   else:report['stages']['LONG']={'decision':'HOLD independent short did not pass'}
  else:report['stages']['LONG']={'decision':'HOLD repair short did not pass'}
 if 'LONG' not in report['stages']:report['stages']['LONG']={'decision':'HOLD pronunciation gate not established'}
except Exception as exc:
 report['execution_error']=str(exc);raise
finally:save()
