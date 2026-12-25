"""V4.5 fresh TTS, frozen V4.4 waveform QC. No retuning."""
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
work=Path('/tmp/female_cpu_v45');work.mkdir()
src=work/'src'
models={'qwen-talker-1.7b-base-BF16.gguf':'7f4567113f3aa07e842fac6d17a10a98cf3d0068c0871ac245ac9befc63affa5','qwen-tokenizer-12hz-BF16.gguf':'cc04d7352ff4cb339435cdccf59cf38e6e92f3cf789bc94a6a1b467093bafa18'}
revision='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
binary=src/'build/qwen-tts'
base,codec=[work/n for n in models]
out=root/'voice_qc_v45_results';out.mkdir()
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
texts={'SHORT':'비가 그친 뒤 작은 정원에 햇살이 비쳤습니다. 잎사귀에 맺힌 물방울이 조용히 빛났습니다.','LONG':'새벽이 지나고 마을에 아침이 찾아왔습니다. 작은 가게의 문이 열리고 골목을 걷는 사람들이 하나둘 늘어났습니다. 오래된 나무 아래에는 벤치가 놓여 있었습니다. 누군가 잠시 앉아 따뜻한 차를 마시며 지나가는 풍경을 바라보았습니다. 우리는 바쁜 하루 속에서도 이런 평범한 순간을 만납니다. 가끔은 걸음을 멈추고 주변의 소리에 귀를 기울여 보세요. 익숙한 길에서도 미처 보지 못한 작은 기쁨을 발견할 수 있습니다. 오늘의 기억은 언젠가 우리에게 잔잔한 위로가 될 것입니다.'}
report={'scope':'fresh actual same-anchor TTS then frozen V4.4 QC; no MASTER','settings':{'seed':5290,'temp':.72,'sub_temp':.8,'models':models,'source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153'},'policy':POLICY,'profiles':profiles,'protected':{str(p.relative_to(root)):h for p,h in protected.items()},'texts':texts,'stages':{},'paid_api_used':False}
def save():
 for p,h in protected.items():assert sha(p)==h
 (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'MANIFEST.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'},indent=2))
def stage(k):
 p=out/(k+'_RAW.wav');start=time.monotonic()
 run([binary,'--model',base,'--codec',codec,'--device','CPU','--lang','Korean','--ref-wav',anchor,'--ref-text',anchor_text,'--seed','5290','--temp','0.72','--sub-temp','0.8','--format','wav24','-o',p],input=texts[k].encode('utf-8'),timeout=480 if k=='LONG' else 240)
 sr,z=read_pcm(p);assert sr==24000
 row={'generation':{'elapsed_s':time.monotonic()-start,'duration_s':len(z)/sr,'raw_sha256':sha(p),'peak':float(np.max(np.abs(z)))/8388608},'duration_target_pass': (30<=len(z)/sr<=60) if k=='LONG' else (3<=len(z)/sr<=20)}
 report['stages'][k]=row;save()
 r=process(p,out/k,profiles,texts[k],recognize);row['qc']=r
 normal=r['baseline_errors']==0 and all(m.get('status')=='measured' and not m.get('pitch_review',True) and m['clip_samples']==0 for m in r['baseline'])
 row['technical_pass']=bool(row['duration_target_pass'] and (r['selected'] or normal))
 row['sustained_triggered']=any(x.get('kind')=='V44_sustained_register' for x in r.get('regions',[]))
 save();print(k,json.dumps(row,ensure_ascii=False),flush=True);return row
try:
 save();prepare();s=stage('SHORT')
 if s['technical_pass']:stage('LONG')
 else:report['stages']['LONG']={'decision':'HOLD short acceptance gate failed; no long TTS'}
except Exception as e:
 report['execution_error']=str(e);raise
finally:save()
