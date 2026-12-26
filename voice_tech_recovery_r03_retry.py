import sys,os,hashlib,json,time,shutil,subprocess,tempfile,traceback,importlib.metadata as md
from pathlib import Path
root=Path.cwd(); out=root/'voice_tech_recovery_r03_retry_results';out.mkdir()
work=Path(tempfile.mkdtemp(prefix='female_r03_'))
sys.path[:0]=[str(root/'voice_qc_v2'),str(root/'voice_qc_v44')]
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(a,**kw):print('RUN',a,flush=True);return subprocess.run(list(map(str,a)),check=True,**kw)
models={'qwen-talker-1.7b-base-BF16.gguf':'7f4567113f3aa07e842fac6d17a10a98cf3d0068c0871ac245ac9befc63affa5','qwen-tokenizer-12hz-BF16.gguf':'cc04d7352ff4cb339435cdccf59cf38e6e92f3cf789bc94a6a1b467093bafa18'}
revision='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
commit='f7e9ad57e01b2fb6a3f55785d683e09a19cc0153'
anchor=root/'r11_results/BF16_PHONETIC.wav'
anchor_text='곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.'
expected='아침 햇살이 창가에 내려앉았습니다. 오늘도 천천히 걸어 봅니다.'
prior=root/'voice_qc_v41_results/REPORT.json'; v44=root/'voice_qc_v44_results/REPORT.json'
protected={anchor:'9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3',prior:'ff2708c18b9d9c32693ff817cb7b83f05ae049336ee3050030a92297ca675c47',v44:'c4d72d7896336e1da924572424149a9c34d0129aae1b71f3968438a93248e671',root/'voice_qc_v44/engine.py':'899957f61424a734fd3891964f90e2919f1d0d84c07fcc80541cab08438c3b15',root/'voice_qc_v2/voice_qc.py':'fea76c85f1a3133b38cdf44070d03e5a597459124bbd472bb78ae4abb81988bb'}
report={'scope':'female A recovery; DAMON not used; no retuning or master approval','qc_source_note':'Historical V44/V45/V46 remote blob bc446b1f8c236d55abcde8361a736ba3772df9f9 verified equal; checkpoint has one extra trailing blank line. No source change.','expected':expected,'model_revision':revision,'source_commit':commit,'protected_expected':{str(p.relative_to(root)):h for p,h in protected.items()},'stages':{},'paid_api_used':False,'human_listening':'HOLD','commercial_rights':'HOLD','durable_weight_storage':'HOLD: runner temporary; original upstream references and hashes recorded'}
def save():
 report['protected_after']={str(p.relative_to(root)):sha(p) if p.is_file() else None for p in protected}
 report['protected_unchanged']=report['protected_after']==report['protected_expected']
 (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'MANIFEST.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'},indent=2))
def stage(name,fn):
 try:report['stages'][name]={'status':'PASS','result':fn()}
 except Exception as e:report['stages'][name]={'status':'FAIL','error':str(e),'traceback':traceback.format_exc()};print(traceback.format_exc(),flush=True)
 finally:save()
 return report['stages'][name]['status']=='PASS'
save()
import numpy as np
from scipy.signal import resample_poly
import parselmouth
from faster_whisper import WhisperModel
from huggingface_hub import HfApi,snapshot_download
from voice_qc import profile,normalize,edit
from engine import process,read_pcm,POLICY
report['runtime']={k:md.version(k) for k in ['numpy','scipy','praat-parselmouth','faster-whisper','ctranslate2','huggingface-hub']}
assert report['protected_unchanged']
profiles=[json.loads(prior.read_text())[k] for k in ('old_profile','multi_profile')]
assert profile(anchor)==profiles[0]
assert POLICY==json.loads(v44.read_text())['policy']
src=work/'src'; base,codec=[work/n for n in models]; raw=out/'FEMALE_R03_RAW.wav'
def build():
 run(['git','clone','--recurse-submodules','https://github.com/ServeurpersoCom/qwentts.cpp.git',src])
 run(['git','-C',src,'checkout','--detach',commit]);run(['git','-C',src,'submodule','update','--init','--recursive'])
 run(['cmake','-S',src,'-B',src/'build','-DCMAKE_BUILD_TYPE=Release','-DGGML_BLAS=OFF','-DGGML_CUDA=OFF','-DGGML_VULKAN=OFF'])
 run(['cmake','--build',src/'build','--config','Release','-j','4'])
 return {'binary_sha256':sha(src/'build/qwen-tts'),'source_commit':subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],text=True).strip()}
def download(n,h):
 p=work/n;run(['curl','-fL','--silent','--show-error','--max-time','360','-o',p,'https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/'+revision+'/'+n])
 with p.open('rb') as f:assert f.read(4)==b'GGUF'
 actual=sha(p);assert actual==h,(actual,h)
 return {'bytes':p.stat().st_size,'sha256':actual}
b=stage('qwentts_build',build)
m=[stage(n,lambda n=n,h=h:download(n,h)) for n,h in models.items()]
def synth():
 ref=work/'ref.txt';ref.write_text(anchor_text)
 t=time.monotonic()
 run([src/'build/qwen-tts','--model',base,'--codec',codec,'--device','CPU','--lang','Korean','--ref-wav',anchor,'--ref-text',ref,'--seed','5290','--temp','0.72','--sub-temp','0.8','--format','wav24','-o',raw],input=expected.encode(),timeout=240)
 sr,z=read_pcm(raw);assert sr==24000 and len(z)>0 and np.max(np.abs(z))>0
 return {'duration_s':len(z)/sr,'sample_rate':sr,'sha256':sha(raw),'peak':float(np.max(np.abs(z)))/8388608,'elapsed_s':time.monotonic()-t,'settings':{'seed':5290,'temp':.72,'sub_temp':.8}}
if b and all(m):stage('fresh_synthesis',synth)
def praat():
 p=raw if raw.exists() else anchor
 sr,z=read_pcm(p);snd=parselmouth.Sound(z.astype(float)/8388608,sampling_frequency=sr)
 pitch=snd.to_pitch(time_step=.01,pitch_floor=75,pitch_ceiling=450);f=pitch.selected_array['frequency'];f=f[f>0];assert len(f)>25
 return {'audio':p.name,'praat_version':parselmouth.PRAAT_VERSION,'voiced_frames':len(f),'median_hz':float(np.median(f)),'p10_hz':float(np.quantile(f,.1)),'p90_hz':float(np.quantile(f,.9))}
stage('praat',praat)
def asr(name,rev):
 repo='Systran/faster-whisper-'+name
 rev=rev or HfApi().model_info(repo).sha
 path=Path(snapshot_download(repo_id=repo,revision=rev,cache_dir=work/'hf',allow_patterns=['config.json','model.bin','tokenizer.json','preprocessor_config.json','vocabulary.*']))
 files={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in path.iterdir() if p.is_file()}
 model=WhisperModel(str(path),device='cpu',compute_type='int8',cpu_threads=4)
 def recognize(p):
  sr,z=read_pcm(p);assert sr==24000
  audio=resample_poly(z.astype(np.float32)/8388608,2,3).astype(np.float32)
  s,_=model.transcribe(audio,language='ko',beam_size=5,condition_on_previous_text=False)
  return ' '.join(x.text for x in s)
 def check(p,target):
  txt=recognize(p);n=len(normalize(target));e=edit(normalize(target),normalize(txt))
  return {'transcript':txt,'errors':e,'chars':n,'cer':e/n,'file':p.name}
 result={'repo':repo,'revision':rev,'files':files,'control':check(anchor,anchor_text)}
 if raw.exists():
  result['fresh']=check(raw,expected)
  if name=='small':
   result['frozen_v44']=process(raw,out/'V44_QC',profiles,expected,recognize)
  elif (out/'V44_QC/OUTPUT.wav').exists():result['output']=check(out/'V44_QC/OUTPUT.wav',expected)
 del model
 return result
stage('whisper_small',lambda:asr('small',None))
stage('whisper_large_v3',lambda:asr('large-v3','edaa852ec7e145841d8ffdb056a99866b5f0a478'))
try:
 s=report['stages']['whisper_small']['result'];l=report['stages']['whisper_large_v3']['result'];q=s['frozen_v44']
 normal=q['baseline_errors']==0 and all(x['status']=='measured' and not x.get('pitch_review',True) and x['clip_samples']==0 for x in q['baseline'])
 report['quality_candidate_pass']=bool((normal or q['selected']) and l['output']['errors']==0)
except Exception:report['quality_candidate_pass']=False
save()
assert report['protected_unchanged']
print(json.dumps({k:v['status'] for k,v in report['stages'].items()}),flush=True)
