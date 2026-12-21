import pathlib, subprocess, hashlib, json, time, os, shutil, math, array, re
from pathlib import Path
root=Path.cwd()
ref=root/'results/A02_RAW.wav'
ref_sha='fa819c187e84a1caa0d1f075832ffc11612ba93d56ac084c0c5ca754dad8a1b9'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(a,**kw):
 print('RUN',a,flush=True);return subprocess.run(list(map(str,a)),check=True,**kw)
assert sha(ref)==ref_sha
profile=json.loads((root/'results/MEASURED.json').read_text())
original=next(x for x in profile if x['blind']==3)
assert original['id']=='A02' and original['sha256']==ref_sha
work=Path('/tmp/female_cpu_v2');work.mkdir()
src=work/'src'
models={'qwen-talker-1.7b-base-BF16.gguf':'7f4567113f3aa07e842fac6d17a10a98cf3d0068c0871ac245ac9befc63affa5','qwen-tokenizer-12hz-BF16.gguf':'cc04d7352ff4cb339435cdccf59cf38e6e92f3cf789bc94a6a1b467093bafa18'}
revision='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
out=root/'voice_qc_v2_results';out.mkdir()
trans=work/'ref_text.txt';trans.write_text(original['script'],encoding='utf-8')
binary=src/'build/qwen-tts'
base,codec=[work/n for n in models]
selected=root/'r05_results/R05_STABILITY.wav'
assert sha(selected)=='7401059ab765fd7b1bbbe71f5e6fbb1157e9f705360393651ddde62c2b47083f'
def info(path):
 b=subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=sample_rate,channels','-of','json',path],text=True);p=json.loads(b);d=float(p['format']['duration']);s=p['streams'][0]
 x=array.array('f');x.frombytes(subprocess.check_output(['ffmpeg','-v','error','-i',path,'-f','f32le','-acodec','pcm_f32le','-']))
 assert int(s['sample_rate'])==24000 and s['channels']==1 and d>0.2 and x and all(math.isfinite(v) for v in x)
 peak=max(map(abs,x));clip=sum(abs(v)>=1 for v in x);assert peak>1e-5 and not clip
 return dict(duration_s=d,sample_rate=24000,channels=1,peak=peak,clipping_samples=clip,sha256=sha(path))
def synth(n,t,temp,sub,seed=5281,anchor=ref,anchor_text=trans):
 p=out/(n+'.wav');start=time.monotonic()
 run([binary,'--model',base,'--codec',codec,'--device','CPU','--lang','Korean','--ref-wav',anchor,'--ref-text',anchor_text,'--seed',str(seed),'--temp',str(temp),'--sub-temp',str(sub),'--format','wav24','-o',p],input=t.encode('utf-8'),timeout=1800)
 d=info(p);d.update(name=n,text=t,temp=temp,sub_temp=sub,seed=seed,anchor_sha256=sha(anchor),elapsed_s=time.monotonic()-start);return d

from voice_qc import profile as calibrate
from voice_auto_loop import process
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
import wave,numpy as np
r11=root/'r11_results'; r13=root/'r13_results'
manifest11=json.loads((r11/'MANIFEST.json').read_text());manifest13=json.loads((r13/'MANIFEST.json').read_text())
for folder,m in [(r11,manifest11),(r13,manifest13)]:
 for n,h in m.items():assert sha(folder/n)==h,n
anchor=r11/'BF16_PHONETIC.wav';assert sha(anchor)=='9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3'
baseline=r13/'SELECTED_ANCHOR_BASE.wav';assert sha(baseline)=='d89802423bbb4e839222edec6afda7ec115feeeb6dd21703e2ea984b24576f27'
anchor_text=work/'selected_ref_text.txt';anchor_text.write_text('곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.',encoding='utf-8')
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
def adapter(target,cfg,path):
 prepare()
 result=synth(path.stem,target['text'],cfg['temp'],cfg['sub'],cfg['seed'],anchor,anchor_text)
 assert res_path(path)==path
 assert sha(path)==result['sha256']
 return path
def res_path(p):return out/p.name
prof=calibrate(anchor)
targets=[{'id':'CONTROL','wav':str(anchor),'sha256':sha(anchor),'text':anchor_text.read_text(),'attempts':[]},{'id':'PITCH_TARGET','wav':str(baseline),'sha256':sha(baseline),'text':'그때야 비로소 평범했던 하루의 가치를 깨닫습니다.','attempts':[{'seed':5282,'temp':0.72,'sub':0.8},{'seed':5283,'temp':0.72,'sub':0.8}]}]
results=[process(t,prof,adapter,recognize,out) for t in targets]
for folder,m in [(r11,manifest11),(r13,manifest13)]:
 for n,h in m.items():assert sha(folder/n)==h,n
assert sha(ref)==ref_sha
report={'status':'actual bounded automatic synthesis and QC; no MASTER','profile':prof,'results':results,'model_sha256':models,'source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153','paid_api_used':False,'limitations':'exact ASR does not prove speech perception or voice identity; fresh synthesis only for flagged female target; no DAMON data; automatic candidate selection remains provisional'}
(out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False),flush=True)
assert results[0]['reason']=='no_pitch_anomaly' and not results[0]['changed']
assert len(results[1]['attempts'])>=1 and any('measurement' in x for x in results[1]['attempts']), 'no actual synthesized candidate verified'
