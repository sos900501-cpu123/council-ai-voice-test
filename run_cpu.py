"""CPU-only Qwen3-TTS VoiceDesign runner. No paid API calls."""
import argparse, array, hashlib, json, os, pathlib, platform, random, re, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROFILE=json.loads((ROOT/'VOICE_PROFILE.json').read_text(encoding='utf-8'))
REPO='https://github.com/ServeurpersoCom/qwentts.cpp.git'
HF='https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/'+PROFILE['model_revision']+'/'
WEIGHTS={
 'qwen-talker-1.7b-voicedesign-Q8_0.gguf':'575610ab1ddcca4dca6bd9a64bcd859d93bbad8764f9cab24e1dbc0c51f62276',
 'qwen-tokenizer-12hz-Q8_0.gguf':'1883beeed99348fc35e23dd225e9082f93f6f8c109330a33d935baa8acdbfd94'
}
def digest(p):
 with p.open('rb') as f:
  return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hash_stream(f)
def hash_stream(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def check_model(p,sha):
 if not p.is_file():return False
 with p.open('rb') as f:
  if f.read(4)!=b'GGUF':return False
 return digest(p)==sha
def preflight(work):
 return {'os':platform.platform(),'cpu_count':os.cpu_count(),'free_bytes':shutil.disk_usage(work).free,'tools':{c:shutil.which(c) for c in ['git','cmake','g++','curl','ffmpeg','ffprobe']},'model_present':{n:(work/'models'/n).is_file() for n in WEIGHTS},'binary_present':(work/'source'/'build'/'qwen-tts').is_file(),'paid_api':False,'synthesis':'NOT_RUN'}
def run(args,**kw):
 print('RUN', ' '.join(map(str,args)),flush=True)
 return subprocess.run(list(map(str,args)),check=True,**kw)
def setup(work):
 env=preflight(work)
 missing=[k for k,v in env['tools'].items() if not v]
 if missing:raise RuntimeError('Missing required programs: '+', '.join(missing))
 if env['free_bytes']<5_000_000_000:raise RuntimeError('At least 5 GB free disk recommended before setup')
 source=work/'source'
 if not source.exists():run(['git','clone','--recurse-submodules',REPO,source])
 else:
  remote=subprocess.check_output(['git','-C',str(source),'remote','get-url','origin'],text=True).strip()
  if remote!=REPO:raise RuntimeError('Unexpected source origin; no overwrite')
 if not (source/'build'/'qwen-tts').is_file():
  run(['cmake','-S',source,'-B',source/'build','-DCMAKE_BUILD_TYPE=Release','-DGGML_BLAS=OFF','-DGGML_CUDA=OFF','-DGGML_VULKAN=OFF'])
  run(['cmake','--build',source/'build','--config','Release','-j',str(min(os.cpu_count() or 2,4))])
 for n,h in WEIGHTS.items():
  p=work/'models'/n;p.parent.mkdir(exist_ok=True)
  if p.exists():
   if not check_model(p,h):raise RuntimeError('Model mismatch, preserve for inspection: '+str(p))
   continue
  tmp=p.with_suffix('.part')
  if tmp.exists():raise RuntimeError('Incomplete download exists; inspect before retry: '+str(tmp))
  run(['curl','--fail','--location','--silent','--show-error','--output',tmp,HF+n])
  if not check_model(tmp,h):raise RuntimeError('Model SHA mismatch; preserve partial for inspection')
  tmp.rename(p)
 commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
 binary=source/'build'/'qwen-tts'
 if not binary.exists():raise RuntimeError('Build produced no executable')
 write(work/'ENGINE_CONFIG.json',{'repo':REPO,'commit':commit,'binary_sha256':digest(binary),'models':WEIGHTS,'revision':PROFILE['model_revision'],'backend':'CPU','model_license':'Apache-2.0','engine_license':'MIT','paid_api':False})
 return binary
def wav_info(path):
 r=subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)],capture_output=True,text=True,check=True)
 d=json.loads(r.stdout);s=d['streams'][0]
 duration=float(d['format']['duration'])
 if int(s['sample_rate'])!=24000 or int(s['channels'])!=1 or not duration>0.2:raise RuntimeError('Invalid Qwen audio')
 # FFmpeg decode float with finite and amplitude checks, independent of WAV encoding
 data=subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','f32le','-acodec','pcm_f32le','-'],capture_output=True,check=True).stdout
 x=array.array('f');x.frombytes(data)
 import math
 if not x or not all(math.isfinite(v) for v in x) or max(map(abs,x))<1e-5:raise RuntimeError('Audio empty, silent or nonfinite')
 return {'duration_s':duration,'sample_rate':int(s['sample_rate']),'channels':int(s['channels']),'sample_peak':max(map(abs,x)),'clipping_samples':sum(abs(v)>=1 for v in x),'sha256':digest(path)}
def synth(work,binary,out,c,text,label):
 models=work/'models';talk,codec=[models/n for n in WEIGHTS]
 path=out/(label+'.wav');log=out/(label+'.log')
 if path.exists() or log.exists():raise FileExistsError(path)
 args=[binary,'--model',talk,'--codec',codec,'--device','CPU','--lang','Korean','--seed',str(c['seed']),'--instruct',c['instruct'],'--format','wav24','-o',path]
 start=time.monotonic()
 with log.open('xb') as f:
  run(args,input=text.encode('utf-8'),stdout=f,stderr=subprocess.STDOUT,timeout=1800)
 info=wav_info(path);info.update(id=c['id'],seed=c['seed'],elapsed_s=time.monotonic()-start,script=text)
 if info['clipping_samples']:raise RuntimeError('Clipping detected; stop expansion')
 return info
def loudness(path):
 r=subprocess.run(['ffmpeg','-hide_banner','-i',str(path),'-af','loudnorm=I=-19:TP=-1:LRA=11:print_format=json','-f','null','-'],capture_output=True,text=True,check=True)
 m=re.search(r'\{\s*"input_i".*?\}',r.stderr,re.S)
 if not m:raise RuntimeError('Loudness data missing')
 return json.loads(m.group())
def audition(raw,out):
 import math
 stats=loudness(raw)
 gain=min(-19-float(stats['input_i']),-1-float(stats['input_tp']))
 if not math.isfinite(gain):raise RuntimeError('Invalid gain')
 run(['ffmpeg','-n','-v','error','-i',raw,'-af',f'volume={gain}dB','-c:a','pcm_s24le',out])
 return loudness(out)
def compare(out,rows):
 paths=[]
 for i,row in enumerate(rows,1):
  p=out/f'BLIND_{i}.wav';row['audition']=audition(out/(row['id']+'_RAW.wav'),p);row['audition_sha256']=digest(p);paths.append(p)
 # Normalize comparison format through FFmpeg rather than Python WAV extensible handling.
 args=['ffmpeg','-n','-v','error']
 for p in paths:args+=['-i',p]
 chain='[0:a]aformat=sample_rates=24000:channel_layouts=mono[a0];[1:a]aformat=sample_rates=24000:channel_layouts=mono[a1];[2:a]aformat=sample_rates=24000:channel_layouts=mono[a2];anullsrc=r=24000:cl=mono:d=1.2[s0];anullsrc=r=24000:cl=mono:d=1.2[s1];[a0][s0][a1][s1][a2]concat=n=5:v=0:a=1[out]'
 run(args+['-filter_complex',chain,'-map','[out]','-c:a','pcm_s24le',out/'BLIND_COMPARE.wav'])
 run(['ffmpeg','-n','-v','error','-i',out/'BLIND_COMPARE.wav','-c:a','libmp3lame','-b:a','192k',out/'BLIND_COMPARE.mp3'])
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--work',default=str(ROOT/'CPU_WORK'))
 a.add_argument('--preflight',action='store_true')
 a.add_argument('--setup',action='store_true',help='Download public open-weight files and build; no paid services')
 a.add_argument('--run',action='store_true',help='Use locally verified models and existing executable only')
 args=a.parse_args()
 work=Path(args.work).resolve();work.mkdir(parents=True,exist_ok=True)
 if args.preflight:
  print(json.dumps(preflight(work),ensure_ascii=False,indent=2));return
 if not (args.setup or args.run):a.print_help();return
 if args.setup:setup(work)
 if not args.run:return
 binary=work/'source'/'build'/'qwen-tts'
 if not binary.is_file():raise RuntimeError('No executable: setup required')
 cfg=json.loads((work/'ENGINE_CONFIG.json').read_text())
 if cfg['binary_sha256']!=digest(binary):raise RuntimeError('Executable SHA mismatch')
 for n,h in WEIGHTS.items():
  if not check_model(work/'models'/n,h):raise RuntimeError('Model verification failed: '+n)
 out=work/('R03_RESULT_'+str(time.time_ns()));out.mkdir()
 write(out/'VOICE_PROFILE.json',PROFILE);write(out/'ENGINE_CONFIG.json',cfg)
 try:
  first=PROFILE['candidates'][0]
  pilot=synth(work,binary,out,first,'오늘도 당신에게 따뜻한 기억으로 남기를 바랍니다.','PILOT')
  write(out/'PILOT_METRICS.json',pilot)
  if not 2<=pilot['duration_s']<=20:raise RuntimeError('Pilot duration outside sanity band')
  order=list(PROFILE['candidates']);random.Random(20261222).shuffle(order)
  rows=[]
  for c in order:
   row=synth(work,binary,out,c,PROFILE['text'],c['id']+'_RAW')
   row['blind']=len(rows)+1;rows.append(row);write(out/'MEASURED.json',rows)
  compare(out,rows);write(out/'MEASURED.json',rows)
  write(out/'PROJECT_STATE.json',{'status':'ACTUAL_AUDIO_CREATED_LISTENING_PENDING','master_registered':False,'rights':'C0 research only; final commercial audit pending','pronunciation':'not verified','paid_api':False})
  write(out/'MANIFEST.json',{p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()})
  archive=shutil.make_archive(str(out),'zip',out);print('RESULT',archive)
 except Exception as exc:
  write(out/'PROJECT_STATE.json',{'status':'FAILED_OR_PARTIAL','error':repr(exc),'master_registered':False});raise
if __name__=='__main__':main()
