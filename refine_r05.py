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
work=Path('/tmp/female_cpu_r05');work.mkdir()
src=work/'src'
run(['git','clone','--recurse-submodules','https://github.com/ServeurpersoCom/qwentts.cpp.git',src])
run(['git','-C',src,'checkout','--detach','f7e9ad57e01b2fb6a3f55785d683e09a19cc0153'])
run(['git','-C',src,'submodule','update','--init','--recursive'])
run(['cmake','-S',src,'-B',src/'build','-DCMAKE_BUILD_TYPE=Release','-DGGML_BLAS=OFF','-DGGML_CUDA=OFF','-DGGML_VULKAN=OFF'])
run(['cmake','--build',src/'build','--config','Release','-j','4'])
models={'qwen-talker-1.7b-base-Q8_0.gguf':'4b9a33a236908dd9435a42f7a396e38038329d053b704342a6413c08544c4fda','qwen-tokenizer-12hz-Q8_0.gguf':'1883beeed99348fc35e23dd225e9082f93f6f8c109330a33d935baa8acdbfd94'}
revision='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
for n,h in models.items():
 p=work/n;run(['curl','-fL','--silent','--show-error','-o',p,'https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/'+revision+'/'+n])
 assert p.read_bytes()[:4]==b'GGUF' if p.stat().st_size<4096 else p.open('rb').read(4)==b'GGUF'
 assert sha(p)==h
out=root/'r05_results';out.mkdir()
trans=work/'ref_text.txt';trans.write_text(original['script'],encoding='utf-8')
binary=src/'build/qwen-tts'
base,codec=[work/n for n in models]
text='낯선 길 끝에서 오래된 벚나무를 만났습니다. 봄바람이 스쳐 지나가자 작은 꽃잎이 천천히 떨어졌습니다. 그렇게 평범한 하루가 마음에 오래 남았습니다.'
def info(path):
 b=subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=sample_rate,channels','-of','json',path],text=True);p=json.loads(b);d=float(p['format']['duration']);s=p['streams'][0]
 x=array.array('f');x.frombytes(subprocess.check_output(['ffmpeg','-v','error','-i',path,'-f','f32le','-acodec','pcm_f32le','-']))
 assert int(s['sample_rate'])==24000 and s['channels']==1 and d>0.2 and x and all(math.isfinite(v) for v in x)
 peak=max(map(abs,x));clip=sum(abs(v)>=1 for v in x);assert peak>1e-5 and not clip
 return dict(duration_s=d,sample_rate=24000,channels=1,peak=peak,clipping_samples=clip,sha256=sha(path))
def synth(n,t,temp,sub):
 p=out/(n+'.wav');start=time.monotonic()
 run([binary,'--model',base,'--codec',codec,'--device','CPU','--lang','Korean','--ref-wav',ref,'--ref-text',trans,'--seed','5281','--temp',str(temp),'--sub-temp',str(sub),'--format','wav24','-o',p],input=t.encode('utf-8'),timeout=1800)
 d=info(p);d.update(name=n,text=t,temp=temp,sub_temp=sub,seed=5281,elapsed_s=time.monotonic()-start);return d
pilot=synth('PILOT','봄바람이 지나갑니다. 마음에도 작은 온기가 찾아옵니다.',0.9,0.9);assert 1.5<pilot['duration_s']<20
a=synth('R05_BASELINE',text,0.9,0.9)
b=synth('R05_STABILITY',text,0.72,0.8)
def loud(p):
 t=subprocess.run(['ffmpeg','-hide_banner','-i',p,'-af','loudnorm=I=-20:TP=-1:LRA=11:print_format=json','-f','null','-'],text=True,capture_output=True,check=True).stderr
 return json.loads(re.search(r'\{\s*"input_i".*?\}',t,re.S).group())
stats=[loud(out/(x['name']+'.wav')) for x in [a,b]]
target=min(-20,min(float(x['input_i'])-float(x['input_tp'])-1 for x in stats))
for i,x in enumerate([a,b],1):
 p=out/(x['name']+'.wav');dst=out/f'COMPARE_{i}.wav';gain=target-float(stats[i-1]['input_i'])
 run(['ffmpeg','-n','-v','error','-i',p,'-af',f'volume={gain}dB','-c:a','pcm_s24le',dst]);x['compare']=info(dst);x['loudness']=loud(dst)
run(['ffmpeg','-n','-v','error','-i',out/'COMPARE_1.wav','-i',out/'COMPARE_2.wav','-filter_complex','anullsrc=r=24000:cl=mono:d=1.2[s];[0:a][s][1:a]concat=n=3:v=0:a=1[a]','-map','[a]','-c:a','libmp3lame','-b:a','192k',out/'R05_ENGINE_COMPARE.mp3'])
assert sha(ref)==ref_sha
qc={'selected_reference':'R04 A02 (user blind #3)','reference_sha256':ref_sha,'reference_text':'original synthesis prompt; transcript listening/ASR not yet verified','model_revision':revision,'models':models,'source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153','binary_sha256':sha(binary),'device':'CPU','pilot':pilot,'candidates':[a,b],'target_lufs':target,'identity_and_pronunciation':'pending independent listening; no MASTER','additional_paid_api':False,'commercial_rights':'research only, pending audit'}
(out/'QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2))
(out/'MANIFEST.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},indent=2))
print(json.dumps(qc,ensure_ascii=False),flush=True)
