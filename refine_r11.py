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
work=Path('/tmp/female_cpu_r11');work.mkdir()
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
out=root/'r11_results';out.mkdir()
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

previous=root/'r10_results'; m=json.loads((previous/'MANIFEST.json').read_text())
for n,h in m.items(): assert sha(previous/n)==h,n
canonical='곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.'
phonetic='겨테 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.'
items=[]; failures=[]; provenance={}
def trial(name,text,precision):
 d=synth(name,text,0.72,0.8,5281);d.update(text=canonical,input_text=text,precision=precision);items.append(d)
trial('Q8_PHONETIC',phonetic,'Q8')
# Only temporary downloaded Q8 weights are removed; approved source WAVs are untouched.
base.unlink();codec.unlink()
try:
 assert shutil.disk_usage(work).free>5_000_000_000,'insufficient free disk for BF16'
 paths=[]
 for n in ['qwen-talker-1.7b-base-BF16.gguf','qwen-tokenizer-12hz-BF16.gguf']:
  p=work/n;url='https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/'+revision+'/'+n
  headers=subprocess.run(['curl','-fsIL',url],capture_output=True,text=True,check=True).stdout
  matches=re.findall(r'(?im)^x-linked-etag:\s*"?([a-f0-9]{64})"?\s*$',headers)
  run(['curl','-fL','--silent','--show-error','-o',p,url])
  assert p.open('rb').read(4)==b'GGUF'
  h=sha(p)
  if matches: assert h==matches[-1]
  provenance[n]={'sha256':h,'lfs_header_verified':bool(matches),'size_bytes':p.stat().st_size}
  paths.append(p)
 base,codec=paths
 for n,t in [('BF16_CANONICAL',canonical),('BF16_PHONETIC',phonetic)]:
  try: trial(n,t,'BF16')
  except Exception as e: failures.append({'candidate':n,'error':str(e)})
except Exception as e: failures.append({'stage':'BF16 setup','error':str(e)})
for n,h in m.items(): assert sha(previous/n)==h,n
assert sha(ref)==ref_sha
qc={'status':'R11 diagnostic only; R09 rejected by user; R10 not adopted','user_issue':'word breakup and pitch changes at 18–36 sec','canonical_script':canonical,'phonetic_test_input':phonetic,'control_reference':'R10 CONTROL_ORIGINAL_REF.wav','control_sha256':m['CONTROL_ORIGINAL_REF.wav'],'original_reference_sha256':ref_sha,'revision':revision,'q8_models':models,'bf16_models':provenance,'candidates':items,'failures':failures,'method':'isolate grapheme input and quantization; same synthetic speaker anchor, seed, temperature; no pitch postprocessing','paid_api_used':False,'rights':'research only; no MASTER'}
(out/'QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2))
print(json.dumps(qc,ensure_ascii=False),flush=True)
