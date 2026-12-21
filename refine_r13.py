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
work=Path('/tmp/female_cpu_r13');work.mkdir()
src=work/'src'
run(['git','clone','--recurse-submodules','https://github.com/ServeurpersoCom/qwentts.cpp.git',src])
run(['git','-C',src,'checkout','--detach','f7e9ad57e01b2fb6a3f55785d683e09a19cc0153'])
run(['git','-C',src,'submodule','update','--init','--recursive'])
run(['cmake','-S',src,'-B',src/'build','-DCMAKE_BUILD_TYPE=Release','-DGGML_BLAS=OFF','-DGGML_CUDA=OFF','-DGGML_VULKAN=OFF'])
run(['cmake','--build',src/'build','--config','Release','-j','4'])
models={'qwen-talker-1.7b-base-BF16.gguf':'7f4567113f3aa07e842fac6d17a10a98cf3d0068c0871ac245ac9befc63affa5','qwen-tokenizer-12hz-BF16.gguf':'cc04d7352ff4cb339435cdccf59cf38e6e92f3cf789bc94a6a1b467093bafa18'}
revision='b7ee2e8c7459c3bea99da23e3d178125a7d1713c'
assert shutil.disk_usage(work).free>5_000_000_000
for n,h in models.items():
 p=work/n;run(['curl','-fL','--silent','--show-error','-o',p,'https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/'+revision+'/'+n])
 assert p.read_bytes()[:4]==b'GGUF' if p.stat().st_size<4096 else p.open('rb').read(4)==b'GGUF'
 assert sha(p)==h
out=root/'r13_results';out.mkdir()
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

# Two independent high-intonation sentence interventions. Reuse selected short sentence as-is.
r11=root/'r11_results';m=json.loads((r11/'MANIFEST.json').read_text())
r12=root/'r12_results';m12=json.loads((r12/'MANIFEST.json').read_text())
for folder,manifest in [(r11,m),(r12,m12)]:
 for n,h in manifest.items(): assert sha(folder/n)==h,n
anchor=r11/'BF16_PHONETIC.wav'
assert sha(anchor)=='9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3'
anchor_text=work/'selected_ref_text.txt'
anchor_text.write_text('곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.',encoding='utf-8')
q12=json.loads((r12/'QC.json').read_text())
s4=next(x['text'] for x in q12['candidates'] if x['name']=='S04_BF16')
t=s4.split('. ')[-1]
assert t=='그때야 비로소 평범했던 하루의 가치를 깨닫습니다.'
items=[]
for name,temp,sub,a,at in [('SELECTED_ANCHOR_BASE',0.72,0.8,anchor,anchor_text),('SELECTED_ANCHOR_LOW',0.55,0.6,anchor,anchor_text),('ORIGINAL_ANCHOR_LOW',0.55,0.6,ref,trans)]:
 d=synth(name,t,temp,sub,5281,a,at); d.update(precision='BF16');items.append(d)
for folder,manifest in [(r11,m),(r12,m12)]:
 for n,h in manifest.items(): assert sha(folder/n)==h,n
assert sha(ref)==ref_sha
qc={'status':'R13 targeted pitch structure diagnostic; R12 user reports pitch issue remaining, pronunciation not reported as remaining','method':'reuse selected R11 exact second sentence for paragraph 3; synthesize paragraph 4 second sentence with selected R11 anchor and decreased temperature comparison; original anchor low temperature control; no pitch postprocessing','selected_R11_sha256':sha(anchor),'selected_R11_anchor_text':anchor_text.read_text(),'reference_sha256':ref_sha,'models':models,'revision':revision,'source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153','protected_R12_sha256':m12,'candidates':items,'paid_api_used':False,'rights':'research only; no MASTER'}
(out/'QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2))
print(json.dumps(qc,ensure_ascii=False),flush=True)
