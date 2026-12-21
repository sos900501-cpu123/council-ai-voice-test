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
work=Path('/tmp/female_cpu_r12');work.mkdir()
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
out=root/'r12_results';out.mkdir()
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

# Preserve original segments and selected R11 WAV. Only new test outputs written.
previous=root/'r11_results'; m=json.loads((previous/'MANIFEST.json').read_text())
for n,h in m.items(): assert sha(previous/n)==h,n
assert m['BF16_PHONETIC.wav']=='9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3'
r8=root/'r08_results'; old=json.loads((r8/'MANIFEST.json').read_text())
for n,h in old.items(): assert sha(r8/n)==h,n
q8=json.loads((r8/'QC.json').read_text())
s3,s4=[q8['segments'][i]['text'] for i in [2,3]]
assert '곁에 있는' in s3
p3=s3.replace('곁에 있는','겨테 있는',1)
items=[]
for name,canonical,phonetic in [('S03_BF16',s3,p3),('S04_BF16',s4,s4),('MID_CONTINUOUS_BF16',s3+' '+s4,p3+' '+s4)]:
 d=synth(name,phonetic,0.72,0.8,5281)
 d.update(text=canonical,input_text=phonetic,precision='BF16')
 items.append(d)
for n,h in m.items(): assert sha(previous/n)==h,n
for n,h in old.items(): assert sha(r8/n)==h,n
assert sha(ref)==ref_sha
qc={'status':'R12 middle section diagnostic; user chose R11 candidate 2; not MASTER','method':'BF16 selected candidate settings; original synthetic anchor; phonetic input correction only for previously disputed term; paragraph split vs continuous context; no pitch or speed processing','selected_R11_sha256':m['BF16_PHONETIC.wav'],'reference_sha256':ref_sha,'models':models,'revision':revision,'source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153','protected_R08_sha256':old,'candidates':items,'paid_api_used':False,'rights':'research only; no MASTER'}
(out/'QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2))
print(json.dumps(qc,ensure_ascii=False),flush=True)
