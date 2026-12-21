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
work=Path('/tmp/female_cpu_r10');work.mkdir()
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
out=root/'r10_results';out.mkdir()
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

previous=root/'r08_results'; m=json.loads((previous/'MANIFEST.json').read_text())
for n,h in m.items(): assert sha(previous/n)==h,n
pqc=json.loads((previous/'QC.json').read_text()); anchor=previous/'S01.wav'
assert sha(anchor)=='a9f31c9d4c630904fcf00f4d11de2fea6396366540f7ad03f1bb5e5162a0199c'
anchor_text=work/'alternate_ref_text.txt';anchor_text.write_text(pqc['segments'][0]['text'],encoding='utf-8')
t3,t4=[pqc['segments'][i]['text'] for i in [2,3]]
sentences=[x.strip()+'.' for t in [t3,t4] for x in t.split('.') if x.strip()]
assert len(sentences)==4 and ' '.join(sentences)==t3+' '+t4
items=[]
# A: short sentence diagnostic with original anchor, isolate effect of segmentation on the disputed word.
items.append(synth('CONTROL_ORIGINAL_REF',sentences[1],0.72,0.8,5281))
# B: alternate, same-synthetic-speaker anchor from the previously accepted unflagged first paragraph.
for i,t in enumerate(sentences,1): items.append(synth(f'MID_{i:02d}',t,0.72,0.8,5281,anchor,anchor_text))
for n,h in m.items(): assert sha(previous/n)==h,n
assert sha(ref)==ref_sha and sha(anchor)==m['S01.wav']
qc={'status':'R09 explicitly rejected by user; R10 diagnostic candidate only','user_issue':'both word breakup and pitch inconsistency remain at 18–36 sec','baseline_source_sha256':m['R08_INDEPENDENT.wav'],'original_reference_sha256':ref_sha,'alternate_reference_sha256':sha(anchor),'alternate_reference_text':pqc['segments'][0]['text'],'alternate_reference_source':'R08 S01 same synthetic voice, unflagged first paragraph, ASR exact, approximate F0 mean 199.4Hz','device':'CPU','models':models,'revision':revision,'source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153','sentences':sentences,'candidates':items,'preserved_original_segment_ids':['S01','S02','S05','S06'],'method':'single sentence synthesis and alternative reference; control original reference same sentence; no pitch postprocessing','rights':'research only; no MASTER','paid_api_used':False}
(out/'QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2))
(out/'MANIFEST.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},indent=2))
print(json.dumps(qc,ensure_ascii=False),flush=True)
