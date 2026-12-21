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
work=Path('/tmp/female_cpu_r08');work.mkdir()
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
out=root/'r08_results';out.mkdir()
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
def synth(n,t,temp,sub):
 p=out/(n+'.wav');start=time.monotonic()
 run([binary,'--model',base,'--codec',codec,'--device','CPU','--lang','Korean','--ref-wav',ref,'--ref-text',trans,'--seed','5281','--temp',str(temp),'--sub-temp',str(sub),'--format','wav24','-o',p],input=t.encode('utf-8'),timeout=1800)
 d=info(p);d.update(name=n,text=t,temp=temp,sub_temp=sub,seed=5281,elapsed_s=time.monotonic()-start);return d

previous=root/'r06_results'; manifest=json.loads((previous/'MANIFEST.json').read_text())
assert sha(previous/'R06_SEGMENTED.wav')==manifest['R06_SEGMENTED.wav']=='f1f0f728a91994a49e53faa05ec1c7f5b722a9b8649966ecb0122608851939e2'
segments=[
'상주시의 아침은 조용한 강물처럼 흘러갑니다. 오래된 골목마다 지난 시간의 흔적이 남아 있습니다.',
'이천이십육년 십이월, 찬 바람에 나뭇잎이 흔들렸습니다. 첫눈을 기다리는 사람들의 발걸음이 조금씩 빨라졌어요.',
'우리는 때로 소중한 순간을 너무 쉽게 지나칩니다. 곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.',
'그런데 어느 날 문득, 익숙한 풍경이 낯설게 느껴집니다. 그때야 비로소 평범했던 하루의 가치를 깨닫습니다.',
'꽃잎이 떨어진 자리에도 다시 봄은 찾아옵니다. 시간이 흐르면 우리의 작은 슬픔 역시 소중한 기억이 되겠지요.',
'오늘 저녁에는 잠시 걸음을 멈추고, 사랑하는 사람에게 안부를 전해 보세요. 그 짧은 인사가 내일을 따뜻하게 밝혀 줄 것입니다.'
]
items=[synth(f'S{i:02d}',t,0.72,0.8) for i,t in enumerate(segments,1)]
# Assemble lossless PCM using fixed 0.6 sec silence.
def pcm(p): return subprocess.check_output(['ffmpeg','-v','error','-i',p,'-f','s24le','-acodec','pcm_s24le','-'])
sil=b'\x00'*(14400*3); payload=sil.join(pcm(out/(x['name']+'.wav')) for x in items)
run(['ffmpeg','-n','-v','error','-f','s24le','-ar','24000','-ac','1','-i','-','-c:a','pcm_s24le',out/'R08_INDEPENDENT.wav'],input=payload)
assert pcm(out/'R08_INDEPENDENT.wav')==payload
def loud(p):
 t=subprocess.run(['ffmpeg','-hide_banner','-i',p,'-af','loudnorm=I=-20:TP=-1:LRA=11:print_format=json','-f','null','-'],text=True,capture_output=True,check=True).stderr
 return json.loads(re.search(r'\{\s*"input_i".*?\}',t,re.S).group())
raw=out/'R08_INDEPENDENT.wav'; stats=loud(raw);gain=min(-20-float(stats['input_i']),-1.1-float(stats['input_tp']))
run(['ffmpeg','-n','-v','error','-i',raw,'-af',f'volume={gain}dB','-c:a','libmp3lame','-b:a','128k',out/'R08_INDEPENDENT.mp3'])
assert sha(previous/'R06_SEGMENTED.wav')==manifest['R06_SEGMENTED.wav'] and sha(ref)==ref_sha
qc={'baseline':'R06 comparison 2 approved segmented; R07 not adopted','reference_sha256':ref_sha,'selected_r06_sha256':manifest['R06_SEGMENTED.wav'],'device':'CPU','source_commit':'f7e9ad57e01b2fb6a3f55785d683e09a19cc0153','models':models,'revision':revision,'script':' '.join(segments),'segments':items,'integrated':info(raw),'loudness':stats,'gain_db':gain,'assembly_exact_pcm':True,'purpose':'independent pronunciation and narrative flow diagnostic, no explicit emotion control, no MASTER','rights':'research only','paid_api_used':False}
(out/'QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2))
(out/'MANIFEST.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},indent=2))
print(json.dumps(qc,ensure_ascii=False),flush=True)
