import sys,json,pathlib
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
root=pathlib.Path.cwd();sys.path.insert(0,str(root/'voice_qc_v2'))
from voice_qc import sha,profile
from engine import process,read_pcm,POLICY
out=root/'voice_qc_v44_results';out.mkdir()
p41=root/'voice_qc_v41_results/REPORT.json'
files={
 'profiles':(p41,'ff2708c18b9d9c32693ff817cb7b83f05ae049336ee3050030a92297ca675c47'),
 'REGRESSION':(root/'voice_qc_v2_results/PITCH_TARGET_OUTPUT.wav','d89802423bbb4e839222edec6afda7ec115feeeb6dd21703e2ea984b24576f27'),
 'DEVELOPMENT':(root/'voice_qc_v4_results/INDEPENDENT_RAW.wav','fbb2c3fe012bd158acb8a8b2cc717332d76a01d6203905f65b92299e46106a23'),
 'NORMAL_CONTROL':(root/'r11_results/BF16_PHONETIC.wav','9c2ef69dd273debe2777c052434d325a745ed25f5431d34f9621ab9ec48781f3'),
 'ASR_FAIL_CONTROL':(root/'voice_qc_v42_results/DEV_LONGREF.wav','7cfef304c149b50c98bc272661c2671f8767f5ace43f49aa51c49f4ee0a29bf3'),
 'HISTORICAL_HOLDOUT':(root/'r08_results/S05.wav','520ec88f7688b2aa69ee07d0dc7ce84f439b8bd6e046b946b3ff9896989981b5')}
texts={'REGRESSION':'그때야 비로소 평범했던 하루의 가치를 깨닫습니다.','DEVELOPMENT':'저녁 노을이 지는 길을 천천히 걸었습니다. 오래도록 기억하고 싶은 순간이었지요.','NORMAL_CONTROL':'곁에 있는 사람의 따뜻한 말 한마디도 잊고 살아가지요.','ASR_FAIL_CONTROL':'저녁 노을이 지는 길을 천천히 걸었습니다. 오래도록 기억하고 싶은 순간이었지요.','HISTORICAL_HOLDOUT':'꽃잎이 떨어진 자리에도 다시 봄은 찾아옵니다. 시간이 흐르면 우리의 작은 슬픔 역시 소중한 기억이 되겠지요.'}
for k,(p,h) in files.items():assert sha(p)==h,k
prev=json.loads(p41.read_text());profiles=[prev['old_profile'],prev['multi_profile']]
assert profile(files['NORMAL_CONTROL'][0])==profiles[0]
report={'scope':'actual previously synthesized female source waveform sustained elevated-register and localized pitch resynthesis, not fresh TTS; no MASTER','policy':POLICY,'profiles':profiles,'inputs':{k:{'path':str(p.relative_to(root)),'sha256':h} for k,(p,h) in files.items()},'stages':{},'paid_api_used':False}
def save():
 for k,(p,h) in files.items():assert sha(p)==h,k
 (out/'REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'MANIFEST.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'},indent=2))
model=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=4)
def asr(p):
 sr,z=read_pcm(p);assert sr==24000
 a=resample_poly(z.astype(np.float32)/8388608,2,3).astype(np.float32)
 s,_=model.transcribe(a,language='ko',beam_size=5,condition_on_previous_text=False)
 return ' '.join(x.text for x in s)
def go(k):
 r=process(files[k][0],out/k,profiles,texts[k],asr);report['stages'][k]=r;save()
 print(k,json.dumps(r,ensure_ascii=False),flush=True)
 return r
try:
 for k in ['NORMAL_CONTROL','ASR_FAIL_CONTROL','REGRESSION','DEVELOPMENT']:go(k)
 if report['stages']['DEVELOPMENT']['selected'] and report['stages']['REGRESSION']['selected']:go('HISTORICAL_HOLDOUT')
 else:report['stages']['HISTORICAL_HOLDOUT']={'decision':'HOLD development/regression gate failed; no test'}
finally:save()
