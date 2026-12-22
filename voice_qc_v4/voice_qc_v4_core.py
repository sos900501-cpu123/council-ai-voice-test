
"""V4 reusable high-excursion QC orchestrator; every output is a provisional candidate."""
from pathlib import Path
import shutil,wave
import numpy as np
import parselmouth
from parselmouth.praat import call
from voice_qc import sha,inspect,choose,edit,normalize
from voice_auto_loop import process
def correct(source,p,pr,slope):
    sound=parselmouth.Sound(str(source))
    manip=call(sound,'To Manipulation',.01,75,450)
    tier=call(manip,'Extract pitch tier')
    n=call(tier,'Get number of points')
    points=[(call(tier,'Get time from index',i),call(tier,'Get value at index',i)) for i in range(1,n+1)]
    if n<=20:raise ValueError('too few pitch points')
    border=pr['p90_hz']*.9
    call(tier,'Remove points between',sound.xmin,sound.xmax)
    altered=0
    for t,f in points:
        target=f if f<=border else max(f*2**(-4.5/12),border+slope*(f-border))
        altered+=int(abs(f-target)>.01)
        call(tier,'Add point',float(t),float(target))
    if not altered:raise ValueError('no pitch points modified')
    call([tier,manip],'Replace pitch tier')
    a=call(manip,'Get resynthesis (overlap-add)').values[0]
    if len(a)!=len(sound.values[0]) or not np.all(np.isfinite(a)) or np.max(np.abs(a))>=1:raise ValueError('invalid resynthesis or timing')
    z=np.rint(a*8388607).astype(np.int32)
    b=np.column_stack([z&255,(z>>8)&255,(z>>16)&255]).astype(np.uint8)
    with wave.open(str(p),'wb') as w:
        w.setnchannels(1);w.setsampwidth(3);w.setframerate(round(sound.sampling_frequency));w.writeframes(b.tobytes())
    return {'modified_points':altered,'pitch_tier_points':n,'slope':slope,'border_hz':border}
def integrated(target,pr,synth,recognize,out,mode):
    out=Path(out);source=Path(target['wav'])
    result=process(target,pr,synth,recognize,out)
    result['tts_mode']=mode
    base=result['baseline']
    fallback={'attempts':[],'reason':'not_needed'}
    result['fallback']=fallback
    # Fallback only on high excursion, never low-only, missing ASR or clipping.
    if result['reason']=='hold_no_qualified_replacement' and base['high_pct']>pr['reference_high_pct']+8:
        baseline_text=result['baseline_transcript']; candidates=[]; paths={}
        for name,slope in [('SOFT',.45),('TIGHT',.2)]:
            p=out/(target['id']+'_'+name+'.wav')
            log={'name':p.name}
            try:
                log.update(correct(source,p,pr,slope))
                m=inspect(p,pr);tr=recognize(p)
                candidates.append({'name':p.name,'measurement':m,'transcript':tr})
                paths[p.name]=p;log['sha256']=sha(p)
            except Exception as exc:log['error']=str(exc)
            fallback['attempts'].append(log)
        gate=choose(base,candidates,target['text'],baseline_text,pr)
        fallback['gate']=gate
        # Strict exact recognized text for waveform fallback, not just non-regression.
        qualified=sorted([c for c in gate['candidate_results'] if c['score'] is not None and not c['measurement']['pitch_review'] and c['errors']==0],key=lambda c:c['score'])
        if qualified:
            chosen=paths[qualified[0]['name']]
            dst=out/result['output'];shutil.copyfile(chosen,dst)
            result.update(reason='qualified_waveform_listening_candidate',selected=chosen.name,output_sha256=sha(dst),changed=sha(dst)!=sha(source))
            fallback['reason']='passed_pitch_and_exact_ASR'
        else:fallback['reason']='hold_original'
    if sha(source)!=target['sha256']:raise RuntimeError('protected source changed')
    if not result['changed']:assert sha(out/result['output'])==sha(source)
    result['output_measurement']=inspect(out/result['output'],pr)
    return result
