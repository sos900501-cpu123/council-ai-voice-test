"""Bounded automatic pitch review and resynthesis controller. No network itself.
Adapters supply synth and ASR, preserve original input; output remains listening candidate.
"""
from pathlib import Path
import json,shutil
from voice_qc import sha,inspect,profile,choose,normalize,edit
VERSION='2.0.0'
def process(target, reference_profile, synth, recognize, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source=Path(target['wav'])
    if sha(source)!=target['sha256']:raise ValueError('source checksum mismatch')
    baseline=inspect(source,reference_profile)
    result={'id':target['id'],'source_sha256':sha(source),'expected':target['text'],'baseline':baseline,'attempts':[],'selected':None}
    selected=source; reason='no_pitch_anomaly'
    if baseline.get('status')!='measured':
        reason='hold_unreliable_pitch'
    elif baseline.get('clip_samples',0):
        reason='hold_source_clipping'
    elif baseline.get('pitch_review'):
        reason='hold_no_qualified_replacement'
        try:
            baseline_text=recognize(source)
            if baseline_text is None or not normalize(baseline_text):
                raise ValueError('baseline ASR missing')
        except Exception as exc:
            result['baseline_asr_error']=str(exc);reason='hold_baseline_asr_unavailable'
        else:
            result['baseline_transcript']=baseline_text
            # Hard cap two distinct configurations. Each attempt is assessed before the next one.
            configs=target['attempts'][:2]
            if len({json.dumps(x,sort_keys=True) for x in configs})!=len(configs):
                raise ValueError('duplicate attempt configuration')
            for i,cfg in enumerate(configs,1):
                log={'attempt':i,'config':cfg}
                try:
                    p=Path(synth(target,cfg,output/f"{target['id']}_TRY{i}.wav"))
                    if p.resolve()==source.resolve():raise ValueError('synth must create distinct output')
                    if not p.is_file():raise ValueError('missing synthesis output')
                    m=inspect(p,reference_profile)
                    tr=recognize(p)
                    decision=choose(baseline,[{'name':p.name,'measurement':m,'transcript':tr}],target['text'],baseline_text,reference_profile)
                    log.update(candidate=p.name,candidate_sha256=sha(p),measurement=m,transcript=tr,v1_gate=decision)
                    # V2 stricter than V1: a remaining pitch review flag prevents automatic adoption.
                    if decision['selected'] and not m.get('pitch_review',True):
                        selected=p;reason='qualified_listening_candidate';result['attempts'].append(log);break
                    log['hold_reason']='remaining pitch review' if m.get('pitch_review',True) else 'quality gate failed'
                except Exception as exc:log['error']=str(exc)
                result['attempts'].append(log)
    if sha(source)!=target['sha256']:raise RuntimeError('protected source changed')
    dst=output/f"{target['id']}_OUTPUT.wav"
    if dst.exists():raise FileExistsError(dst)
    shutil.copyfile(selected,dst)
    assert sha(dst)==sha(selected)
    result.update(reason=reason,selected=selected.name,output=dst.name,output_sha256=sha(dst),original_preserved=True,changed=sha(dst)!=sha(source),approval='listening candidate only; human voice identity and long-form not established')
    return result
