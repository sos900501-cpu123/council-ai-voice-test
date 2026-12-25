"""V4.4 sustained elevated-register pitch-tier overlap-add. Input is immutable, output separate.
Only technical candidate screening; no automatic speaker or final approval."""
import pathlib, wave, shutil, math
import numpy as np
import parselmouth
from parselmouth.praat import call
from voice_qc import load, track, inspect, sha, normalize, edit
POLICY={'slopes':[.45,.2],'max_down_st':4.5,'merge_gap_s':.12,'pad_s':.08,'fade_s':.05,'min_high_improvement_pp':5,'max_jump_regression_pp':2,'min_spread_ratio':.55,'max_candidates':2,'sustained_min_voiced_s':.12,'sustained_gap_s':.05,'sustained_threshold_st':1.5,'mask_max_fraction':.60}
def read_pcm(p):
 with wave.open(str(p),'rb') as w:
  assert (w.getnchannels(),w.getsampwidth(),w.getcomptype())==(1,3,'NONE')
  sr=w.getframerate();n=w.getnframes();raw=w.readframes(n)
 b=np.frombuffer(raw,dtype=np.uint8).reshape(-1,3).astype(np.int32)
 assert len(b)==n
 return sr,((b[:,0]|b[:,1]<<8|b[:,2]<<16)^0x800000)-0x800000
def write_pcm(p,sr,z):
 assert not p.exists()
 assert np.all((z>=-8388608)&(z<=8388607))
 b=np.column_stack([z&255,(z>>8)&255,(z>>16)&255]).astype(np.uint8)
 with wave.open(str(p),'wb') as w:
  w.setnchannels(1);w.setsampwidth(3);w.setframerate(sr);w.writeframes(b.tobytes())
def mask_for(sr,z,profiles):
 t,f=track(sr,z.astype(float)/8388608)
 upper=min(p['upper_hz'] for p in profiles)
 modest=max(p['median_hz'] for p in profiles)*2**(POLICY['sustained_threshold_st']/12)
 m=np.zeros(len(z));regions=[]
 def add(idx,gap,min_count,kind):
  for c in np.split(idx,np.where(np.diff(idx)*.01>gap+.01+1e-9)[0]+1):
   if len(c)<min_count:continue
   a=max(0,round((t[c[0]]-POLICY['pad_s'])*sr));b=min(len(z),round((t[c[-1]]+.01+POLICY['pad_s'])*sr))
   n=b-a;fade=min(round(POLICY['fade_s']*sr),n//2)
   w=np.ones(n)
   if fade:
    rise=.5-.5*np.cos(np.linspace(0,np.pi,fade));w[:fade]=rise;w[-fade:]=rise[::-1]
   m[a:b]=np.maximum(m[a:b],w)
   regions.append({'start_s':a/sr,'end_s':b/sr,'flagged_frames':len(c),'kind':kind})
 add(np.flatnonzero(f>upper),POLICY['merge_gap_s'],1,'V43_high_excursion')
 voiced=f[np.isfinite(f)]
 if len(voiced) and any(12*math.log2(np.median(voiced)/p['median_hz'])>2.5 for p in profiles):
  add(np.flatnonzero(f>modest),POLICY['sustained_gap_s'],round(POLICY['sustained_min_voiced_s']/.01),'V44_sustained_register')
 return m,regions,upper,modest
def measures(p,profiles):
 return [inspect(p,q) for q in profiles]
def correct(src,dst,profiles,mask,slope):
 sr,z=read_pcm(src);x=z.astype(float)/8388608
 sound=parselmouth.Sound(x,sampling_frequency=sr)
 manip=call(sound,'To Manipulation',.01,75,450)
 tier=call(manip,'Extract pitch tier');n=call(tier,'Get number of points')
 pts=[(call(tier,'Get time from index',i),call(tier,'Get value at index',i)) for i in range(1,n+1)]
 border=min(p['p90_hz'] for p in profiles)*.9
 call(tier,'Remove points between',sound.xmin,sound.xmax)
 altered=0
 sample_index=np.arange(len(mask))
 for t,f in pts:
  weight=float(np.interp(t*sr,sample_index,mask,left=0,right=0))
  target=max(f*2**(-POLICY['max_down_st']/12),border+slope*(f-border)) if f>border else f
  y=f*(target/f)**weight
  altered+=int(abs(y-f)>.01)
  call(tier,'Add point',float(t),float(y))
 assert altered>0
 call([tier,manip],'Replace pitch tier')
 modified=call(manip,'Get resynthesis (overlap-add)')
 y=modified.values[0];assert len(y)==len(z)
 active=mask>0
 blend=x[active]*(1-mask[active])+y[active]*mask[active]
 assert np.all(np.isfinite(blend)) and np.max(np.abs(blend))<.9999
 zz=z.copy();zz[active]=np.rint(blend*8388608).astype(np.int32)
 write_pcm(dst,sr,zz);sr2,check=read_pcm(dst)
 assert sr2==sr and len(check)==len(z) and np.array_equal(check[~active],z[~active])
 # Compare the spectral envelope in a broad sense is outside this gate; no identity claim.
 return {'slope':slope,'border_hz':border,'tier_points':n,'altered_points':altered,'total_samples':len(z),'mask_samples':int(active.sum()),'changed_samples':int(np.sum(check!=z)),'outside_mask_changed':int(np.sum(check[~active]!=z[~active])),'duration_exact':True,'sha256':sha(dst)}
def process(src,out,profiles,expected,recognize):
 src=pathlib.Path(src);out=pathlib.Path(out);out.mkdir()
 orig=sha(src);sr,z=read_pcm(src);bm=measures(src,profiles)
 txt=normalize(expected);tr=recognize(src);err=edit(txt,normalize(tr))
 report={'source_sha256':orig,'source':src.name,'expected':expected,'baseline_transcript':tr,'baseline_errors':err,'chars':len(txt),'baseline':bm,'policy':POLICY,'candidates':[]}
 dst=out/'OUTPUT.wav';chosen=None
 if err!=0:report['reason']='baseline ASR nonzero; pitch-only correction cannot guarantee pronunciation'
 elif any(m['status']!='measured' for m in bm):report['reason']='unreliable pitch'
 elif not any(m['pitch_review'] for m in bm):report['reason']='normal dual QC; no correction'
 elif any(m['low_pct']>p['reference_low_pct']+8 for m,p in zip(bm,profiles)):report['reason']='low pitch correction unsupported'
 else:
  mask,regions,upper,modest=mask_for(sr,z,profiles);report.update(regions=regions,trigger_upper_hz=upper,sustained_threshold_hz=modest,mask_fraction=float(np.mean(mask>0)))
  if not regions:report['reason']='no localized high excursion'
  elif np.mean(mask>0)>POLICY['mask_max_fraction']:report['reason']='mask exceeds bounded scope; retain original'
  else:
   for slope in POLICY['slopes']:
    p=out/('SOFT.wav' if slope==.45 else 'TIGHT.wav')
    r={'candidate':p.name}
    try:
     r['edit']=correct(src,p,profiles,mask,slope);m=measures(p,profiles);r['measurement']=m
     tr=recognize(p);r.update(transcript=tr,errors=edit(txt,normalize(tr)))
     checks={'exact_asr':r['errors']==0,'exact_outside_pcm':r['edit']['outside_mask_changed']==0,'exact_duration':r['edit']['duration_exact'],'dual_pitch':all(a['status']=='measured' and not a.get('pitch_review',True) for a in m),'no_clip':all(a['clip_samples']==0 for a in m),'high_reduction':bm[0]['high_pct']-m[0].get('high_pct',100)>=5,'spread':all(a.get('spread_st',0)>=max(1.5,q['spread_st']*.55) for a,q in zip(m,profiles)),'jump':all(a.get('jump_pct',100)<=b['jump_pct']+2 for a,b in zip(m,bm)),'low':all(a.get('low_pct',100)<=max(b['low_pct']+5,q['reference_low_pct']+8) for a,b,q in zip(m,bm,profiles))}
     r['checks']=checks
     if all(checks.values()):chosen=p
    except Exception as e:r['error']=str(e)
    report['candidates'].append(r)
    if chosen:break
 shutil.copyfile(chosen or src,dst)
 assert sha(src)==orig and sha(dst)==sha(chosen or src)
 report.update(selected=chosen.name if chosen else None,output_sha256=sha(dst),source_unchanged=True,output_matches_source=sha(dst)==orig,decision='TECHNICAL_CANDIDATE' if chosen else 'ORIGINAL_RETAINED')
 return report
