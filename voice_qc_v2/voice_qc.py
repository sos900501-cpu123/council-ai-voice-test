#!/usr/bin/env python3
"""Voice QC v1: CPU-only pitch diagnostics and bounded re-synthesis candidate selection.
No network, no changes to original waveforms, no automatic MASTER approval.
"""
import argparse, hashlib, json, math, pathlib, re
import numpy as np
from scipy import signal as sg
from scipy.io import wavfile

VERSION="1.0.0"
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(p):
    sr,x=wavfile.read(p)
    if x.ndim!=1: raise ValueError("mono WAV required")
    if np.issubdtype(x.dtype,np.integer):
        x=x.astype(float)/max(abs(np.iinfo(x.dtype).min),np.iinfo(x.dtype).max)
    else: x=x.astype(float)
    if not len(x) or not np.all(np.isfinite(x)): raise ValueError("invalid PCM")
    return sr,x
def track(sr,x,fmin=65,fmax=450):
    # YIN-style normalized difference: fixed 35ms support, 10ms hop; conservative confidence gate.
    x=sg.sosfilt(sg.butter(2,[50,min(1500,sr*.45)],btype="bandpass",fs=sr,output="sos"),x)
    w=round(.035*sr); lagmax=round(sr/fmin); lagmin=round(sr/fmax); hop=round(.01*sr)
    if len(x)<w+lagmax:return np.array([]),np.array([])
    wins=np.lib.stride_tricks.sliding_window_view(x,w+lagmax)[::hop]
    rms=np.sqrt(np.mean(wins[:,:w]**2,axis=1))
    gate=max(np.quantile(rms,.90)*10**(-35/20),1e-5)
    f=np.full(len(wins),np.nan)
    for i,(a,energy) in enumerate(zip(wins,rms)):
        if energy<gate:continue
        ref=a[:w];corr=sg.correlate(a,ref,mode="valid",method="fft")
        cs=np.r_[0,np.cumsum(a*a)];sums=cs[w:w+lagmax+1]-cs[:lagmax+1]
        d=np.maximum(0,sums+sums[0]-2*corr);cm=np.ones_like(d)
        cm[1:]=d[1:]*np.arange(1,len(d))/np.maximum(np.cumsum(d[1:]),1e-12)
        c=np.where((cm[lagmin:-1]<.15)&(cm[lagmin:-1]<=cm[lagmin-1:-2])&(cm[lagmin:-1]<cm[lagmin+1:]))[0]+lagmin
        if len(c):
            k=c[0];den=cm[k-1]-2*cm[k]+cm[k+1]
            delta=(cm[k-1]-cm[k+1])/(2*den) if den>1e-12 else 0
            f[i]=sr/(k+np.clip(delta,-.5,.5))
    return (np.arange(len(f))*hop+(w/2))/sr,f
def intervals(mask,t,merge_s=.12,min_s=.12):
    idx=np.flatnonzero(mask)
    if not len(idx): return []
    chunks=np.split(idx,np.where(np.diff(idx)*.01>merge_s+.01)[0]+1)
    return [{"start_s":round(float(t[c[0]]),3),"end_s":round(float(t[c[-1]]+.01),3),"flagged_voiced_s":round(len(c)*.01,3)} for c in chunks if len(c)*.01>=min_s]
def summarize(t,f,profile=None):
    v=f[np.isfinite(f)]
    if len(v)<25:return {"status":"insufficient_voiced_frames","voiced_frames":int(len(v))}
    median=float(np.median(v));p10,p90=map(float,np.quantile(v,[.1,.9]))
    r={"status":"measured","voiced_frames":len(v),"median_hz":round(median,2),"mean_hz":round(float(v.mean()),2),"p10_hz":round(p10,2),"p90_hz":round(p90,2),"spread_st":round(12*math.log2(p90/p10),3),"voiced_fraction":round(len(v)/len(f),3)}
    if profile:
        upper=profile["upper_hz"];low=profile["lower_hz"]; base=profile["median_hz"]
        r.update(upper_hz=upper,lower_hz=low,median_offset_st=round(12*math.log2(median/base),3),high_pct=round(100*float((v>upper).mean()),2),low_pct=round(100*float((v<low).mean()),2),high_intervals=intervals(f>upper,t),low_intervals=intervals(f<low,t))
        # Rapid > 4 semitone changes across 80ms within voiced track; report, do not force removal.
        ix=np.arange(8,len(f));prev=f[ix-8];now=f[ix]
        with np.errstate(invalid="ignore",divide="ignore"):
            jumps=np.abs(12*np.log2(now/prev))>4
        r["jump_pct"]=round(100*float(jumps.sum()/max(1,np.sum(np.isfinite(prev)&np.isfinite(now)))),2)
        r["pitch_review"]=bool(r["high_pct"]>profile["reference_high_pct"]+8 or abs(r["median_offset_st"])>2.5 or r["low_pct"]>profile["reference_low_pct"]+8)
    return r
def profile(path):
    sr,x=load(path);t,f=track(sr,x);r=summarize(t,f)
    if r["status"]!="measured":raise ValueError("reference has too little voiced speech")
    # Adaptive thresholds; initial tuning defaults, not universal limits.
    r.update(version=VERSION,reference_sha256=sha(path),upper_hz=round(r["p90_hz"]*2**(1.5/12),2),lower_hz=round(r["p10_hz"]*2**(-1.5/12),2),calibration_seconds=round(len(x)/sr,3),policy="review only; upper/lower reference quantile plus 1.5 semitones; minimum 8 percentage-point excess; human approval required")
    v=f[np.isfinite(f)];r["reference_high_pct"]=round(100*float((v>r["upper_hz"]).mean()),2);r["reference_low_pct"]=round(100*float((v<r["lower_hz"]).mean()),2)
    return r
def inspect(p,prof,start=0,end=None):
    sr,x=load(p);a=round(start*sr);b=len(x) if end is None else round(end*sr)
    if not (0<=a<b<=len(x)):raise ValueError("invalid slice")
    x=x[a:b];t,f=track(sr,x);r=summarize(t+start,f,prof)
    return dict(file=pathlib.Path(p).name,sha256=sha(p),start_s=start,end_s=round(b/sr,3),duration_s=round(len(x)/sr,3),peak=round(float(np.max(np.abs(x))),6),clip_samples=int(np.sum(np.abs(x)>=.9999)),**r)
def normalize(s):return re.sub(r"[^가-힣a-zA-Z0-9]","",s)
def edit(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]
def choose(baseline, candidates, expected, baseline_transcript, prof):
    """ASR gate on same canonical script. Candidate pitch must improve without flattening.
    All candidates remain listening-only; ASR and acoustic estimates don't prove speaker identity.
    """
    a=normalize(expected);base_errors=None if baseline_transcript is None else edit(a,normalize(baseline_transcript))
    out=[]
    for c in candidates:
        m=c["measurement"];trans=c.get("transcript")
        errors=None if trans is None else edit(a,normalize(trans))
        reasons=[]
        if base_errors is None or errors is None:reasons.append("ASR missing")
        elif errors>base_errors:reasons.append("ASR regression")
        if m["status"]!="measured" or baseline["status"]!="measured":reasons.append("unreliable F0")
        else:
            if m["clip_samples"]:reasons.append("clipping")
            if m["high_pct"]>baseline["high_pct"]-5:reasons.append("insufficient high-excursion reduction")
            if abs(m["median_offset_st"])>2.5:reasons.append("register mismatch")
            if m["spread_st"]<max(1.5,prof["spread_st"]*.55):reasons.append("potential flattened intonation")
            if m["low_pct"]>max(baseline["low_pct"]+5,prof["reference_low_pct"]+8):reasons.append("excessive low pitch")
            if not .65<=m["duration_s"]/baseline["duration_s"]<=1.45:reasons.append("duration anomaly")
        score=None if reasons else round(m["high_pct"]+m["low_pct"]+.5*abs(m["median_offset_st"])+.25*m["jump_pct"],3)
        out.append(dict(name=c["name"],errors=errors,reasons=reasons,score=score,measurement=m,transcript=trans))
    good=sorted([c for c in out if c["score"] is not None],key=lambda c:c["score"])
    return {"decision":"review_candidate" if good else "hold_original","selected":good[0]["name"] if good else None,"baseline_errors":base_errors,"candidate_results":out,"approval":"listening only; no identity or final quality claim"}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("reference");ap.add_argument("audio",nargs="+");ap.add_argument("--out",required=True)
    args=ap.parse_args();p=profile(args.reference);report={"version":VERSION,"profile":p,"audios":[inspect(x,p) for x in args.audio]}
    pathlib.Path(args.out).write_text(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
