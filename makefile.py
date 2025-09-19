#!/usr/bin/env python3
"""
makefile.py — Orchestrator for:
  • analyze → snap-to-silence → keep ranges → FFmpeg render
  • WPS-based SMART CUTS (optional diarization) → snap → render
  • apply-only mode from existing JSON

Requires:
  - FFmpeg 8+ & ffprobe on PATH
  - Python deps:
      pip install numpy soundfile scikit-learn
      pip install faster-whisper requests          # if using analyze subcommand
      pip install pyloudnorm               # if using smart-cuts-energy

Outputs:
  out/edits/<stem>_removals_snapped.json   # {"removals_ms":[[a,b],...], "keep_ms":[[a,b],...]}
  out/cleaned_audio.wav

Usage examples:
  python makefile.py render input.wav --apply --xfade-ms 100 -v
  python makefile.py smart-cuts --audio input.wav --transcript out/transcripts/input.json \
      --llm-json out/edits/input_removals_raw.json --diarizer kmeans --apply -v
  python makefile.py smart-cuts-energy --audio input.wav --transcript out/transcripts/input.json \
      --llm-json out/edits/input_removals_raw.json --diarizer kmeans --apply -v
  python makefile.py apply input.wav --edits-json out/edits/input_removals_snapped.json -v
"""

import os, sys, json, argparse, subprocess
from pathlib import Path
from typing import List, Tuple, Optional, Dict

# ---------- Optional analyze() import ----------
def _lazy_analyze_available() -> bool:
    try:
        import analyze  # noqa
        return True
    except Exception:
        return False

# ---------- Shell helper ----------
def sh(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

def require_tools():
    for exe in ("ffmpeg","ffprobe"):
        try:
            p = sh([exe, "-version"])
        except FileNotFoundError:
            raise SystemExit(f"[ERR] {exe} not found on PATH. Install FFmpeg 8+ and ensure it's on PATH.")
        if p.returncode != 0:
            raise SystemExit(f"[ERR] {exe} not available: {p.stderr.strip() or p.stdout.strip()}")

# ---------- FFprobe + silencedetect ----------
def ffprobe_ms(path: Path) -> int:
    p = sh(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",str(path)])
    if p.returncode!=0 or not p.stdout.strip(): raise SystemExit(p.stderr.strip())
    return int(round(float(p.stdout.strip())*1000))

def silences_ms(path: Path, thresh_db: int, min_ms: int) -> List[Tuple[int,int]]:
    d = max(min_ms/1000.0, 0.01)
    p = sh(["ffmpeg","-hide_banner","-nostats","-loglevel","info","-i",str(path),
            "-af",f"silencedetect=n={thresh_db}dB:d={d}","-f","null","-"])
    out, start = [], None
    for line in p.stderr.splitlines():
        s=line.strip()
        if "silence_start:" in s:
            try: start=float(s.split("silence_start:")[1])
            except: start=None
        elif "silence_end:" in s and start is not None:
            try:
                end=float(s.split("silence_end:")[1].split("|")[0])
                out.append((int(round(start*1000)), int(round(end*1000))))
            except: pass
            start=None
    return out

# ---------- Interval helpers ----------
def merge_ms(r: List[Tuple[int,int]], gap: int=300) -> List[Tuple[int,int]]:
    if not r: return []
    r=sorted((min(a,b),max(a,b)) for a,b in r)
    out=[r[0]]
    for a,b in r[1:]:
        la,lb=out[-1]
        if a - lb <= gap:
            out[-1] = (la, max(lb,b))
        else:
            out.append((a,b))
    return out

def keep_from_remove(duration: int, rem: List[Tuple[int,int]], pad: int) -> List[Tuple[int,int]]:
    if not rem: return [(0,duration)]
    rem=[(max(a-pad,0), min(b+pad,duration)) for a,b in rem]
    rem=merge_ms(rem, gap=300)
    keep=[]; cur=0
    for a,b in rem:
        if cur<a: keep.append((cur,a))
        cur=b
    if cur<duration: keep.append((cur,duration))
    return keep

def nearest(sils: List[Tuple[int,int]], t: int, win: int) -> int:
    if not sils: return t
    L,R=t-win,t+win; cand=[]
    for a,b in sils:
        if b<L or a>R: continue
        cand += [a,b,(a+b)//2]
    return min(cand, key=lambda x:abs(x-t)) if cand else t

# ---------- FFmpeg render ----------
MIN_FADE_SAFE_S=0.005

def graph_for_keeps(keeps: List[Tuple[int,int]], xfade_ms:int) -> Tuple[str,str]:
    if not keeps: raise SystemExit("[ERR] no keep ranges")
    labs=[]; durs=[]; lines=[]
    for i,(a,b) in enumerate(keeps):
        s=a/1000.0; e=b/1000.0; d=max(e-s, 0.0005)
        durs.append(d); lab=f"s{i}"
        lines.append(f"[0:a]atrim=start={s:.6f}:end={e:.6f},asetpts=PTS-STARTPTS[{lab}]")
        labs.append(lab)
    if len(labs)==1: return ";\n".join(lines), f"[{labs[0]}]"
    last=labs[0]; k=1
    for i in range(1,len(labs)):
        cur=labs[i]
        target=max(0.01, xfade_ms/1000.0)
        maxok=max(0.0, min(durs[i-1], durs[i])-0.001)
        out=f"f{k}"
        if maxok>=MIN_FADE_SAFE_S:
            lines.append(f"[{last}][{cur}]acrossfade=d={min(target,maxok):.3f}:curve1=tri:curve2=tri[{out}]")
        else:
            lines.append(f"[{last}][{cur}]concat=n=2:v=0:a=1[{out}]")
        last=out; k+=1
    return ";\n".join(lines), f"[{last}]"

def render(input_path: Path, keeps: List[Tuple[int,int]], out_path: Path, xfade_ms:int, verbose=False):
    text,label=graph_for_keeps(keeps, xfade_ms)
    script=out_path.with_suffix(".fcs"); script.write_text(text, encoding="utf-8")
    if verbose:
        print("[FFMPEG] filter_complex_script:", script)
        print(text)
    p=sh(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(input_path),
          "-filter_complex_script",str(script),"-map",label,"-vn","-c:a","pcm_s16le",str(out_path)])
    if p.returncode!=0: raise SystemExit(p.stderr)

# ---------- Snap-to-silence + keeps ----------
def snap_and_keep(input_path: Path, removals_ms: List[Tuple[int,int]],
                  *, snap_ms:int, sil_thresh_db:int, min_sil_ms:int, pad_ms:int,
                  verbose=False) -> Dict[str, object]:
    dur=ffprobe_ms(input_path)
    sils=silences_ms(input_path, sil_thresh_db, min_sil_ms)
    snapped=[(nearest(sils,a,snap_ms), nearest(sils,b,snap_ms)) for a,b in removals_ms]
    snapped=[(a, b if b>a else a+50) for a,b in snapped]
    snapped=[(max(0,a), min(dur,b)) for a,b in snapped if b>a]
    snapped=merge_ms(snapped, gap=300)
    keeps=keep_from_remove(dur, snapped, pad=pad_ms)
    if verbose:
        print(f"[SNAP] silences={len(sils)}  removals_in={len(removals_ms)}  snapped={len(snapped)}  keeps={len(keeps)}")
    return {"duration_ms": dur, "silences_ms": sils, "removals_snapped_ms": snapped, "keep_ms": keeps}

# ---------- Smart Cuts (WPS + simple diarization) ----------
import numpy as _np
import soundfile as _sf

MIN_PAUSE_FOR_EDGES_S = 0.30
MERGE_GAP_DEFAULT_S   = 0.35

def _sc_ms_to_s(ms: int) -> float: return round(ms/1000.0, 6)
def _sc_s_to_ms(s: float) -> int: return int(round(1000.0*s))

def _sc_load_transcript(p: Path) -> Dict:
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    assert "segments" in d and "words" in d, "Transcript must contain 'segments' and 'words'."
    return d

def _sc_load_llm_spans(p: Path):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    # Accept either {"removals":[{start,end,...}]} in seconds OR {"removals_ms":[[a,b],...]} in ms
    if "removals_ms" in d and isinstance(d["removals_ms"], list):
        out=[]
        for pair in d["removals_ms"]:
            if isinstance(pair, (list,tuple)) and len(pair)>=2:
                s=float(pair[0])/1000.0; e=float(pair[1])/1000.0
                if e>s: out.append({"start":s,"end":e,"note":""})
        return out
    arr = d.get("removals") or d.get("sentences") or []
    out=[]
    for x in arr:
        try:
            s=float(x.get("start",0.0)); e=float(x.get("end",0.0))
            note=(x.get("note") or "").strip()
            if e>s: out.append({"start":s,"end":e,"note":note})
        except Exception:
            continue
    return out

def _sc_intervals_overlap(a0,a1,b0,b1)->float:
    return max(0.0, min(a1,b1)-max(a0,b0))

def _sc_majority_speaker(span, turns):
    s,e=span; acc={}
    for ds,de,spk in turns:
        ov=_sc_intervals_overlap(s,e,ds,de)
        if ov>0: acc[spk]=acc.get(spk,0.0)+ov
    return max(acc.items(), key=lambda kv: kv[1])[0] if acc else "spkA"

def _sc_words_in_range(words, a_s:float, b_s:float):
    a_ms,b_ms=_sc_s_to_ms(a_s),_sc_s_to_ms(b_s)
    return [w for w in words if w["t"]<b_ms and (w["t"]+w["d"])>a_ms]

def _sc_load_audio_mono(path:Path):
    y,sr=_sf.read(str(path), always_2d=False)
    if hasattr(y,"ndim") and y.ndim>1: y=_np.mean(y,axis=1)
    return _np.asarray(y,dtype=_np.float32), int(sr)

def _frame_signal(x:_np.ndarray, frame_len:int, hop_len:int)->_np.ndarray:
    if len(x)<frame_len: x=_np.pad(x,(0,frame_len-len(x)))
    n_frames=1+max(0,(len(x)-frame_len)//hop_len)
    idx=_np.arange(0,n_frames*hop_len,hop_len)[:,None]+_np.arange(frame_len)[None,:]
    return x[idx]*_np.hanning(frame_len)[None,:]

def _stft_mag(frames:_np.ndarray, n_fft:int)->_np.ndarray:
    spec=_np.fft.rfft(frames, n=n_fft, axis=1)
    return _np.abs(spec)

def _mel_filterbank(sr:int, n_fft:int, n_mels:int=40, fmin:float=50.0, fmax:Optional[float]=None)->_np.ndarray:
    if fmax is None: fmax=sr/2.0
    def _hz_to_mel(f): return 2595.0*_np.log10(1.0+f/700.0)
    def _mel_to_hz(m): return 700.0*(_np.power(10.0,(m/2595.0))-1.0)
    mmin,mmax=_hz_to_mel(fmin),_hz_to_mel(fmax)
    m_pts=_np.linspace(mmin,mmax,n_mels+2); f_pts=_mel_to_hz(m_pts)
    bins=_np.floor((n_fft+1)*f_pts/sr).astype(int)
    fb=_np.zeros((n_mels, n_fft//2+1), dtype=_np.float32)
    for m in range(1, n_mels+1):
        l,c,r=bins[m-1],bins[m],bins[m+1]
        if c==l: c+=1
        if r==c: r+=1
        l=max(l,0); r=min(r,n_fft//2)
        if r<=l: continue
        for k in range(l,c): fb[m-1,k]=(k-l)/max(1,(c-l))
        for k in range(c,r): fb[m-1,k]=(r-k)/max(1,(r-c))
    fb/= _np.maximum(fb.sum(axis=1, keepdims=True), 1e-12)
    return fb

def _logmel_embed(y:_np.ndarray, sr:int, n_mels:int=40)->_np.ndarray:
    frame_len=max(256, int(0.025*sr))
    hop_len  =max(128, int(0.010*sr))
    n_fft=1<<int(_np.ceil(_np.log2(frame_len)))
    frames=_frame_signal(y, frame_len, hop_len)
    mag=_stft_mag(frames, n_fft)
    power=(mag**2)/n_fft
    fb=_mel_filterbank(sr, n_fft, n_mels=n_mels)
    mel=_np.dot(power, fb.T)
    mel=_np.maximum(mel,1e-12)
    logmel=_np.log(mel)
    mu=logmel.mean(axis=0); sd=logmel.std(axis=0)
    return _np.concatenate([mu,sd], axis=0).astype(_np.float32)

def _diarize_kmeans_by_sentence(sent_bounds, y, sr):
    # robust to tiny sentence lists
    n = max(1, len(sent_bounds))
    embs=[]
    for (s,e) in sent_bounds:
        a=max(0,int(round(s*sr))); b=max(a,int(round(e*sr)))
        seg=y[a:b]
        if len(seg)<int(0.02*sr): seg=_np.pad(seg,(0,int(0.02*sr)-len(seg)))
        embs.append(_logmel_embed(seg, sr, n_mels=40))
    X=_np.vstack(embs) if embs else _np.zeros((1,80), dtype=_np.float32)
    from sklearn.cluster import KMeans
    n_clusters = 1 if n < 2 else 2
    if len(X) < n_clusters: n_clusters = len(X)
    km=KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
    labels=km.fit_predict(X)
    if n_clusters==1:
        labels=_np.zeros(len(sent_bounds), dtype=int)
    return [(s,e, "spkA" if lab==0 else "spkB") for (s,e),lab in zip(sent_bounds, labels)]

def smart_cuts(audio: Path, transcript_json: Path, llm_json: Path,
               *, diarizer:str="kmeans", hf_token:Optional[str]=None,
               min_pause:float=MIN_PAUSE_FOR_EDGES_S, merge_gap:float=MERGE_GAP_DEFAULT_S,
               allow_no_note:bool=False, verbose:bool=False) -> Dict[str, object]:
    """
    WPS rule (no loudness):
      1) Diarize to label speakers spkA / spkB (kmeans on sentence embeddings; fallback to 1 speaker).
      2) Compute average words-per-second (WPS) per speaker using WORDS_JSON.
      3) For each LLM span (preferred) or transcript segment:
         - If sentence_wps < avg_wps[speaker] → CUT (note: "slow rate")
         - Else: CUT only if note indicates repetition → (note: "repetition")
         - Otherwise keep.
    """
    # ---- Load data
    y, sr = _sc_load_audio_mono(Path(audio))
    tr = _sc_load_transcript(Path(transcript_json))
    llm_spans = _sc_load_llm_spans(Path(llm_json))  # seconds + optional note
    words = tr["words"]

    sent_items = llm_spans if llm_spans else [
        {"start": (s["start"]/1000.0), "end": (s["end"]/1000.0), "note": ""} for s in tr["segments"]
    ]
    sent_bounds = [(itm["start"], itm["end"]) for itm in sent_items]

    # ---- Diarization → speaker turns
    if diarizer == "pyannote":
        if not hf_token:
            raise SystemExit("pyannote selected but no --hf-token provided")
        from pyannote.audio import Pipeline
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
        diar = pipeline(str(audio))
        turns=[]
        for turn, _, spk in diar.itertracks(yield_label=True):
            turns.append((float(turn.start), float(turn.end), str(spk)))
        speakers=sorted({spk for _,_,spk in turns}) or ["S1"]
        if len(speakers) > 2:
            dur_by_sp = {sp: sum((e-s) for s,e,spk in turns if spk==sp) for sp in speakers}
            top2 = [sp for sp,_ in sorted(dur_by_sp.items(), key=lambda kv: kv[1], reverse=True)[:2]]
            mapping = {top2[0]:"spkA", top2[1]:"spkB"}
            turns = [(s,e,mapping[sp]) for s,e,sp in turns if sp in top2]
        else:
            mapping = {spk: lab for spk,lab in zip(speakers, ["spkA","spkB"])}
            turns = [(s,e,mapping.get(sp,"spkA")) for s,e,sp in turns]
    else:
        turns=_diarize_kmeans_by_sentence(sent_bounds, y, sr)

    if verbose:
        total_dur = len(y)/sr if sr else 0.0
        print(f"[INFO] Audio duration ≈ {total_dur:.2f}s  | #turns={len(turns)}")

    # ---- Stats helpers
    def _wc_in_span(a_s: float, b_s: float) -> int:
        wsub = _sc_words_in_range(words, a_s, b_s)
        return sum(1 for w in wsub if any(c.isalnum() for c in (w.get("w") or "")))

    # ---- Pass 1: compute per-sentence WPS + speaker
    sent_info = []
    by_spk_wps = {"spkA": [], "spkB": []}
    for (s,e), meta in zip(sent_bounds, sent_items):
        dur = max(1e-3, float(e) - float(s))
        wc  = _wc_in_span(s, e)
        wps = wc / dur
        spk = _sc_majority_speaker((s,e), turns)
        note = (meta.get("note") or "").strip()
        sent_info.append({"start": s, "end": e, "speaker": spk, "wc": wc, "dur": dur, "wps": wps, "note": note})
        if wc > 0:
            by_spk_wps.setdefault(spk, []).append(wps)

    # Speaker averages (fallback to global avg)
    all_wps = [x["wps"] for x in sent_info if x["wc"] > 0]
    global_avg = float(_np.mean(all_wps)) if all_wps else 0.0
    avg_wps = {
        "spkA": (float(_np.mean(by_spk_wps.get("spkA", []))) if by_spk_wps.get("spkA") else global_avg),
        "spkB": (float(_np.mean(by_spk_wps.get("spkB", []))) if by_spk_wps.get("spkB") else global_avg),
    }

    if verbose:
        print(f"[BASE] spkA avg_wps={avg_wps['spkA']:.3f}  | spkB avg_wps={avg_wps['spkB']:.3f}  | global={global_avg:.3f}")

    # ---- Pass 2: decisions
    raw_spans = []  # tuples (s,e,note)
    def _is_rep(note: str) -> bool:
        n=note.lower()
        return ("repet" in n) or ("repeat" in n) or ("dup" in n) or ("again" in n)

    for si in sent_info:
        spk_mean = avg_wps.get(si["speaker"], global_avg)
        if si["wps"] < spk_mean:
            decision = "slow rate"
            raw_spans.append((si["start"], si["end"], decision))
            if verbose:
                print(f"[CUT] {si['start']:.2f}-{si['end']:.2f}s {si['speaker']} wps={si['wps']:.3f} < {spk_mean:.3f} → slow rate (wc={si['wc']}, dur={si['dur']:.2f})")
        else:
            if _is_rep(si["note"]):
                raw_spans.append((si["start"], si["end"], "repetition"))
                if verbose:
                    print(f"[CUT] {si['start']:.2f}-{si['end']:.2f}s {si['speaker']} wps={si['wps']:.3f} ≥ {spk_mean:.3f} & repetition")
            elif verbose:
                print(f"[KEEP] {si['start']:.2f}-{si['end']:.2f}s {si['speaker']} wps={si['wps']:.3f} ≥ {spk_mean:.3f}")

    # Merge close/overlapping, then prune ultra-short
    if raw_spans:
        merged = []
        for (s,e,n) in sorted(raw_spans, key=lambda x:(x[0],x[1])):
            if not merged: merged.append([s,e,n]); continue
            ps,pe,pn = merged[-1]
            if (s - pe) < merge_gap:
                merged[-1][1] = max(pe, e)
            else:
                merged.append([s,e,n])
        final = [(s,e,n) for (s,e,n) in merged if (e-s) >= 0.12]
    else:
        final = []

    removals_ms = [(_sc_s_to_ms(s), _sc_s_to_ms(e)) for (s,e,_) in final]
    detail = [{"start": round(s,3), "end": round(e,3), "note": n, "speaker": spk}
              for (s,e,n), spk in zip(final, [ _sc_majority_speaker((s,e), turns) for (s,e,_) in final ])]
    return {"removals_ms": removals_ms, "detail": detail}

# ---------- High-level pipelines ----------
def pipeline_analyze_render(
    input_path: Path,
    analyze_kwargs: Dict, *,
    out_dir: Path, xfade_ms:int, snap_ms:int, min_sil_ms:int, sil_thresh_db:int, pad_ms:int,
    verbose: bool
):
    if not _lazy_analyze_available():
        raise SystemExit("analyze.py not found or import failed. Place it next to makefile.py.")
    import analyze  # noqa

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    edits_dir = out_dir / "edits"; edits_dir.mkdir(exist_ok=True)

    res = analyze.analyze(input_file=str(input_path), **analyze_kwargs)

    stem=input_path.stem
    raw_pairs = [(int(a),int(b)) for (a,b) in res["llm"]["removals_ms"]]

    snap = snap_and_keep(input_path, raw_pairs,
                         snap_ms=snap_ms, sil_thresh_db=sil_thresh_db, min_sil_ms=min_sil_ms, pad_ms=pad_ms,
                         verbose=verbose)

    snap_path = edits_dir / f"{stem}_removals_snapped.json"
    snap_path.write_text(json.dumps({"removals_ms":snap["removals_snapped_ms"], "keep_ms":snap["keep_ms"]},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] snapped JSON: {snap_path.resolve()}")

    out_audio = out_dir / "cleaned_audio.wav"
    render(input_path, snap["keep_ms"], out_audio, xfade_ms=xfade_ms, verbose=verbose)
    print(f"[OK] wrote {out_audio.resolve()}")

def pipeline_smartcuts_render(
    input_path: Path, transcript_json: Path, llm_json: Path, *,
    out_dir: Path, xfade_ms:int, snap_ms:int, min_sil_ms:int, sil_thresh_db:int, pad_ms:int,
    diarizer:str, hf_token:Optional[str],
    min_pause:float, merge_gap:float, allow_no_note:bool,
    verbose: bool
):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    edits_dir = out_dir / "edits"; edits_dir.mkdir(exist_ok=True)

    sc = smart_cuts(input_path, transcript_json, llm_json,
                    diarizer=diarizer, hf_token=hf_token, min_pause=min_pause, merge_gap=merge_gap,
                    allow_no_note=allow_no_note, verbose=verbose)
    stem=input_path.stem

    snap = snap_and_keep(input_path, [(int(a),int(b)) for (a,b) in sc["removals_ms"]],
                         snap_ms=snap_ms, sil_thresh_db=sil_thresh_db, min_sil_ms=min_sil_ms, pad_ms=pad_ms,
                         verbose=verbose)

    snap_path = edits_dir / f"{stem}_removals_wps_snapped.json"
    snap_path.write_text(json.dumps({"removals_ms":snap["removals_snapped_ms"], "keep_ms":snap["keep_ms"]},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] snapped JSON: {snap_path.resolve()}")

    out_audio = out_dir / "cleaned_audio.wav"
    render(input_path, snap["keep_ms"], out_audio, xfade_ms=xfade_ms, verbose=verbose)
    print(f"[OK] wrote {out_audio.resolve()}")

def pipeline_apply_render(
    input_path: Path, edits_json: Path, *,
    out_dir: Path, xfade_ms:int, pad_ms:int, verbose: bool
):
    data=json.loads(Path(edits_json).read_text(encoding="utf-8"))
    keeps=data.get("keep_ms")
    if not keeps:
        dur=ffprobe_ms(input_path)
        removals=data.get("removals_ms", [])
        keeps=keep_from_remove(dur, [(int(a),int(b)) for (a,b) in removals], pad=pad_ms)
    out_audio = Path(out_dir) / "cleaned_audio.wav"
    render(input_path, [(int(a),int(b)) for (a,b) in keeps], out_audio, xfade_ms=xfade_ms, verbose=verbose)
    print(f"[OK] wrote {out_audio.resolve()}")

# ---------- CLI ----------
def main():
    ap=argparse.ArgumentParser(description="makefile.py — analyze/smart-cuts + FFmpeg render")
    sub=ap.add_subparsers(dest="cmd", required=True)

    # render: analyze → snap → render
    ap_r=sub.add_parser("render", help="Analyze (LLM) → snap-to-silence → render WAV")
    ap_r.add_argument("input")
    ap_r.add_argument("--apply", action="store_true", help="Actually render cleaned_audio.wav")
    ap_r.add_argument("--out", default="out")
    ap_r.add_argument("--xfade-ms", type=int, default=80)
    ap_r.add_argument("--snap-ms", type=int, default=600)
    ap_r.add_argument("--min-sil-ms", type=int, default=120)
    ap_r.add_argument("--sil-thresh-db", type=int, default=-35)
    ap_r.add_argument("--pad-ms", type=int, default=60)
    # analyze-only kwargs passthrough
    ap_r.add_argument("--model", default="openai/gpt-oss-120b")
    ap_r.add_argument("--api-key", default=os.getenv("OPENROUTER_API_KEY"))
    ap_r.add_argument("--whisper-model", default="small")
    ap_r.add_argument("--device", default="auto", choices=["cpu","cuda","auto"])
    ap_r.add_argument("--language", default="")
    ap_r.add_argument("--system", default=None)
    ap_r.add_argument("--no-system", action="store_true")
    ap_r.add_argument("--prompt", help="Inline user prompt template")
    ap_r.add_argument("--prompt-file", help="Load user prompt template from file")
    ap_r.add_argument("--structured-json", action="store_true")
    ap_r.add_argument("--no-words", action="store_true")
    ap_r.add_argument("--ctx-limit-tok", type=int, default=131_000)
    ap_r.add_argument("--reserve-tok", type=int, default=2_000)
    ap_r.add_argument("--max-output-tok", type=int, default=1_500)
    ap_r.add_argument("--llm-connect-timeout", type=int, default=30)
    ap_r.add_argument("--llm-read-timeout", type=int, default=900)
    ap_r.add_argument("--no-live", action="store_true", help="Disable live token printing from LLM.")
    ap_r.add_argument("--retranscribe", action="store_true", help="Force re-transcription even if a transcript file exists.")
    ap_r.add_argument("-v","--verbose", action="store_true")

    # smart-cuts: WPS → snap → render
    ap_s=sub.add_parser("smart-cuts", help="WPS-based smart cuts → snap-to-silence → render")
    ap_s.add_argument("--audio", required=True)
    ap_s.add_argument("--transcript", required=True, help="Transcript JSON with segments+words (ms).")
    ap_s.add_argument("--llm-json", required=True, help="LLM spans JSON (seconds or ms; 'removals' or 'removals_ms').")
    ap_s.add_argument("--diarizer", choices=["kmeans","pyannote"], default="kmeans")
    ap_s.add_argument("--hf-token", default=os.getenv("HUGGINGFACE_TOKEN"))
    ap_s.add_argument("--min-pause", type=float, default=MIN_PAUSE_FOR_EDGES_S)
    ap_s.add_argument("--merge-gap", type=float, default=MERGE_GAP_DEFAULT_S)
    ap_s.add_argument("--allow-no-note", action="store_true")
    ap_s.add_argument("--out", default="out")
    ap_s.add_argument("--xfade-ms", type=int, default=80)
    ap_s.add_argument("--snap-ms", type=int, default=600)
    ap_s.add_argument("--min-sil-ms", type=int, default=120)
    ap_s.add_argument("--sil-thresh-db", type=int, default=-35)
    ap_s.add_argument("--pad-ms", type=int, default=60)
    ap_s.add_argument("--apply", action="store_true", help="Actually render cleaned_audio.wav")
    ap_s.add_argument("-v","--verbose", action="store_true")

    # apply-only: from existing JSON (snapped or raw)
    ap_a=sub.add_parser("apply", help="Render from existing JSON (snapped or raw).")
    ap_a.add_argument("input")
    ap_a.add_argument("--edits-json", required=True)
    ap_a.add_argument("--out", default="out")
    ap_a.add_argument("--xfade-ms", type=int, default=80)
    ap_a.add_argument("--pad-ms", type=int, default=60)
    ap_a.add_argument("-v","--verbose", action="store_true")

    args=ap.parse_args()
    require_tools()

    if args.cmd=="render":
        analyze_kwargs = dict(
            write_files=True,
            out_dir=args.out,
            verbose=args.verbose,
            api_key=args.api_key,
            model=args.model,
            whisper_model=args.whisper_model,
            device=args.device,
            language=args.language,
            retranscribe=args.retranscribe,
            system_prompt=(None if args.no_system else args.system),
            template=(Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else (args.prompt or None)),
            include_words_preference=(not args.no_words),
            ctx_limit_tok=args.ctx_limit_tok,
            reserve_tok=args.reserve_tok,
            max_output_tok=args.max_output_tok,
            structured_json=args.structured_json,
            live=(not args.no_live),
            llm_connect_timeout=args.llm_connect_timeout,
            llm_read_timeout=args.llm_read_timeout,
        )
        if args.apply:
            pipeline_analyze_render(
                input_path=Path(args.input),
                analyze_kwargs=analyze_kwargs,
                out_dir=Path(args.out),
                xfade_ms=args.xfade_ms, snap_ms=args.snap_ms, min_sil_ms=args.min_sil_ms,
                sil_thresh_db=args.sil_thresh_db, pad_ms=args.pad_ms,
                verbose=args.verbose
            )
        else:
            print("[HINT] Run with --apply to render cleaned_audio.wav")


    elif args.cmd=="smart-cuts":
        # Save intermediate removals (WPS decisions) for inspection
        res = smart_cuts(Path(args.audio), Path(args.transcript), Path(args.llm_json),
                         diarizer=args.diarizer, hf_token=args.hf_token,
                         min_pause=args.min_pause, merge_gap=args.merge_gap,
                         allow_no_note=args.allow_no_note, verbose=args.verbose)
        out_dir=Path(args.out); edits_dir=out_dir / "edits"; edits_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(args.audio).stem
        raw_path = edits_dir / f"{stem}_removals_wps.json"
        raw_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] smart-cuts JSON: {raw_path.resolve()}")

        if args.apply:
            pipeline_smartcuts_render(
                Path(args.audio), Path(args.transcript), Path(args.llm_json),
                out_dir=out_dir, xfade_ms=args.xfade_ms, snap_ms=args.snap_ms,
                min_sil_ms=args.min_sil_ms, sil_thresh_db=args.sil_thresh_db, pad_ms=args.pad_ms,
                diarizer=args.diarizer, hf_token=args.hf_token,
                min_pause=args.min_pause, merge_gap=args.merge_gap,
                allow_no_note=args.allow_no_note, verbose=args.verbose
            )
        else:
            print("[HINT] Run with --apply to render cleaned_audio.wav")

    elif args.cmd=="apply":
        pipeline_apply_render(
            Path(args.input), Path(args.edits_json),
            out_dir=Path(args.out), xfade_ms=args.xfade_ms, pad_ms=args.pad_ms, verbose=args.verbose
        )

if __name__ == "__main__":
    main()
