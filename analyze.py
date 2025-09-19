#!/usr/bin/env python3
"""
analyze.py — Whisper → OpenRouter (customizable prompts) → snap-to-silence → optional FFmpeg render

Live-by-default:
• Streams model output to your terminal in real time and WAITS until the stream ends ([DONE]).
• After streaming finishes, parses the final JSON (last fenced block / last object with "removals") or salvages pairs.

Context-aware refactor (131k-friendly):
• Auto-sizes prompt (≈tokens) and chunks windows to fit a context limit (default 131k).
• Tries with WORDS_JSON first, then drops it if needed, then splits into smaller windows.
• Compact code, verbose logs via -v.
• Robust JSON salvage; FFmpeg acrossfade with proper semicolons between filters.

Deps:  pip install faster-whisper requests  •  FFmpeg 8+ & ffprobe on PATH
Usage:
  $env:OPENROUTER_API_KEY="sk-or-..."   # or: export OPENROUTER_API_KEY=...
  python analyze.py input.wav -v --apply
  # 131k ctx planning:
  python analyze.py input.wav -v --ctx-limit-tok 131000 --reserve-tok 2000 --max-output-tok 1500 --apply
"""

import os, sys, re, json, argparse, subprocess, time
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import requests
from faster_whisper import WhisperModel

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# -------------------- Default prompts --------------------
DEFAULT_SYSTEM = (
    "You are a professional podcast editor. "
    "Respond ONLY with a strict JSON object — no explanations, no prose."
)

DEFAULT_TEMPLATE = """\
Act like a professional podcast editor.
From the transcript alone, decide any time spans to REMOVE that will make the conversation smoother without abrupt cuts.
Return JSON only (numbers are seconds): {"removals":[{"start":number,"end":number,"note"?:string}]}

SEGMENTS_JSON:
{SEGMENTS_JSON}

WORDS_JSON (may be omitted to fit context):
{WORDS_JSON}
"""

# -------------------- Tiny utils --------------------
def sh(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

def log(v: bool, *a):
    if v: print(*a)

def mask(k: Optional[str]) -> str:
    return k[:10] + "…" + k[-6:] if isinstance(k,str) and len(k)>20 else "<hidden>"

def normalize_key(k: Optional[str]) -> str:
    if not k: raise SystemExit("Set OPENROUTER_API_KEY or pass --api-key")
    k=k.strip()
    if not k.startswith("sk-or-"): raise SystemExit("Expected an OpenRouter key (starts with 'sk-or-').")
    return k

def require_tools():
    for exe in ("ffmpeg","ffprobe"):
        try:
            p = sh([exe, "-version"])
        except FileNotFoundError:
            raise SystemExit(f"[ERR] {exe} not found on PATH. Install FFmpeg 8+ and ensure it's on PATH.")
        if p.returncode != 0:
            raise SystemExit(f"[ERR] {exe} not available: {p.stderr.strip() or p.stdout.strip()}")

# -------------------- Media helpers --------------------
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

def merge_ms(r: List[Tuple[int,int]], gap: int) -> List[Tuple[int,int]]:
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

# -------------------- Whisper --------------------
def pick_device(dev: str) -> str:
    if dev=="auto":
        try:
            import torch  # type: ignore
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return dev

def transcribe(path: Path, model="small", device="cpu", language="", verbose=False) -> Dict[str, List[dict]]:
    dev=pick_device(device)
    log(verbose, f"[INFO] Transcribing: {path.name} (whisper={model}, device={dev})")
    ct="float16" if dev=="cuda" else "int8"
    try: m=WhisperModel(model, device=dev, compute_type=ct)
    except Exception: m=WhisperModel(model, device=dev, compute_type="int8")
    it, info = m.transcribe(str(path), vad_filter=True, word_timestamps=True,
                            language=(language or None), temperature=0.0)
    segs: List[dict]=[]; words: List[dict]=[]
    for s in it:
        s0=max(0.0, float(s.start or 0.0)); e0=max(s0, float(s.end or 0.0))
        segs.append({"start":int(round(s0*1000)),"end":int(round(e0*1000)),"text":s.text.strip()})
        for w in (s.words or []):
            w0=float(w.start or s0); w1=float(w.end or w0)
            words.append({"t":int(round(w0*1000)),"d":max(1,int(round((w1-w0)*1000))),"w":(w.word or "").strip()})
    log(verbose, f"[INFO] Segments: {len(segs)} | Words: {len(words)}")
    return {"segments":segs,"words":words}

# -------------------- Prompt & context planning --------------------
def normalize_removals_units(items: list, duration_ms: int, verbose: bool=False) -> List[Tuple[int,int]]:
    vals=[]
    for r in (items or []):
        try:
            vals += [float(r.get("start",0) or 0), float(r.get("end",0) or 0)]
        except Exception:
            continue
    if not vals: return []
    m=max(vals); dur_s=duration_ms/1000.0
    if m <= dur_s*1.2:
        scale=1000; reason="seconds→ms"
    elif m <= duration_ms*1.2:
        scale=1; reason="already ms"
    else:
        scale=1000 if m < 1000 else 1; reason=f"heuristic ({'sec' if scale==1000 else 'ms'})"
    if verbose: print(f"[INFO] Units: {reason} (max={m:.3f}, dur_ms={duration_ms})")
    out=[]
    for r in (items or []):
        try:
            s=float(r.get("start",0) or 0); e=float(r.get("end",0) or 0)
            s_ms=int(round(s*scale)); e_ms=int(round(e*scale))
            if e_ms > s_ms: out.append((s_ms,e_ms))
        except Exception:
            continue
    return out

def ensure_placeholders(t: str) -> str:
    return t if ("{SEGMENTS_JSON}" in t and "{WORDS_JSON}" in t) else (
        t.rstrip()+"\n\nSEGMENTS_JSON:\n{SEGMENTS_JSON}\n\nWORDS_JSON:\n{WORDS_JSON}"
    )

def estimate_tokens_from_text(s: str) -> int:
    if not s: return 0
    ascii_cnt = sum(1 for ch in s if ord(ch) < 128)
    non_ascii = len(s) - ascii_cnt
    return (ascii_cnt + 3)//4 + non_ascii

def estimate_prompt_tokens(template: str, segs: list, words: list, include_words: bool) -> int:
    seg_json = json.dumps({"segments":segs}, ensure_ascii=False)
    word_json = json.dumps({"words":words}, ensure_ascii=False) if include_words else "<omitted>"
    prompt = template.replace("{SEGMENTS_JSON}", seg_json).replace("{WORDS_JSON}", word_json)
    return estimate_tokens_from_text(prompt)

def words_between(words: List[dict], a: int, b: int) -> List[dict]:
    return [w for w in words if a <= w['t'] < b]

def plan_windows_by_ctx(segs: List[dict], words: List[dict], template: str,
                        ctx_limit_tok: int, reserve_tok: int,
                        prefer_words: bool, verbose: bool) -> List[Tuple[List[dict], bool]]:
    budget = max(1000, ctx_limit_tok - max(0, reserve_tok))
    out: List[Tuple[List[dict], bool]] = []
    cur: List[dict] = []; cur_with_words = prefer_words

    def fits(test: List[dict], with_words: bool) -> bool:
        if not test: return True
        a, b = test[0]['start'], test[-1]['end']
        toks = estimate_prompt_tokens(template, test, words_between(words, a, b), with_words)
        log(verbose, f"[PLAN] try window {a}–{b} ms | words={'on' if with_words else 'off'} | ≈{toks} tok (budget {budget})")
        return toks <= budget

    i=0
    while i < len(segs):
        s = segs[i]; test = cur + [s]
        if fits(test, True):
            cur=test; cur_with_words=True; i+=1; continue
        if fits(test, False):
            cur=test; cur_with_words=False; i+=1; continue
        if cur:
            out.append((cur, cur_with_words)); cur=[]; cur_with_words=prefer_words; continue
        out.append(([s], False)); i+=1
    if cur: out.append((cur, cur_with_words))
    return out

def build_user_prompt(template: str, segs: list, words: list, include_words: bool) -> str:
    seg_json=json.dumps({"segments":segs}, ensure_ascii=False)
    word_block = json.dumps({"words":words}, ensure_ascii=False) if include_words else "<omitted>"
    return template.replace("{SEGMENTS_JSON}", seg_json).replace("{WORDS_JSON}", word_block)

# -------------------- JSON salvage helpers --------------------
def _strip_fences(t: str) -> str:
    t=(t or "").strip()
    if t.startswith("```"):
        nl=t.find("\n")
        if nl!=-1: t=t[nl+1:]
    if t.endswith("```"): t=t[:-3]
    return t.strip()

def _first_json_loose(text: str) -> Optional[dict]:
    t=_strip_fences(text)
    try: return json.loads(t)
    except Exception: pass
    t2=t.replace(", ]", "]").replace(", }", "}")
    try: return json.loads(t2)
    except Exception: pass
    a=t.find("{"); b=t.rfind("}")
    if a!=-1 and b!=-1 and b>a:
        s=t[a:b+1]; s2=s.replace(", ]", "]").replace(", }", "}")
        try: return json.loads(s2)
        except Exception: pass
    return None

def _salvage_pairs(text: str) -> dict:
    t=_strip_fences(text)
    items=[]; i=0; n=len(t)
    while True:
        i=t.find('"start"', i)
        if i==-1: break
        j=t.find(':', i)
        if j==-1: break
        k=j+1
        while k<n and t[k] in " \t\n\r": k+=1
        ns=k
        while k<n and t[k] in "+-0123456789.eE": k+=1
        try: s_val=float(t[ns:k])
        except Exception: i=k; continue
        eidx=t.find('"end"', k, min(n, k+300))
        if eidx==-1: i=k; continue
        cj=t.find(':', eidx)
        if cj==-1: i=k; continue
        ck=cj+1
        while ck<n and t[ck] in " \t\n\r": ck+=1
        ne=ck
        while ne<n and ne<cj+200 and t[ne] in "+-0123456789.eE": ne+=1
        try: e_val=float(t[ck:ne])
        except Exception: i=ne; continue
        if e_val < s_val: s_val, e_val = e_val, s_val
        if e_val > s_val: items.append({"start": s_val, "end": e_val})
        i=ne
    return {"removals": items}

def _last_fenced_json(text: str) -> Optional[str]:
    t=text or ""; blocks=[]; i=0
    while True:
        a=t.find("```", i)
        if a==-1: break
        lang_end=t.find("\n", a+3)
        if lang_end==-1: break
        lang=t[a+3:lang_end].strip().lower()
        b=t.find("```", lang_end+1)
        if b==-1: break
        body=t[lang_end+1:b]
        blocks.append((lang, body))
        i=b+3
    for lang, body in reversed(blocks):
        if lang in ("json",""): return body
    return None

def _slice_enclosing_json_at(t: str, pos: int) -> Optional[str]:
    if pos < 0 or pos >= len(t): return None
    in_str=False; esc=False; start=None
    i=pos
    while i>=0:
        ch=t[i]
        if ch=='"' and not esc: in_str=not in_str
        esc=(ch=='\\' and not esc)
        if not in_str and ch=='{': start=i; break
        i-=1
    if start is None: return None
    in_str=False; esc=False; depth=0
    for j in range(start, len(t)):
        ch=t[j]
        if ch=='"' and not esc: in_str=not in_str
        elif not in_str:
            if ch=='{': depth+=1
            elif ch=='}':
                depth-=1
                if depth==0: return t[start:j+1]
        esc=(ch=='\\' and not esc)
    return None

def _last_json_object_with_key(text: str, key: str = '"removals"') -> Optional[str]:
    idx=text.rfind(key)
    if idx==-1: return None
    return _slice_enclosing_json_at(text, idx)

def _best_json_from_text(text: str) -> Optional[dict]:
    candidates=[]
    block=_last_fenced_json(text)
    if block: candidates.append(block)
    obj=_last_json_object_with_key(text, '"removals"')
    if obj: candidates.append(obj)
    candidates.append(text)
    for cand in candidates:
        d=_first_json_loose(cand)
        if isinstance(d,dict) and "removals" in d and isinstance(d["removals"], list): return d
        salv=_salvage_pairs(cand)
        if salv.get("removals"): return salv
    return None

# -------------------- LLM (live streaming, waits until [DONE]) --------------------
def ask_openrouter(api_key: str, model: str, user_prompt: str, system_prompt: Optional[str],
                   max_output_tokens:int, *, verbose=False, structured_json: bool=False,
                   connect_timeout:int=30, read_timeout:int=600, live:bool=True) -> dict:
    """Streams tokens live (to stdout) and blocks until complete. Returns parsed dict."""
    headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json",
             "HTTP-Referer":"http://localhost","X-Title":"cli-podcast-cleaner"}

    def make_body(stream: bool, force_structured: bool=False) -> dict:
        messages=[]
        if system_prompt is not None: messages.append({"role":"system","content":system_prompt})
        messages.append({"role":"user","content":user_prompt})
        body={"model":model,"messages":messages,"temperature":0.2,"max_tokens":max_output_tokens}
        if stream: body["stream"]=True
        if force_structured or structured_json:
            body["response_format"]={
                "type":"json_schema","json_schema":{"name":"removals_schema","schema":{
                    "type":"object","properties":{"removals":{"type":"array","items":{
                        "type":"object","properties":{
                            "start":{"type":"number"},"end":{"type":"number"},"note":{"type":"string"}},
                        "required":["start","end"],"additionalProperties":False}}},"required":["removals"],
                    "additionalProperties":False}}
            }
        return body

    def post_stream(body) -> Tuple[str,str]:
        text_parts: List[str]=[]
        tool_args_chunks: Dict[int,str]={}
        with requests.post(OPENROUTER_URL, headers=headers, data=json.dumps(body), stream=True,
                           timeout=(connect_timeout, read_timeout)) as r:
            if r.status_code>=400: raise SystemExit(f"[OpenRouter] {r.status_code}: {r.text[:500]}")
            for raw in r.iter_lines(decode_unicode=True, chunk_size=1):
                if not raw or raw.startswith(":"): continue
                if not raw.startswith("data: "): continue
                payload = raw[6:].strip()
                if payload=="[DONE]": break
                try:
                    obj=json.loads(payload)
                except Exception:
                    log(verbose, f"[LLM Stream WARNING] Could not parse JSON chunk: {payload}")
                    continue
                ch0=(obj.get("choices") or [{}])[0] or {}
                delta=ch0.get("delta") or {}

                # normal text deltas
                if isinstance(delta,dict) and delta.get("content"):
                    chunk=delta["content"]; text_parts.append(chunk)
                    if live: sys.stdout.write(chunk); sys.stdout.flush()

                # streamed tool_calls
                if "tool_calls" in delta:
                    for tc in delta["tool_calls"]:
                        idx=int(tc.get("index",0)); fn=tc.get("function") or {}; args_piece=fn.get("arguments") or ""
                        if args_piece:
                            tool_args_chunks[idx]=tool_args_chunks.get(idx,"")+args_piece
                            if live: sys.stdout.write(args_piece); sys.stdout.flush()

                # provider sends full message chunks:
                msg=ch0.get("message") or {}
                if isinstance(msg,dict) and msg.get("content"):
                    chunk=msg["content"]; text_parts.append(chunk)
                    if live: sys.stdout.write(chunk); sys.stdout.flush()
        if live: sys.stdout.write("\n"); sys.stdout.flush()
        text="".join(text_parts).strip()
        tool_json=""
        if not text and tool_args_chunks:
            last_idx=max(tool_args_chunks.keys()); tool_json=tool_args_chunks[last_idx]
        return text, tool_json

    def post_blocking(body) -> Tuple[dict,str,str]:
        last=None
        for k in range(4):
            t0=time.time()
            try:
                r=requests.post(OPENROUTER_URL, headers=headers, data=json.dumps(body),
                                timeout=(connect_timeout, read_timeout))
            except requests.RequestException as e:
                last=e; time.sleep(1.5*(k+1)); continue
            dt=time.time()-t0
            log(verbose, f"[LLM] HTTP {r.status_code} in {dt:.2f}s; bytes={len(r.content)}")
            if r.status_code in (429,500,502,503,504):
                last=RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}"); time.sleep(1.5*(k+1)); continue
            if r.status_code>=400: raise SystemExit(f"[OpenRouter] {r.status_code}: {r.text[:500]}")
            payload=r.json()
            msg=(payload.get("choices",[{}])[0] or {}).get("message",{}) or {}
            txt=(msg.get("content") or "") if isinstance(msg,dict) else ""
            tool_args=""
            if not txt and isinstance(msg,dict):
                tcs=msg.get("tool_calls") or []
                if tcs:
                    fn=(tcs[-1].get("function") or {})
                    tool_args=fn.get("arguments") or ""
            if live and (txt or tool_args):
                sys.stdout.write(txt or tool_args); sys.stdout.write("\n"); sys.stdout.flush()
            return payload, txt, tool_args
        raise SystemExit(f"[OpenRouter] request failed after retries: {last}")

    # 1) Stream first (live & waits)
    content_txt, content_tool = ("","")
    try:
        content_txt, content_tool = post_stream(make_body(stream=True, force_structured=False))
    except Exception as e:
        log(verbose, f"[LLM] Stream failed → fallback: {e}")

    # 2) Fallback to blocking if nothing arrived
    payload={}
    if not (content_txt.strip() or content_tool.strip()):
        payload, txt2, tool2 = post_blocking(make_body(stream=False, force_structured=False))
        content_txt, content_tool = txt2, tool2

    # 3) If still empty, force a strict-JSON retry (blocking)
    if not (content_txt.strip() or content_tool.strip()):
        payload, txt3, tool3 = post_blocking(make_body(stream=False, force_structured=True))
        content_txt, content_tool = txt3, tool3

    blob = content_txt if content_txt.strip() else content_tool
    data = _best_json_from_text(blob)
    if not (isinstance(data,dict) and "removals" in data):
        if payload:
            data = _best_json_from_text(json.dumps(payload, ensure_ascii=False))
    if not (isinstance(data,dict) and "removals" in data):
        data = {"removals":[]}
    if data.get("removals"):
        log(verbose, f"[LLM] Parsed/salvaged removals: {len(data['removals'])}")
    return data

# -------------------- FFmpeg render --------------------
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
    log(verbose, "[FFMPEG] filter_complex_script:", script); log(verbose, text)
    p=sh(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(input_path),
          "-filter_complex_script",str(script),"-map",label,"-vn","-c:a","pcm_s16le",str(out_path)])
    if p.returncode!=0: raise SystemExit(p.stderr)

# -------------------- Main analyze() logic --------------------
def analyze(
    input_file: str,
    # whisper
    whisper_model: str = "small",
    device: str = "auto",
    language: str = "",
    retranscribe: bool = False,
    # llm
    api_key: Optional[str] = None,
    model: str = "openai/gpt-oss-120b",
    template: Optional[str] = None,
    system_prompt: Optional[str] = DEFAULT_SYSTEM,
    include_words_preference: bool = True,
    ctx_limit_tok: int = 131_000,
    reserve_tok: int = 2_000,
    max_output_tok: int = 1_500,
    structured_json: bool = False,
    live: bool = True,
    llm_connect_timeout: int = 30,
    llm_read_timeout: int = 900,
    # output
    out_dir: str = ".",
    write_files: bool = False,
    verbose: bool = False
) -> Dict[str, object]:
    """
    Main analysis pipeline: transcribe, plan windows, ask LLM, return removals.
    Returns: {"llm": {"removals_ms": [[a,b],...], "raw_json": {...}}}
    """
    if not input_file: raise ValueError("input_file is required.")

    final_api_key = normalize_key(api_key or os.getenv("OPENROUTER_API_KEY"))
    log(verbose, f"[CFG] Key: {mask(final_api_key)} | Model: {model}")
    require_tools()

    in_path=Path(input_file);
    final_out_dir=Path(out_dir); final_out_dir.mkdir(parents=True, exist_ok=True)
    edits_dir=final_out_dir/"edits"; edits_dir.mkdir(exist_ok=True)
    tr_dir=final_out_dir/"transcripts"; tr_dir.mkdir(exist_ok=True)
    stem=in_path.stem

    # transcript cache
    tr_path = tr_dir / f"{stem}.json"
    tr = None
    if not retranscribe and tr_path.is_file():
        log(verbose, f"[INFO] Found existing transcript, loading from {tr_path}")
        try:
            tr_data = json.loads(tr_path.read_text(encoding="utf-8"))
            if "segments" in tr_data and "words" in tr_data:
                tr = tr_data
            else:
                log(verbose, "[WARNING] Transcript file is invalid, forcing re-transcription.")
        except json.JSONDecodeError:
            log(verbose, f"[WARNING] Could not parse transcript file, forcing re-transcription.")

    if tr is None:
        log(verbose, "[STEP] Transcribe")
        tr = transcribe(in_path, model=whisper_model, device=device, language=language, verbose=verbose)
        if write_files:
            tr_path.write_text(json.dumps(tr, ensure_ascii=False, indent=2), encoding="utf-8")
            log(verbose, f"[INFO] Saved transcript to {tr_path}")

    final_template = ensure_placeholders(template or DEFAULT_TEMPLATE)

    segs: List[dict]=tr["segments"]; word_list: List[dict]=tr["words"]
    windows=plan_windows_by_ctx(segs, word_list, final_template, ctx_limit_tok, reserve_tok, include_words_preference, verbose)

    all_removals: List[Tuple[int,int]]=[]
    all_raw_jsons: List[dict] = []
    for idx,(win, using_words) in enumerate(windows, 1):
        a,b=win[0]['start'], win[-1]['end']
        win_words = words_between(word_list, a, b) if using_words else []
        user_prompt = build_user_prompt(final_template, win, win_words, include_words=using_words)
        toks = estimate_prompt_tokens(final_template, win, win_words, include_words=using_words)
        log(verbose, f"[STEP] Ask LLM (system={'ON' if system_prompt is not None else 'OFF'}) | window {idx}/{len(windows)} {a}–{b} ms | words={'on' if using_words else 'off'} | ≈{toks} tok")

        llm=ask_openrouter(
            final_api_key, model, user_prompt, system_prompt, max_output_tokens=max_output_tok,
            verbose=verbose, structured_json=structured_json,
            connect_timeout=llm_connect_timeout, read_timeout=llm_read_timeout, live=live
        )
        all_raw_jsons.append(llm)

        try: dur_for_units = ffprobe_ms(in_path)
        except Exception: dur_for_units = b
        pairs = normalize_removals_units(llm.get("removals", []), dur_for_units, verbose=verbose)
        all_removals.extend(pairs)

    removals=merge_ms(all_removals, gap=300)
    if write_files:
        raw_path=(edits_dir/f"{stem}_removals_raw.json")
        raw_path.write_text(json.dumps({"removals_ms":removals}, ensure_ascii=False, indent=2), encoding="utf-8")
        log(verbose, f"[INFO] LLM removals merged: {len(removals)}")
        print(f"[OK] raw edits: {raw_path.resolve()}")

    return {"llm": {"removals_ms": removals, "raw_json": all_raw_jsons}}


# -------------------- CLI wrapper --------------------
def main_cli():
    ap=argparse.ArgumentParser(description="analyze.py — Transcribe + LLM-based removal suggestions.")
    ap.add_argument("input", nargs="?", help="Audio/video file (omit for --show-default-prompts or --only-apply)")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--device", default="auto", choices=["cpu","cuda","auto"])
    ap.add_argument("--language", default="")
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--prompt", help="Inline user prompt template")
    ap.add_argument("--prompt-file", help="Load user prompt template from file")
    ap.add_argument("--show-default-prompts", action="store_true")
    ap.add_argument("--structured-json", action="store_true")
    ap.add_argument("--no-words", action="store_true", help="Never include WORDS_JSON (default: try with words then drop if needed)")
    ap.add_argument("--ctx-limit-tok", type=int, default=131_000)
    ap.add_argument("--reserve-tok", type=int, default=2_000)
    ap.add_argument("--max-output-tok", type=int, default=1_500)
    ap.add_argument("--out", default=".")
    ap.add_argument("--xfade-ms", type=int, default=80)
    ap.add_argument("--snap-ms", type=int, default=600)
    ap.add_argument("--min-sil-ms", type=int, default=120)
    ap.add_argument("--sil-thresh-db", type=int, default=-35)
    ap.add_argument("--pad-ms", type=int, default=60)
    ap.add_argument("--apply", action="store_true", help="Render cleaned_audio.wav after analysis")
    ap.add_argument("--only-apply", action="store_true", help="Just render from an existing edits JSON")
    ap.add_argument("--edits-json", help="Path to *_removals_snapped.json or *_removals_raw.json for --only-apply")
    ap.add_argument("--llm-connect-timeout", type=int, default=30)
    ap.add_argument("--llm-read-timeout", type=int, default=900)
    ap.add_argument("--no-live", action="store_true")
    ap.add_argument("--retranscribe", action="store_true")
    ap.add_argument("-v","--verbose", action="store_true")
    args=ap.parse_args()

    if args.show_default_prompts:
        print("\n===== DEFAULT SYSTEM =====\n"+DEFAULT_SYSTEM)
        print("===== DEFAULT TEMPLATE =====\n"+DEFAULT_TEMPLATE+"\n===== END DEFAULT PROMPTS =====\n")
        return

    in_path = Path(args.input) if args.input else None

    # Handle --only-apply separately as it doesn't run analysis
    if args.only_apply:
        if not in_path: raise SystemExit("Provide the original input file for timing/reference.")
        if not args.edits_json: raise SystemExit("Provide --edits-json path for apply-only mode.")
        require_tools()
        out_dir=Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
        data=json.loads(Path(args.edits_json).read_text(encoding="utf-8"))
        keeps=data.get("keep_ms")
        if not keeps:
            dur=ffprobe_ms(in_path)
            keeps=keep_from_remove(dur, data.get("removals_ms", []), pad=args.pad_ms)
        out_audio=out_dir/"cleaned_audio.wav"
        render(in_path, keeps, out_audio, xfade_ms=args.xfade_ms, verbose=args.verbose)
        print(f"[OK] wrote {out_audio}"); return

    if not in_path: raise SystemExit("Provide an input file (or use --show-default-prompts / --only-apply).")

    # Prepare args for analyze()
    template = args.prompt or (Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else None)
    system_prompt = None if args.no_system else args.system

    res = analyze(
        input_file=str(in_path),
        whisper_model=args.whisper_model,
        device=args.device,
        language=args.language,
        retranscribe=args.retranscribe,
        api_key=args.api_key,
        model=args.model,
        template=template,
        system_prompt=system_prompt,
        include_words_preference=(not args.no_words),
        ctx_limit_tok=args.ctx_limit_tok,
        reserve_tok=args.reserve_tok,
        max_output_tok=args.max_output_tok,
        structured_json=args.structured_json,
        live=(not args.no_live),
        llm_connect_timeout=args.llm_connect_timeout,
        llm_read_timeout=args.llm_read_timeout,
        out_dir=args.out,
        write_files=True,
        verbose=args.verbose
    )

    removals = res["llm"]["removals_ms"]

    # Snap and save snapped JSON
    log(args.verbose, "[STEP] Snap to silence & build keep ranges")
    dur=ffprobe_ms(in_path)
    sils=silences_ms(in_path, args.sil_thresh_db, args.min_sil_ms)
    snapped=[(nearest(sils,a,args.snap_ms), nearest(sils,b,args.snap_ms)) for a,b in removals]
    snapped=[(a, b if b>a else a+50) for a,b in snapped]
    snapped=[(max(0,a), min(dur,b)) for a,b in snapped if b>a]
    snapped=merge_ms(snapped, gap=300)
    keeps=keep_from_remove(dur, snapped, pad=args.pad_ms)

    out_dir = Path(args.out)
    edits_dir = out_dir / "edits"
    stem = in_path.stem
    snap_path=(edits_dir/f"{stem}_removals_snapped.json")
    snap_path.write_text(json.dumps({"removals_ms":snapped, "keep_ms":keeps}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(args.verbose, f"[INFO] Snapped removals: {len(snapped)} | Keeps: {len(keeps)}")
    print(f"[OK] snapped: {snap_path.resolve()}")
    print(f"[OK] JSON saved: {edits_dir}")

    if args.apply:
        log(args.verbose, "[STEP] Render with FFmpeg")
        out_audio=out_dir/"cleaned_audio.wav"
        render(in_path, keeps, out_audio, xfade_ms=args.xfade_ms, verbose=args.verbose)
        print(f"[OK] wrote {out_audio}")

if __name__=="__main__":
    main_cli()
