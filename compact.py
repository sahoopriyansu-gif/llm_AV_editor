#!/usr/bin/env python3
"""
magic2_compact.py — Whisper → OpenRouter (customizable prompts) → snap-to-silence → optional FFmpeg render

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
  python magic2_compact.py input.wav -v --apply
  # 131k ctx planning:
  python magic2_compact.py input.wav -v --ctx-limit-tok 131000 --reserve-tok 2000 --max-output-tok 1500 --apply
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

# -------------------- Main --------------------
def main():
    ap=argparse.ArgumentParser(description="Podcast cleaner (shorter, verbose, context-aware).")
    ap.add_argument("input", nargs="?", help="Audio/video file (omit only with --show-default-prompts or --only-apply)")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--api-key", default=os.getenv("OPENROUTER_API_KEY"))
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--device", default="cpu", choices=["cpu","cuda","auto"])
    ap.add_argument("--language", default="")
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--prompt", help="Inline user prompt template")
    ap.add_argument("--prompt-file", help="Load user prompt template from file")
    ap.add_argument("--show-default-prompts", action="store_true")
    ap.add_argument("--structured-json", action="store_true")
    ap.add_argument("--no-words", action="store_true", help="Never include WORDS_JSON (default: try with words then drop if needed)")
    ap.add_argument("--ctx-limit-tok", type=int, default=131_000, help="Model context window tokens")
    ap.add_argument("--reserve-tok", type=int, default=2_000, help="Safety margin for system/overhead")
    ap.add_argument("--max-output-tok", type=int, default=1_500, help="max_tokens for the LLM response")
    ap.add_argument("--out", default=".")
    ap.add_argument("--xfade-ms", type=int, default=80)
    ap.add_argument("--snap-ms", type=int, default=600)
    ap.add_argument("--min-sil-ms", type=int, default=120)
    ap.add_argument("--sil-thresh-db", type=int, default=-35)
    ap.add_argument("--pad-ms", type=int, default=60)
    ap.add_argument("--apply", action="store_true", help="Render cleaned_audio.wav after analysis")
    ap.add_argument("--only-apply", action="store_true", help="Just render from an existing edits JSON (no LLM/transcribe)")
    ap.add_argument("--edits-json", help="Path to *_removals_snapped.json or *_removals_raw.json for --only-apply")
    ap.add_argument("--llm-connect-timeout", type=int, default=30, help="Connect timeout (seconds)")
    ap.add_argument("--llm-read-timeout", type=int, default=900, help="Read timeout (seconds) for stream/block")
    ap.add_argument("--no-live", action="store_true", help="Disable live token printing (still waits for completion)")
    ap.add_argument("--retranscribe", action="store_true", help="Force re-transcription even if a transcript file exists.")
    ap.add_argument("-v","--verbose", action="store_true")
    args=ap.parse_args()

    if args.show_default_prompts:
        print("\n===== DEFAULT SYSTEM =====\n"+DEFAULT_SYSTEM)
        print("===== DEFAULT TEMPLATE =====\n"+DEFAULT_TEMPLATE+"\n===== END DEFAULT PROMPTS =====\n")
        return

    if args.only_apply:
        if not args.input: raise SystemExit("Provide the original input file for timing/reference.")
        if not args.edits_json: raise SystemExit("Provide --edits-json path for apply-only mode.")
        require_tools()
        in_path=Path(args.input); out_dir=Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
        data=json.loads(Path(args.edits_json).read_text(encoding="utf-8"))
        keeps=data.get("keep_ms")
        if not keeps:
            dur=ffprobe_ms(in_path)
            keeps=keep_from_remove(dur, data.get("removals_ms", []), pad=args.pad_ms)
        out_audio=out_dir/"cleaned_audio.wav"
        render(in_path, keeps, out_audio, xfade_ms=args.xfade_ms, verbose=args.verbose)
        print(f"[OK] wrote {out_audio}"); return

    if not args.input: raise SystemExit("Provide an input file (or use --show-default-prompts / --only-apply).")

    api_key=normalize_key(args.api_key)
    log(args.verbose, f"[CFG] Key: {mask(api_key)} | Model: {args.model}")
    require_tools()

    in_path=Path(args.input); out_dir=Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    edits_dir=out_dir/"edits"; edits_dir.mkdir(exist_ok=True)
    tr_dir=out_dir/"transcripts"; tr_dir.mkdir(exist_ok=True)
    stem=in_path.stem

    # transcript cache
    tr_path = tr_dir / f"{stem}.json"
    tr = None
    if not args.retranscribe and tr_path.is_file():
        log(args.verbose, f"[INFO] Found existing transcript, loading from {tr_path}")
        try:
            tr_data = json.loads(tr_path.read_text(encoding="utf-8"))
            if "segments" in tr_data and "words" in tr_data:
                tr = tr_data
            else:
                log(args.verbose, "[WARNING] Transcript file is invalid, forcing re-transcription.")
        except json.JSONDecodeError:
            log(args.verbose, f"[WARNING] Could not parse transcript file, forcing re-transcription.")

    if tr is None:
        log(args.verbose, "[STEP] Transcribe")
        tr = transcribe(in_path, model=args.whisper_model, device=args.device, language=args.language, verbose=args.verbose)
        tr_path.write_text(json.dumps(tr, ensure_ascii=False, indent=2), encoding="utf-8")
        log(args.verbose, f"[INFO] Saved transcript to {tr_path}")

    template=ensure_placeholders(args.prompt and args.prompt or (Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else DEFAULT_TEMPLATE))
    system_prompt=None if args.no_system else (args.system or None)

    segs: List[dict]=tr["segments"]; word_list: List[dict]=tr["words"]
    windows=plan_windows_by_ctx(segs, word_list, template, args.ctx_limit_tok, args.reserve_tok, not args.no_words, args.verbose)

    all_removals: List[Tuple[int,int]]=[]
    for idx,(win, using_words) in enumerate(windows, 1):
        a,b=win[0]['start'], win[-1]['end']
        win_words = words_between(word_list, a, b) if using_words else []
        user_prompt = build_user_prompt(template, win, win_words, include_words=using_words)
        toks = estimate_prompt_tokens(template, win, win_words, include_words=using_words)
        log(args.verbose, f"[STEP] Ask LLM (system={'ON' if system_prompt is not None else 'OFF'}) | window {idx}/{len(windows)} {a}–{b} ms | words={'on' if using_words else 'off'} | ≈{toks} tok")

        llm=ask_openrouter(
            api_key, args.model, user_prompt, system_prompt, max_output_tokens=args.max_output_tok,
            verbose=args.verbose, structured_json=args.structured_json,
            connect_timeout=args.llm_connect_timeout, read_timeout=args.llm_read_timeout, live=(not args.no_live)
        )

        try: dur_for_units = ffprobe_ms(in_path)
        except Exception: dur_for_units = b
        pairs = normalize_removals_units(llm.get("removals", []), dur_for_units, verbose=args.verbose)
        all_removals.extend(pairs)

    removals=merge_ms(all_removals, gap=300)
    raw_path=(edits_dir/f"{stem}_removals_raw.json")
    raw_path.write_text(json.dumps({"removals_ms":removals}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(args.verbose, f"[INFO] LLM removals merged: {len(removals)}")
    print(f"[OK] raw edits: {raw_path.resolve()}")

    log(args.verbose, "[STEP] Snap to silence & build keep ranges")
    dur=ffprobe_ms(in_path)
    sils=silences_ms(in_path, args.sil_thresh_db, args.min_sil_ms)
    snapped=[(nearest(sils,a,args.snap_ms), nearest(sils,b,args.snap_ms)) for a,b in removals]
    snapped=[(a, b if b>a else a+50) for a,b in snapped]
    snapped=[(max(0,a), min(dur,b)) for a,b in snapped if b>a]
    snapped=merge_ms(snapped, gap=300)
    keeps=keep_from_remove(dur, snapped, pad=args.pad_ms)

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
    main()


# =========================
# === smart-cuts subcmd ===
# =========================
# Numba/librosa-free smart cuts integrated into compact.py
# Usage:
#   python compact.py smart-cuts --audio input.wav --transcript transcripts/input.json --llm-json edits/input_llm_secs.json -v

import json as _json
import numpy as _np
import soundfile as _sf
import pyloudnorm as _pyln
from pathlib import Path as _Path
from typing import List as _List, Tuple as _Tuple, Dict as _Dict, Optional as _Optional
import argparse as _argparse
import sys as _sys
import os as _os

def _sc_ms_to_s(ms: int) -> float: return round(ms/1000.0, 6)
def _sc_s_to_ms(s: float) -> int: return int(round(1000.0*s))

def _sc_load_transcript(p: _Path) -> _Dict:
    d = _json.loads(_Path(p).read_text(encoding="utf-8"))
    assert "segments" in d and "words" in d, "Transcript must contain 'segments' and 'words'."
    return d

def _sc_load_llm_spans(p: _Path) -> _List[_Dict]:
    d = _json.loads(_Path(p).read_text(encoding="utf-8"))
    arr = d.get("sentences") or d.get("removals") or []
    out=[]
    for x in arr:
        try:
            s=float(x.get("start",0.0)); e=float(x.get("end",0.0))
            note=(x.get("note") or "").strip()
            if e>s: out.append({"start":s,"end":e,"note":note})
        except (ValueError,TypeError):
            continue
    return out

def _sc_intervals_overlap(a0,a1,b0,b1)->float:
    return max(0.0, min(a1,b1)-max(a0,b0))

def _sc_majority_speaker(span:_Tuple[float,float], turns:_List[_Tuple[float,float,str]])->_Optional[str]:
    s,e=span; acc={}
    for ds,de,spk in turns:
        ov=_sc_intervals_overlap(s,e,ds,de)
        if ov>0: acc[spk]=acc.get(spk,0.0)+ov
    return max(acc.items(), key=lambda kv: kv[1])[0] if acc else None

def _sc_is_rep(note:str)->bool:
    n=note.lower()
    return ("repet" in n) or ("repeat" in n) or ("dup" in n) or ("again" in n)

def _sc_words_in_range(words:_List[_Dict], a_s:float, b_s:float)->_List[_Dict]:
    a_ms,b_ms=_sc_s_to_ms(a_s),_sc_s_to_ms(b_s)
    return [w for w in words if w["t"]<b_ms and (w["t"]+w["d"])>a_ms]

def _sc_sentence_pause_metrics(words_subset:_List[_Dict])->_Tuple[float,float,int]:
    if not words_subset: return 0.0,0.0,0
    times=sorted([(w["t"],w["t"]+w["d"],w["w"]) for w in words_subset])
    start_ms,end_ms=times[0][0],times[-1][1]
    dur_s=max(1e-6,(end_ms-start_ms)/1000.0)
    gaps_s=[(times[i][0]-times[i-1][1])/1000.0 for i in range(1,len(times))]
    pause_sum_s=sum(g for g in gaps_s if g>=0.30)
    voiced_s=max(1e-6, dur_s - pause_sum_s)
    wc=sum(1 for _,_,tok in times if any(c.isalnum() for c in tok))
    rate=wc/voiced_s
    dens=min(1.0, pause_sum_s/dur_s)
    return dens, rate, wc

def _sc_load_audio_mono(path:_Path)->_Tuple[_np.ndarray,int]:
    y,sr=_sf.read(str(path), always_2d=False)
    if hasattr(y,"ndim") and y.ndim>1: y=_np.mean(y,axis=1)
    return _np.asarray(y,dtype=_np.float32), int(sr)

def _sc_slice_audio(y:_np.ndarray, sr:int, a_s:float, b_s:float)->_np.ndarray:
    a=max(0,int(round(a_s*sr))); b=max(a,int(round(b_s*sr)))
    return y[a:b]

def _sc_lufs(y:_np.ndarray, sr:int)->float:
    if len(y)<max(sr*0.1,1): return -70.0
    meter=_pyln.Meter(sr)
    try: return float(meter.integrated_loudness(y))
    except Exception: return -70.0

# ---- simple log-mel features (no librosa/numba) ----
def _hz_to_mel(f): return 2595.0*_np.log10(1.0+f/700.0)
def _mel_to_hz(m): return 700.0*(_np.power(10.0,(m/2595.0))-1.0)

def _frame_signal(x:_np.ndarray, frame_len:int, hop_len:int)->_np.ndarray:
    if len(x)<frame_len: x=_np.pad(x,(0,frame_len-len(x)))
    n_frames=1+max(0,(len(x)-frame_len)//hop_len)
    idx=_np.arange(0,n_frames*hop_len,hop_len)[:,None]+_np.arange(frame_len)[None,:]
    return x[idx]*_np.hanning(frame_len)[None,:]

def _stft_mag(frames:_np.ndarray, n_fft:int)->_np.ndarray:
    spec=_np.fft.rfft(frames, n=n_fft, axis=1)
    return _np.abs(spec)

def _mel_filterbank(sr:int, n_fft:int, n_mels:int=40, fmin:float=50.0, fmax:_Optional[float]=None)->_np.ndarray:
    if fmax is None: fmax=sr/2.0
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

def _diarize_kmeans_by_sentence(sent_bounds:_List[_Tuple[float,float]], y:_np.ndarray, sr:int)->_List[_Tuple[float,float,str]]:
    try:
        from sklearn.cluster import KMeans
    except ImportError:
        raise SystemExit("scikit-learn is required for kmeans diarizer. `pip install scikit-learn`")
    embs=[]
    for (s,e) in sent_bounds:
        seg=_sc_slice_audio(y, sr, s, e)
        if len(seg)<int(0.02*sr): seg=_np.pad(seg,(0,int(0.02*sr)-len(seg)))
        embs.append(_logmel_embed(seg, sr, n_mels=40))
    X=_np.vstack(embs) if embs else _np.zeros((1,80), dtype=_np.float32)
    km=KMeans(n_clusters=2, n_init=10, random_state=0)
    labels=km.fit_predict(X)
    return [(s,e, "spkA" if lab==0 else "spkB") for (s,e),lab in zip(sent_bounds, labels)]

def _nearest_pause_edges(a_s:float, b_s:float, words:_List[_Dict], min_pause:float)->_Tuple[float,float]:
    if not words: return a_s,b_s
    times=sorted([(w["t"]/1000.0, (w["t"]+w["d"])/1000.0) for w in words])
    gaps=[(times[i-1][1], times[i][0]) for i in range(1,len(times)) if (times[i][0]-times[i-1][1])>=min_pause]
    left_candidates=[end for end,_ in gaps if end<=a_s]
    right_candidates=[start for _,start in gaps if start>=b_s]
    left=max(left_candidates) if left_candidates else a_s
    right=min(right_candidates) if right_candidates else b_s
    return max(0.0,left), max(right, left+0.05)

def _merge_spans(spans:_List[_Tuple[float,float,str]], gap_thresh:float)->_List[_Tuple[float,float,str]]:
    if not spans: return []
    spans=sorted(spans, key=lambda x:(x[0],x[1]))
    out=[list(spans[0])]
    for s,e,n in spans[1:]:
        ps,pe,pn=out[-1]
        if s-pe<gap_thresh: out[-1][1]=max(pe,e)
        else: out.append([s,e,n])
    return [tuple(x) for x in out]

def _prune_spans(spans:_List[_Tuple[float,float,str]], min_dur:float)->_List[_Tuple[float,float,str]]:
    return [(s,e,n) for s,e,n in spans if (e-s)>=min_dur]

def _smart_cuts_cli():
    ap=_argparse.ArgumentParser(prog="compact.py smart-cuts",
        description="Energy-based cuts with diarization (bundled in compact.py).")
    ap.add_argument("--audio", required=True, help="Path to input audio (wav/mp3).")
    ap.add_argument("--transcript", required=True, help="Transcript JSON with segments+words (ms).")
    ap.add_argument("--llm-json", required=True, help="LLM spans JSON (seconds, with 'note').")
    ap.add_argument("--diarizer", choices=["kmeans","pyannote"], default="kmeans")
    ap.add_argument("--hf-token", default=_os.getenv("HUGGINGFACE_TOKEN"))
    ap.add_argument("--min-pause", type=float, default=0.30)
    ap.add_argument("--merge-gap", type=float, default=0.35)
    ap.add_argument("--energy-margin-db", type=float, default=0.0,
                    help="Sentence must be this much BELOW speaker mean LUFS to count as low energy.")
    ap.add_argument("--allow-no-note", action="store_true",
                    help="Treat empty/missing note as repetition when energy is not low.")
    ap.add_argument("--out", default="removals_energy_aware.json")
    ap.add_argument("-v","--verbose", action="store_true")
    args=ap.parse_args()

    # Load data
    y,sr=_sc_load_audio_mono(_Path(args.audio))
    tr=_sc_load_transcript(_Path(args.transcript))
    llm_spans=_sc_load_llm_spans(_Path(args.llm_json))
    words=tr["words"]

    sent_items = llm_spans if llm_spans else [{"start":_sc_ms_to_s(s["start"]), "end":_sc_ms_to_s(s["end"]), "note":""} for s in tr["segments"]]
    sent_bounds=[(itm["start"], itm["end"]) for itm in sent_items]

    if args.diarizer=="pyannote":
        if not args.hf_token:
            raise SystemExit("pyannote selected but no --hf-token provided")
        from pyannote.audio import Pipeline
        pipeline=Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=args.hf_token)
        diar=pipeline(str(args.audio))
        turns=[]
        for turn,_,spk in diar.itertracks(yield_label=True):
            turns.append((float(turn.start), float(turn.end), str(spk)))
        speakers=sorted({spk for _,_,spk in turns})
        if len(speakers)>2:
            dur_by_sp={sp: sum((e-s) for s,e,spk in turns if spk==sp) for sp in speakers}
            top2=[sp for sp,_ in sorted(dur_by_sp.items(), key=lambda kv: kv[1], reverse=True)[:2]]
            mapping={top2[0]:"spkA", top2[1]:"spkB"}
            turns=[(s,e,mapping[sp]) for s,e,sp in turns if sp in top2]
        else:
            mapping={spk:lab for spk,lab in zip(speakers, ["spkA","spkB"])}
            turns=[(s,e,mapping[sp]) for s,e,sp in turns]
    else:
        turns=_diarize_kmeans_by_sentence(sent_bounds, y, sr)

    if args.verbose:
        total_dur=len(y)/sr
        dur_by_sp={}
        for s,e,sp in turns: dur_by_sp[sp]=dur_by_sp.get(sp,0.0)+(e-s)
        print(f"[INFO] Audio: sr={sr}  duration={total_dur:.2f}s")
        for sp,du in sorted(dur_by_sp.items(), key=lambda kv: kv[0]):
            print(f"[INFO] Diar: {sp} ≈ {du:.2f}s")

    # Per-sentence metrics + speaker
    sentences=[]
    for (s,e),meta in zip(sent_bounds, sent_items):
        wsub=_sc_words_in_range(words, s, e)
        pause_dens, rate, wc = _sc_sentence_pause_metrics(wsub)  # logs only
        lufs=_sc_lufs(_sc_slice_audio(y, sr, s, e), sr)
        spk=_sc_majority_speaker((s,e), turns) or "spkA"
        sentences.append({"start":s, "end":e, "note":meta.get("note",""), "speaker":spk,
                          "lufs":lufs, "rate":rate, "pause_density":pause_dens, "wc":wc, "words":wsub})

    # Speaker mean LUFS (ignore >3s near-empty)
    spk_stats={}
    for spk in {"spkA","spkB"}:
        vals=[s["lufs"] for s in sentences
              if s["speaker"]==spk and not ( (s["end"]-s["start"])>3.0 and s["wc"]<=2 )]
        if not vals:
            vals=[s["lufs"] for s in sentences if s["speaker"]==spk] or [-23.0]
        meanL=float(_np.mean(vals))
        spk_stats[spk]={"meanL":meanL}

    if args.verbose:
        for spk in sorted(spk_stats.keys()):
            print(f"[BASE] {spk}: mean LUFS = {spk_stats[spk]['meanL']:.2f} dB")

    # Decision rule you requested:
    #  • CUT if sentence LUFS < speaker mean (minus optional margin).
    #  • If sentence LUFS >= speaker mean, CUT only if LLM note says repetition (or allow-no-note).
    raw_spans: _List[_Tuple[float,float,str]]=[]
    for s in sentences:
        meanL=spk_stats[s["speaker"]]["meanL"]
        low_energy = s["lufs"] <= (meanL - args.energy_margin_db)
        note_rep   = _sc_is_rep(s["note"]) or (args.allow_no_note and not s["note"])

        if low_energy:
            decision="CUT(low_energy)"
            do_cut=True
        elif s["lufs"] > (meanL - args.energy_margin_db) and note_rep:
            decision="CUT(high_energy+LLM_repetition)"
            do_cut=True
        else:
            decision="KEEP"
            do_cut=False

        if args.verbose:
            print(f"[SENT] {s['start']:.2f}-{s['end']:.2f}s  {s['speaker']:<5} "
                  f"LUFS={s['lufs']:.2f}  mean={meanL:.2f}  note='{s['note']}'  → {decision}")

        if not do_cut: 
            continue

        a,b=s["start"], s["end"]
        if s["words"]:
            pa,pb=_nearest_pause_edges(a,b,s["words"], args.min_pause)
            if (pb-pa)>=0.05: a,b=pa,pb
            else:
                a=min(w["t"] for w in s["words"])/1000.0
                b=max((w["t"]+w["d"]) for w in s["words"])/1000.0
        if b>a:
            raw_spans.append((a,b,decision))

    merged=_merge_spans(raw_spans, args.merge_gap)
    final_spans=_prune_spans(merged, min_dur=0.12)
    out={"removals":[{"start":round(s,3),"end":round(e,3),"note":n} for (s,e,n) in final_spans]}
    print(_json.dumps(out, ensure_ascii=False))

# Dispatch: if first arg is "smart-cuts", run our subcommand; otherwise fall back to compact.py's normal main()
if __name__ == "__main__":
    if len(_sys.argv) > 1 and _sys.argv[1] == "smart-cuts":
        _sys.argv.pop(1)  # remove the subcmd and let argparse parse the rest
        _smart_cuts_cli()
        _sys.exit(0)
    # else: do nothing here — your original compact.py main() will run as usual
