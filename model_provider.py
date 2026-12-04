"""Standalone JSON text/vision adapters for Ollama and compatible Chat APIs."""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def review_inputs(packet, limit):
    """Shortlist real eligible images, retaining the reviewed and refined candidates."""
    ranked = sorted((c for c in packet["candidates"] if c.get("eligible") and c.get("image_path")),
                    key=lambda c: c["metrics"]["score"], reverse=True)
    if not ranked:
        raise ValueError("No eligible image candidates in review packet")
    selected = (packet.get("previous_decision") or {}).get("selected")
    recent = [c for c in reversed(packet["candidates"]) if c["id"].startswith("refined-") and c in ranked]
    shortlist = []
    for candidate in [*recent[:1], *[c for c in ranked if c["id"]==selected], *ranked]:
        if candidate not in shortlist:
            shortlist.append(candidate)
        if len(shortlist)==limit:
            break
    manifest = [{"id": c["id"], "profile": c["profile"],
                 "expanded_modules": c["expanded_modules"], "metrics": c["metrics"]} for c in shortlist]
    images = [base64.b64encode(Path(c["image_path"]).read_bytes()).decode("ascii") for c in shortlist]
    prompt = json.dumps({"instruction":packet["instruction"],
                         "image_order":[c["id"] for c in shortlist], "candidates":manifest,
                         "allowed_refinements":packet["allowed_refinements"],
                         "previous_decision":packet.get("previous_decision"),
                         "spec_sha256":packet.get("spec_sha256"),
                         "composition":packet.get("composition")},ensure_ascii=False)
    return prompt, images, manifest


def make_payload(backend, model, prompt, images=(), manifest=(), *, context=None, max_tokens=None):
    if backend=="ollama":
        message={"role":"user","content":prompt}
        if images:
            message["images"]=list(images)
        options={"temperature":0.0}
        if context is not None:
            options["num_ctx"]=context
        if max_tokens is not None:
            options["num_predict"]=max_tokens
        return {"model":model,"messages":[message],"stream":False,"format":"json","options":options}
    content=prompt
    if images:
        content=[{"type":"text","text":prompt}]
        for candidate,image in zip(manifest,images):
            content.extend([{"type":"text","text":f"Candidate {candidate['id']}"},
                            {"type":"image_url","image_url":{"url":"data:image/png;base64,"+image}}])
    payload={"model":model,"messages":[{"role":"user","content":content}],"stream":False,
             "response_format":{"type":"json_object"}}
    if max_tokens is not None:
        payload["max_tokens"]=max_tokens
    return payload


def request_json(backend, base_url, payload, *, api_key=None, timeout=600):
    endpoint=base_url.rstrip('/')+("/api/chat" if backend=="ollama" else "/chat/completions")
    parts=urlsplit(endpoint)
    if parts.scheme not in {"http","https"} or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("Base URL must be an HTTP(S) server URL without credentials or query parameters")
    headers={"Content-Type":"application/json","Accept":"application/json"}
    if api_key:
        headers["Authorization"]="Bearer "+api_key
    req=Request(endpoint,data=json.dumps(payload,ensure_ascii=False).encode("utf-8"),headers=headers,method="POST")
    try:
        with urlopen(req,timeout=timeout) as response:
            result=json.load(response)
    except HTTPError as exc:
        raise ValueError(f"{backend} API returned HTTP {exc.code}; check server and model availability") from exc
    except URLError as exc:
        raise ValueError(f"Cannot reach {backend} API; check server availability") from exc
    if backend=="ollama":
        if not result.get("done") or result.get("done_reason")=="length":
            raise ValueError("Ollama response incomplete; check context/output limits")
        content=result["message"]["content"]
    else:
        choice=result["choices"][0]
        if choice.get("finish_reason") not in (None,"stop"):
            raise ValueError("Chat response incomplete; check context/output limits")
        content=choice["message"]["content"]
    if not isinstance(content,str) or not content.strip():
        raise ValueError("Provider returned no JSON text")
    parsed=json.loads(content)
    if not isinstance(parsed,dict):
        raise ValueError("Provider must return a JSON object")
    return parsed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("analyze","review"))
    parser.add_argument("--backend",choices=("ollama","openai-chat"),required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--base-url",help="Ollama server root or Chat API base ending in /v1")
    parser.add_argument("--api-key-env",help="Optional environment variable containing a bearer token")
    parser.add_argument("--context",type=int,help="Ollama num_ctx (choose per model/source size)")
    parser.add_argument("--max-tokens",type=int)
    parser.add_argument("--max-candidates",type=int,default=4,help="Image shortlist size (2–8)")
    parser.add_argument("--timeout",type=int,default=600)
    args=parser.parse_args()
    try:
        if not 2<=args.max_candidates<=8 or args.timeout<=0:
            raise ValueError("Invalid candidate count or timeout")
        if (args.context is not None and args.context<=0) or (args.max_tokens is not None and args.max_tokens<=0):
            raise ValueError("Context and output token limits must be positive")
        if args.context is not None and args.backend!="ollama":
            raise ValueError("--context is supported only for Ollama")
        base=args.base_url or ("http://127.0.0.1:11434" if args.backend=="ollama" else None)
        if not base:
            raise ValueError("--base-url is required for openai-chat")
        api_key=os.environ.get(args.api_key_env) if args.api_key_env else None
        if args.api_key_env and not api_key:
            raise ValueError("Requested API key environment variable is unset")
        if args.task=="review":
            prompt,images,manifest=review_inputs(json.load(sys.stdin),args.max_candidates)
        else:
            prompt,images,manifest=sys.stdin.read(),[],[]
        payload=make_payload(args.backend,args.model,prompt,images,manifest,context=args.context,max_tokens=args.max_tokens)
        result=request_json(args.backend,base,payload,api_key=api_key,timeout=args.timeout)
        if images and result.get("selected") not in [item["id"] for item in manifest]:
            raise ValueError("Reviewer selected a candidate whose image was not provided")
        print(json.dumps(result,ensure_ascii=False))
    except (ValueError,KeyError,IndexError,TypeError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
