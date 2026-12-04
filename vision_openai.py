"""Optional vision reviewer: send actual candidate PNGs through the Responses API."""
import argparse
import base64
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    try:
        from openai import OpenAI
    except ImportError:
        parser.error("Install the optional openai SDK before using this provider")
    packet = json.load(sys.stdin)
    content = [{"type":"input_text","text":json.dumps({
        "instruction":packet["instruction"],
        "allowed_refinements":packet["allowed_refinements"],
        "previous_decision":packet["previous_decision"],
    },ensure_ascii=False)}]
    for candidate in packet["candidates"]:
        metadata = {key:value for key,value in candidate.items() if key not in ("image_path","svg_path")}
        content.append({"type":"input_text","text":json.dumps(metadata,ensure_ascii=False)})
        if candidate.get("image_path"):
            png = Path(candidate["image_path"]).read_bytes()
            data = base64.b64encode(png).decode("ascii")
            content.append({"type":"input_image","image_url":"data:image/png;base64,"+data,"detail":"high"})
    response = OpenAI().responses.create(
        model=args.model,
        input=[{"role":"user","content":content}],
        text={"format":{"type":"json_object"}},
    )
    if response.status != "completed" or not response.output_text:
        parser.error(f"Incomplete review response: {response.status}")
    print(json.dumps(json.loads(response.output_text),ensure_ascii=False))


if __name__ == "__main__":
    main()
