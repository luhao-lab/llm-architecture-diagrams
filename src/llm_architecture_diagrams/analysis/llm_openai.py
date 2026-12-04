"""Optional OpenAI Responses provider: prompt on stdin, analysis JSON on stdout."""
import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    args = parser.parse_args()
    try:
        from openai import OpenAI
    except ImportError:
        parser.error("Install the optional openai SDK before using this provider")
    response = OpenAI().responses.create(
        model=args.model,input=sys.stdin.read(),
        text={"format":{"type":"json_object"}},
    )
    if response.status != "completed" or not response.output_text:
        parser.error(f"Incomplete analysis response: {response.status}")
    print(json.dumps(json.loads(response.output_text),ensure_ascii=False))


if __name__ == "__main__":
    main()
