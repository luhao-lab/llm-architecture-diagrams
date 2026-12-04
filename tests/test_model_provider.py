import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from llm_architecture_diagrams.analysis.provider import make_payload, request_json

from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot


class ProviderServer:
    def __init__(self):
        self.requests = []
        self.plan = json.loads((model_directory("gemma2_9b_it")/"analysis.json").read_text())
        state = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                state.requests.append((self.path, payload))
                message = payload["messages"][0]
                if self.path == "/api/chat":
                    if message.get("images"):
                        manifest = json.loads(message["content"])
                        result = {"selected": manifest["image_order"][0], "reason": "Test server verified actual PNG payload"}
                    else:
                        result = state.plan
                    response = {"done": True, "done_reason": "stop", "message": {"role": "assistant", "content": json.dumps(result)}}
                else:
                    manifest = json.loads(message["content"][0]["text"])
                    result = {"selected":manifest["image_order"][0],"reason":"Test server returned review JSON"}
                    response = {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}]}
                raw = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@unittest.skipUnless(importlib.util.find_spec("fitz"), "PyMuPDF is required for visual review")
class ProviderTests(unittest.TestCase):
    def test_standalone_source_to_review_with_ollama_protocol(self):
        with tempfile.TemporaryDirectory() as tmp, ProviderServer() as server:
            dest = Path(tmp)
            provider=[sys.executable,"-m","llm_architecture_diagrams.analysis.provider"]
            options=["--backend","ollama","--model","fixture","--base-url",server.url]
            argv=[sys.executable,"-m","llm_architecture_diagrams.analysis.source","generate",
                  "--config",str(config_path("gemma2_9b_it")),
                  "--source",str(source_snapshot("modeling_gemma2.py")),
                  "--llm-command",json.dumps([*provider,"analyze",*options]),
                  "--bundle",str(dest/"bundle.json"),"--plan",str(dest/"plan.json"),
                  "--spec",str(dest/"spec.json"),"--ir",str(dest/"ir.json"),"--output",str(dest/"model.svg"),"--png",
                  "--review-dir",str(dest/"reviews"),"--require-vision",
                  "--review-command",json.dumps([*provider,"review",*options])]
            subprocess.run(argv,cwd=ROOT,check=True,capture_output=True,text=True,timeout=60)
            self.assertEqual(len(server.requests),2)
            text_path,text_payload=server.requests[0]
            self.assertEqual(text_path,"/api/chat")
            self.assertIn("STATIC INDEX",text_payload["messages"][0]["content"])
            image_path,image_payload=server.requests[1]
            self.assertEqual(image_path,"/api/chat")
            message=image_payload["messages"][0]
            manifest=json.loads(message["content"])
            self.assertEqual(len(manifest["image_order"]),len(message["images"]))
            self.assertGreaterEqual(len(message["images"]),2)
            for image in message["images"]:
                self.assertTrue(base64.b64decode(image).startswith(b"\x89PNG\r\n\x1a\n"))
            report=json.loads((dest/"reviews/review.json").read_text())
            self.assertEqual(report["mode"],"vision-provider")
            self.assertTrue((dest/"ir.json").is_file())
            self.assertTrue((dest/"model.png").is_file())
            self.assertTrue((dest/"model_detailed.png").is_file())
            self.assertTrue(all(count==0 for count in report["remaining_defects"].values()))

    def test_openai_compatible_image_encoding_and_api(self):
        with ProviderServer() as server:
            manifest=[{"id":"candidate"}]
            prompt=json.dumps({"image_order":["candidate"]})
            image=base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
            payload=make_payload("openai-chat","fixture",prompt,[image],manifest,max_tokens=300)
            result=request_json("openai-chat",server.url+"/v1",payload,timeout=5)
            self.assertEqual(result["selected"],"candidate")
            self.assertEqual(server.requests[0][0],"/v1/chat/completions")
            content=server.requests[0][1]["messages"][0]["content"]
            self.assertEqual(content[2]["image_url"]["url"],"data:image/png;base64,"+image)
            self.assertEqual(payload["max_tokens"],300)


if __name__=="__main__":
    unittest.main()
