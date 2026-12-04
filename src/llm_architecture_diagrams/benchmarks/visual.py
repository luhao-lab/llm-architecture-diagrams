"""Evaluate layout quality across a directory of architecture specifications."""
import argparse
import json
from pathlib import Path
import tempfile

from llm_architecture_diagrams.rendering.review import parse_command, review_overview


def benchmark(spec_directory, output, command=None, require_vision=False, review_directory=None):
    output.mkdir(parents=True,exist_ok=True)
    results=[]
    for path in sorted(spec_directory.glob("*.json")):
        spec=json.loads(path.read_text())
        with tempfile.TemporaryDirectory() as scratch:
            directory=review_directory/path.stem if review_directory else Path(scratch)
            review=review_overview(spec,directory,output/(path.stem+".svg"),command=command,
                                   require_vision=require_vision)
        results.append({
            "model":spec["title"],"spec":path.name,"chosen":review["selected"],
            "composition":review["composition"],"mode":review["mode"],"reason":review["reason"],
            "quality_status":review["quality_status"],
            "review_rounds":review["review_rounds"],"reviewer_error":review.get("reviewer_error"),
            "baseline":review["candidates"][0].get("metrics"),
            "selected":review["selected_metrics"],
            "candidates":[{"id":c["id"],"eligible":c["eligible"],"metrics":c.get("metrics"),
                           "rejected_reasons":c["rejected_reasons"]} for c in review["candidates"]],
        })
    report={"models":results,"quality_passed":sum(model["quality_status"]=="passed" for model in results),
            "quality_failed":sum(model["quality_status"]=="failed" for model in results),"scope":"Rendered geometry and raster metrics; model judgments recorded when configured."}
    (output/"benchmark.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--review-dir",type=Path,help="Keep all review packets and candidate images")
    parser.add_argument("--review-command",help="Optional visual reviewer command as JSON argv")
    parser.add_argument("--require-vision",action="store_true")
    args=parser.parse_args()
    command=parse_command(args.review_command) if args.review_command else None
    report=benchmark(args.spec_dir,args.output,command,args.require_vision,args.review_dir)
    print(f"{len(report['models'])} diagrams evaluated; {report['quality_passed']} passed; {report['quality_failed']} failed")
