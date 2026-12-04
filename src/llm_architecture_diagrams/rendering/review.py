"""Render, audit, and compare alternative overview layouts of a fixed architecture."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess

from llm_architecture_diagrams.core.schema import SpecError, validate_spec
from llm_architecture_diagrams.rendering.figure import available_profiles, composition_kind, module_order, render_figure
from llm_architecture_diagrams.core.semantic_graph import module_graph


def fingerprint(spec):
    encoded = json.dumps(spec, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def segment_inside_length(start, end, box):
    """Length of a segment inside a box, excluding the permitted port margin."""
    x, y, w, h = box
    margin = 3
    lower = (x + margin, y + margin)
    upper = (x + w - margin, y + h - margin)
    lo, hi = 0.0, 1.0
    for a, b, low, high in zip(start, end, lower, upper):
        delta = b - a
        if abs(delta) < 1e-9:
            if not low < a < high:
                return 0.0
            continue
        enter, leave = sorted(((low-a)/delta, (high-a)/delta))
        lo, hi = max(lo, enter), min(hi, leave)
        if hi <= lo:
            return 0.0
    return math.dist(start, end) * max(0, hi-lo)


def wire_intrusions(geometry):
    issues = []
    for wire in geometry["wires"]:
        segments = list(zip(wire["points"], wire["points"][1:]))
        for node in geometry["nodes"]:
            if node["panel"] != wire["panel"]:
                continue
            if any(segment_inside_length(a, b, node["box"]) > 3 for a, b in segments):
                issues.append({"panel": node["panel"], "node": node["label"]})
    return issues


def shared_rail_length(left, right):
    """Accumulate collinear overlaps between two orthogonal edge paths."""
    total = 0.0
    for a,b in zip(left,left[1:]):
        for c,d in zip(right,right[1:]):
            for axis in (0,1):
                perpendicular = 1-axis
                if (abs(a[perpendicular]-b[perpendicular]) > .1
                        or abs(c[perpendicular]-d[perpendicular]) > .1
                        or abs(a[perpendicular]-c[perpendicular]) > .1):
                    continue
                lo = max(min(a[axis],b[axis]),min(c[axis],d[axis]))
                hi = min(max(a[axis],b[axis]),max(c[axis],d[axis]))
                total += max(0,hi-lo)
    return total


def ambiguous_rails(geometry):
    issues = []
    for left,right in itertools.combinations(geometry["edges"],2):
        if left["panel"] != right["panel"]:
            continue
        # Fan-out and fan-in may deliberately use a common bus.
        if left["from"] == right["from"] or left["to"] == right["to"]:
            continue
        length = shared_rail_length(left["points"],right["points"])
        if length > 5:
            issues.append({
                "panel":left["panel"],
                "edges":[[left["from"],left["to"]],[right["from"],right["to"]]],
                "shared_length":round(length,1),
            })
    return issues


def raster_composition(page, geometry):
    """Measure visible dark ink and long blank horizontal bands in the raster."""
    import fitz

    scale=.5
    pix=page.get_pixmap(matrix=fitz.Matrix(scale,scale),colorspace=fitz.csGRAY,alpha=False)
    pixels=pix.samples

    def row_density(box):
        x,y,w,h=box
        left,top=max(0,round(x*scale)),max(0,round(y*scale))
        right,bottom=min(pix.width,round((x+w)*scale)),min(pix.height,round((y+h)*scale))
        width=right-left
        rows=[]
        if width<=0:
            return rows
        for row in range(top,bottom):
            line=pixels[row*pix.stride+left:row*pix.stride+right]
            rows.append(sum(value<170 for value in line)/width)
        return rows

    body=row_density(geometry["body_box"])
    module=geometry.get("module_box")
    if not module:
        return {"body_dark_pixel_fraction":round(sum(body)/max(1,len(body)),4),
                "module_active_row_fraction":None,"module_largest_blank_band":0.0}
    columns=geometry.get("module_column_boxes") or [module]
    activity=[]
    blank_bands=[]
    for x,y,w,h in columns:
        rows=row_density((x+12,y,w-24,h))
        active=[density>=.025 for density in rows]
        longest=max((len(list(run)) for occupied,run in itertools.groupby(active) if not occupied),default=0)
        activity.append(sum(active)/max(1,len(active)))
        blank_bands.append(longest/max(1,len(active)))
    return {"body_dark_pixel_fraction":round(sum(body)/max(1,len(body)),4),
            "module_active_row_fraction":round(sum(activity)/len(activity),4),
            "module_largest_blank_band":round(max(blank_bands),4)}


def inspect_rendered_text(page):
    """Return rendered spans, clipping and collisions for any SVG view."""
    import fitz

    spans = [
        span for block in page.get_text("dict", clip=fitz.INFINITE_RECT())["blocks"]
        if "lines" in block for line in block["lines"] for span in line["spans"]
        if span["text"].strip()
    ]
    ink_boxes = []
    clipped = []
    for span in spans:
        size = span["size"]
        baseline = span["origin"][1]
        # Full font bboxes contain generous ascender/descender whitespace.
        # Approximate the visible ink for collision detection instead.
        box = fitz.Rect(span["bbox"][0], baseline-.76*size,
                        span["bbox"][2], baseline+.18*size)
        ink_boxes.append((box, span["text"]))
        if box.x0 < -1 or box.y0 < -1 or box.x1 > page.rect.width+1 or box.y1 > page.rect.height+1:
            clipped.append(span["text"])
    collisions = []
    for (a, left), (b, right) in itertools.combinations(ink_boxes, 2):
        overlap = a & b
        area = max(0, overlap.width) * max(0, overlap.height)
        if (overlap.width > 2 and overlap.height > 1.5
                and area > .18 * min(a.width*a.height, b.width*b.height)):
            collisions.append([left, right])
    return spans,clipped,collisions


def review_metrics(page, geometry):
    """Use rendered text spans and actual geometry for reproducible diagnostics."""
    import fitz

    spans, clipped, collisions = inspect_rendered_text(page)
    font_sizes=[]
    core_font_sizes=[]
    body_bottom=geometry["body_box"][1]+geometry["body_box"][3]
    for span in spans:
        normalized=[span["size"]*1200/page.rect.width]*len(span["text"])
        font_sizes.extend(normalized)
        if span["origin"][1]<=body_bottom:
            core_font_sizes.extend(normalized)
    intrusions = wire_intrusions(geometry)
    rails = ambiguous_rails(geometry)
    font_sizes.sort()
    tiny_fraction = (sum(s < 8.5 for s in font_sizes) / len(font_sizes)
                     if font_sizes else 1)
    p10 = font_sizes[int(.1*(len(font_sizes)-1))] if font_sizes else 0
    core_font_sizes.sort()
    core_p10=core_font_sizes[int(.1*(len(core_font_sizes)-1))] if core_font_sizes else 0
    core_tiny=(sum(s<8.5 for s in core_font_sizes)/len(core_font_sizes) if core_font_sizes else 1)
    main_height = geometry["main_height"]
    module_height = geometry["module_height"]
    balance = min(main_height,module_height)/max(main_height,module_height) if module_height else 1
    panel_area = (main_height * geometry["main_width"]
                  + geometry.get("module_panel_area",module_height * geometry["module_width"]))
    available = geometry["body_height"] * (geometry["main_width"]+geometry["module_width"])
    coverage = panel_area / available
    aspect = page.rect.width/page.rect.height
    # Compare actual drawn nodes, excluding empty panel frames. A large frame
    # alone must not make a tiny backbone pass the visual review.
    main_nodes = [node["box"] for node in geometry["nodes"] if node["panel"] == "main"]
    module_nodes = [node["box"] for node in geometry["nodes"] if node["panel"] != "main"]
    main_node_area = sum(w*h for _,_,w,h in main_nodes)
    all_node_area = main_node_area + sum(w*h for _,_,w,h in module_nodes)
    main_share = main_node_area / max(1,all_node_area)
    inset=geometry.get("inset_module")
    reading_share=main_share
    main_span = ((max(y+h for _,y,_,h in main_nodes)-min(y for _,y,_,_ in main_nodes))
                 / geometry.get("backbone_height",main_height) if main_nodes else 0)
    main_width_share = geometry["main_width"] / max(1,geometry["main_width"]+geometry["module_width"])
    # Node area share alone rewards tall frames. Measure how much of the
    # vertical backbone actually contains operations, and its stretch factor.
    intervals=sorted((y,y+h) for _,y,_,h in main_nodes)
    occupied=0.0
    end=-math.inf
    for lo,hi in intervals:
        occupied+=max(0,hi-max(lo,end))
        end=max(end,hi)
    main_coverage=occupied/max(1,main_height)
    stretch=main_height/max(1,geometry.get("natural_backbone_height",main_height))
    column_count=geometry.get("module_columns",1)
    width_target=.48 if column_count<=1 else .40
    reading_target=.40 if column_count<=1 else .96/(column_count+1)
    raster = raster_composition(page,geometry)
    defects = {
        "text_outside_canvas": len(clipped),
        "text_collisions": len(collisions),
        "wire_node_intrusions": len(intrusions),
        "ambiguous_shared_rails": len(rails),
    }
    score = (100 - 45*defects["text_outside_canvas"] - 20*defects["text_collisions"]
             - 12*(defects["wire_node_intrusions"]+defects["ambiguous_shared_rails"]) - 18*(1-coverage)
             - 5*(1-balance) - 26*core_tiny
             - 4*max(0, 10-core_p10) - 6*abs(math.log(aspect/1.2))
             - 38*max(0,.43-main_coverage)-28*max(0,stretch-1.40)
             - 6*raster["module_largest_blank_band"]
             - (18*max(0,.72-main_span)+24*max(0,reading_target-reading_share)+64*max(0,width_target-main_width_share) if module_nodes else 0))
    return {
        "score": round(score, 3),
        "width": page.rect.width, "height": page.rect.height,
        "aspect_ratio": round(aspect, 3),
        "column_balance": round(balance, 3),
        "main_content_span_ratio": round(main_span,3),
        "main_node_area_share": round(main_share,3),
        "reading_column_node_area_share": round(reading_share,3),
        "backbone_height": geometry.get("backbone_height",main_height),
        "backbone_node_height_coverage":round(main_coverage,3),
        "backbone_stretch":round(stretch,3),
        "backbone_full_height_ratio":round(main_height/geometry["body_height"],3),
        "module_columns":column_count,
        "inset_module": inset,
        "main_width_share": round(main_width_share,3),
        "panel_coverage": round(coverage, 3),
        "composition": geometry["composition"],
        **raster,
        "font_p10_at_1200": round(p10, 2),
        "tiny_text_fraction": round(tiny_fraction, 4),
        "core_font_p10_at_1200":round(core_p10,2),
        "core_tiny_text_fraction":round(core_tiny,4),
        "defects": defects,
        "outside_text": clipped,
        "overlapping_text": collisions,
        "crossed_nodes": intrusions,
        "shared_rails": rails,
    }


def render_candidate(spec, directory, candidate_id, profile, expanded_modules):
    import fitz

    geometry = {}
    svg = render_figure(spec, profile=profile, expanded_modules=expanded_modules, audit=geometry)
    path = directory / (candidate_id + ".svg")
    path.write_text(svg, encoding="utf-8")
    image_path = path.with_suffix(".png")
    with fitz.open("svg", svg.encode("utf-8")) as doc:
        metrics = review_metrics(doc[0], geometry)
        doc[0].get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False).save(image_path)
    return {
        "id": candidate_id, "profile": profile,
        "expanded_modules": list(expanded_modules),
        "svg_file": path.name, "image_file": image_path.name,
        "svg_path": str(path.resolve()), "image_path": str(image_path.resolve()),
        "metrics": metrics,
    }


def compare_to_baseline(candidate, baseline):
    reasons = []
    metrics, original = candidate["metrics"], baseline["metrics"]
    for name,count in metrics["defects"].items():
        if count:
            reasons.append(f"{name}: {count} violates the zero-defect gate")
    if (not any(original["defects"].values())
            and metrics.get("core_tiny_text_fraction",metrics["tiny_text_fraction"]) >
                original.get("core_tiny_text_fraction",original["tiny_text_fraction"]) + .05):
        reasons.append("Too much small text compared with baseline")
    candidate["eligible"] = not reasons
    candidate["rejected_reasons"] = reasons


def best_candidate(candidates):
    # A dirty render is useful for diagnosis, but never an accepted result.
    rendered = [candidate for candidate in candidates if "metrics" in candidate]
    if not rendered:
        raise SpecError("Every presentation candidate failed to render")
    eligible = [candidate for candidate in rendered if candidate["eligible"]]
    return max(eligible or rendered, key=lambda candidate: candidate["metrics"]["score"])


def geometry_reason(candidate):
    if candidate["eligible"]:
        return "Highest eligible geometry score"
    return "No candidate passed the absolute geometry gate; diagnostic only"

def decision_candidate(decision, candidates):
    if not isinstance(decision, dict) or not isinstance(decision.get("reason"), str) or not decision["reason"].strip():
        raise SpecError("A reviewer decision needs a selected candidate and a reason")
    selected = next((candidate for candidate in candidates if candidate["id"] == decision.get("selected")), None)
    if selected is None:
        raise SpecError("Reviewer selected an unknown candidate")
    if not selected["eligible"]:
        raise SpecError("Reviewer selected a candidate that failed the layout comparison")
    return selected


def reviewer_packet(candidates, expandable, previous, profiles, spec_sha256, composition):
    return {
        "spec_sha256": spec_sha256,
        "composition": composition,
        "instruction": (
            "Review the actual attached architecture figures as a technical illustrator. "
            "All candidates share the same source-backed architecture. Select the most "
            "readable eligible candidate. Pay attention to main dataflow, module priorities, "
            "residual and branching wires, label clarity, whitespace, and visual balance. "
            "Do not award additional detail just because it fills space. Do not change "
            "labels, meanings, dimensions, edges or source facts. Return a JSON object "
            "with selected (candidate ID), reason (specific visual rationale), findings "
            "(optional short observations), and optionally refinement (profile and "
            "expanded_modules drawn from the allowed values)."
        ),
        "candidates": candidates,
        "allowed_refinements": {"profiles": profiles, "expanded_modules": expandable},
        "previous_decision": previous,
    }


def parse_command(raw):
    argv = json.loads(raw)
    if not isinstance(argv, list) or not argv or not all(isinstance(arg,str) for arg in argv):
        raise SpecError("review-command must be a JSON array of strings")
    return argv


def invoke_reviewer(command, packet):
    result = subprocess.run(command, input=json.dumps(packet,ensure_ascii=False),
                            text=True, stdout=subprocess.PIPE, check=True, timeout=900)
    return json.loads(result.stdout)


def review_overview(spec, directory, output, *, png=True, command=None, decision=None, max_refinements=1, require_vision=False,
                    require_quality=False):
    """Keep the semantic spec fixed; search and evaluate only presentation choices."""
    import fitz

    validate_spec(spec)
    if command is not None and decision is not None:
        raise SpecError("Choose a reviewer command or a saved reviewer decision")
    if require_vision and command is None:
        raise SpecError("--require-vision requires a reviewer command")
    if not 0 <= max_refinements <= 2:
        raise SpecError("max-refinements must be between zero and two")
    original = fingerprint(spec)
    directory.mkdir(parents=True, exist_ok=True)
    modules = module_order(spec)
    profiles = available_profiles(spec,modules)
    composition = composition_kind(spec,modules)
    priorities = spec.get("analysis",{}).get("module_selection",{})
    # Only expand details already designated important by source analysis.
    # Otherwise an empty column could perversely reward extra routine operators.
    expandable = [m["id"] for m in modules
                  if priorities.get(m["id"],{}).get("score",0)>=4
                  and len(module_graph(m,m.get("overview_level",2))["nodes"])<len(m["graph"]["nodes"])]
    candidates = []

    def add_candidate(candidate_id, profile, expanded):
        if profile not in profiles or not set(expanded) <= set(expandable):
            raise SpecError("Unrecognized or unsupported presentation change")
        try:
            candidate = render_candidate(spec, directory, candidate_id, profile, expanded)
        except (SpecError,ValueError) as exc:
            candidates.append({
                "id":candidate_id,"profile":profile,"expanded_modules":list(expanded),
                "eligible":False,"rejected_reasons":[str(exc)],
            })
            return
        # Compare text density with a candidate of the same composition. A
        # narrow, very tall one-column canvas is not a useful comparator for a
        # three-column view scaled into the same reading space.
        baseline=next((rendered for rendered in candidates if "metrics" in rendered
                       and rendered["metrics"]["module_columns"]==candidate["metrics"]["module_columns"]),candidate)
        compare_to_baseline(candidate, baseline)
        candidates.append(candidate)

    for profile in profiles:
        add_candidate(profile, profile, [])
    if len(modules) == 1 and expandable:
        add_candidate("focus", "balanced", expandable)
    selected = best_candidate(candidates)
    mode = "geometry"
    rounds = []
    reason = geometry_reason(selected)
    failure = None
    pending_refinement = False

    def snapshot(previous):
        packet = reviewer_packet(candidates, expandable, previous, profiles, original, composition)
        (directory/"review_packet.json").write_text(json.dumps(packet,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        return packet

    def refine(response, iteration):
        refinement = response.get("refinement")
        if refinement is None or iteration == max_refinements:
            return False
        if not isinstance(refinement,dict) or set(refinement) != {"profile","expanded_modules"}:
            raise SpecError("Invalid visual refinement")
        profile,expanded = refinement["profile"],refinement["expanded_modules"]
        if not isinstance(expanded,list) or not all(isinstance(item,str) for item in expanded):
            raise SpecError("expanded_modules must be module IDs")
        if profile not in profiles or not set(expanded) <= set(expandable):
            raise SpecError("Refinement is outside the allowed presentation choices")
        if any(c["profile"]==profile and set(c["expanded_modules"])==set(expanded) for c in candidates):
            return False
        add_candidate(f"refined-{iteration+1}", profile, expanded)
        return True

    packet=snapshot(None)
    if decision is not None:
        decisions=decision if isinstance(decision,list) else [decision]
        if not decisions or len(decisions)>max_refinements+1:
            raise SpecError("Saved decisions exceed the configured review rounds")
        for iteration,response in enumerate(decisions):
            selected=decision_candidate(response,candidates)
            if response.get("spec_sha256",original)!=original:
                raise SpecError("Saved decision refers to a different architecture")
            mode,reason="reviewed",response["reason"]
            rounds.append(response)
            pending_refinement=refine(response,iteration)
            packet=snapshot(response)
            if not pending_refinement and iteration<len(decisions)-1:
                raise SpecError("A later saved decision must follow a new refinement")
    elif command is not None:
        try:
            for iteration in range(max_refinements+1):
                response = invoke_reviewer(command, packet)
                selected = decision_candidate(response, candidates)
                mode, reason = "vision-provider", response["reason"]
                rounds.append(response)
                pending_refinement=refine(response,iteration)
                packet=snapshot(response)
                if not pending_refinement:
                    break
        except (SpecError, ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
            selected = best_candidate(candidates)
            mode, reason = "geometry-fallback", geometry_reason(selected)+" after reviewer failure"
            failure = str(exc)
            pending_refinement=False
    if original != fingerprint(spec):
        raise SpecError("Visual review changed the semantic specification")
    output.parent.mkdir(parents=True, exist_ok=True)
    svg = Path(selected["svg_path"]).read_bytes()
    output.write_bytes(svg)
    if png:
        with fitz.open("svg",svg) as doc:
            doc[0].get_pixmap(matrix=fitz.Matrix(1.8,1.8),alpha=False).save(output.with_suffix(".png"))
    result = {
        "review_version": 2,
        "spec_sha256": original,
        "composition": composition,
        "mode": mode, "selected": selected["id"], "reason": reason,
        "quality_status": "passed" if selected["eligible"] else "failed",
        "output": str(output.resolve()),
        "selected_metrics": selected["metrics"],
        "remaining_defects": selected["metrics"]["defects"],
        "candidates": candidates,
        "review_rounds": rounds,
        "pending_refinement": pending_refinement,
    }
    if failure:
        result["reviewer_error"] = failure
    (directory/"review.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if failure and require_vision:
        raise SpecError("Required visual reviewer failed; geometry fallback and diagnostics were saved")
    if require_quality and not selected["eligible"]:
        raise SpecError("No candidate passed the absolute geometry gate; diagnostic image and report were saved")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--review-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    reviewers = parser.add_mutually_exclusive_group()
    reviewers.add_argument("--review-command", help="JSON argv; review packet in, JSON decision out")
    reviewers.add_argument("--decision", type=Path, help="A previously recorded visual review decision")
    parser.add_argument("--max-refinements", type=int, default=1)
    parser.add_argument("--require-vision", action="store_true", help="Fail if the specified visual reviewer fails")
    parser.add_argument("--require-quality", action="store_true", help="Fail if no zero-defect layout is found; retain diagnostics")
    args = parser.parse_args()
    try:
        spec = json.loads(args.spec.read_text())
        command = parse_command(args.review_command) if args.review_command else None
        decision = json.loads(args.decision.read_text()) if args.decision else None
        result = review_overview(spec, args.review_dir, args.output, command=command,
                                 decision=decision, max_refinements=args.max_refinements,require_vision=args.require_vision,
                                 require_quality=args.require_quality)
        print(f"{result['selected']} ({result['mode']}; quality {result['quality_status']}): {args.output}")
    except (SpecError, ValueError, TypeError, OSError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
