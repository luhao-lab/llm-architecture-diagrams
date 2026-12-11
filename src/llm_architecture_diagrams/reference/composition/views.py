"""Presentation projections for small primitives, checked against their FX edges."""

from llm_architecture_diagrams.core.semantic_graph import project_graph

PROFILES = {
    "rmsnorm": (
        (
            ("rsqrt", ("square", "mean", "add", "rsqrt"), "Inverse RMS"),
            ("to", ("getattr_1", "mul", "to"), "Normalize and cast"),
        ),
        {
            "x": (.36, .53), "weight": (.83, .24), "float_1": (.27, .30),
            "rsqrt": (.68, .31), "to": (.38, .53), "mul_1": (.38, .53),
            "output_0_mul_1": (.38, .53),
        },
        {"weight": 3},
        {"float_1": "Cast to FP32", "mul_1": "Apply learned gain", "output_0_mul_1": "Normalized output"},
    ),
    "rope_factors": (
        (
            ("cat", ("getitem", "float_1", "mul", "cat"), "Position × inverse frequency"),
            ("to", ("cos", "getattr_1", "to"), "Cosine · cast to input dtype"),
            ("to_1", ("sin", "getattr_2", "to_1"), "Sine · cast to input dtype"),
        ),
        {
            "x": (.85, .24), "position_ids": (.16, .28), "inv_freq": (.49, .32),
            "cat": (.37, .58), "to": (.24, .43), "to_1": (.75, .43),
            "output_0_to": (.24, .40), "output_1_to_1": (.75, .40),
        },
        {"x": 1},
        {"x": "Input dtype", "inv_freq": "Inverse frequencies", "output_0_to": "cos", "output_1_to_1": "sin"},
    ),
    "rope": (
        (
            ("add", ("getattr_1", "getitem", "floordiv", "getitem_1", "neg", "getitem_2", "cat",
                     "unsqueeze", "mul", "unsqueeze_1", "mul_1", "add"), "Rotate Q"),
            ("add_1", ("getattr_2", "getitem_3", "floordiv_1", "getitem_4", "neg_1", "getitem_5", "cat_1",
                       "unsqueeze_2", "mul_2", "unsqueeze_3", "mul_3", "add_1"), "Rotate K"),
        ),
        {
            "q": (.16, .22), "cos": (.39, .17), "sin": (.61, .17), "k": (.84, .22),
            "add": (.24, .38), "add_1": (.76, .38),
            "output_0_add": (.24, .40), "output_1_add_1": (.76, .40),
        },
        {},
        {"output_0_add": "Rotated Q", "output_1_add_1": "Rotated K"},
    ),
}


def primitive_view(level, graph):
    groups, positions, ranks, labels = PROFILES[level]
    projected = project_graph(graph, {
        "groups": [{"id": id, "members": list(members), "label": label, "sub": ""}
                   for id, members, label in groups],
        "node_layout": {id: {"lane": lane, "width": width}
                        for id, (lane, width) in positions.items()},
    })
    for node in projected["nodes"]:
        id = node["id"]
        node["label"] = labels.get(id, node["label"])
        node["rank"] = ranks.get(id, node["rank"])
        if id in ranks:
            node["role"] = "normal"
    for edge in projected["edges"]:
        if level == "rmsnorm" and edge["from"] == "x" and edge["to"] == "to":
            edge.update(route="left", from_port="left", to_port="left", label="dtype")
        if level == "rmsnorm" and edge["from"] == "float_1":
            edge["to_frac"] = .30 if edge["to"] == "to" else .5
        if level == "rmsnorm" and edge["from"] == "rsqrt":
            edge["to_frac"] = .72
        if level == "rope_factors" and edge["from"] == "x":
            edge["to_frac"] = .82
        if level == "rope_factors" and edge["from"] == "cat":
            edge["to_frac"] = .35
        if level == "rope" and edge["to"] in {"add", "add_1"}:
            edge.update(route="direct", to_frac={"q": .18, "k": .8, "cos": .45, "sin": .65}[edge["from"]])
    return projected
