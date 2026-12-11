#!/usr/bin/env python3
"""Derive operation counts and MACs for ESP-DL models from their .info files.

The .info file is written by esp-ppq's EspdlExporter via helper.printable_graph
(esp_ppq/parser/espdl/helper.py). Node lines have the form

    %out1, %out2 = OpType[attr = value, ...](%input1, %input2)

while tensor shapes appear only in the graph header (%name[TYPE, d1xd2x...])
and the initializer sections (%name, shape: [...]). The parser therefore
collects variable shapes first, then walks the nodes in order and propagates
spatial shapes (NHWC) to compute MACs for Conv, pooling and Gemm/MatMul.
Nodes repeated across graph specializations are counted once (by output name).

Usage:
    # validate parsing on a single file
    python espdl_info_stats.py path/to/model.info --inspect

    # batch: scan a directory tree, write one CSV row per model
    python espdl_info_stats.py /path/to/models --output ops_results.csv

    # integrate with the existing bash flow
    python espdl_info_stats.py "${2}/espdl/model${idx}_${seed}.info" \
        --output results/ops_results.csv --idx "$idx" --seed "$seed" --dataset imagenet --append
"""

import argparse
import csv
import os
import re
import sys
from collections import Counter

VALUE_INFO_RE = re.compile(r"^%(\S+)\[([A-Za-z0-9_]+),\s*([\dx?]+|scalar)\]")
SHAPE_LINE_RE = re.compile(r"^%(\S+),\s*shape:\s*\[([0-9,\s]*)\]")
NODE_RE = re.compile(
    r"^(?P<outs>%\S+(?:\s*,\s*%\S+)*)\s*=\s*"
    r"(?P<op>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?:\[(?P<attrs>.*)\]\s*)?\((?P<inputs>.*)\)\s*$"
)

PASSTHROUGH_OPS = {
    "Add", "Sub", "Mul", "Div", "Relu", "PRelu", "LeakyRelu", "Sigmoid", "Tanh",
    "Softmax", "LogSoftmax", "Clip", "Abs", "Exp", "Log", "Sqrt", "Neg", "Floor",
    "Ceil", "Round", "Min", "Max", "Identity", "Dropout", "Where", "Equal",
    "Greater", "Less", "And", "Or", "Not", "Sign", "Erf", "HardSigmoid",
    "QuantizeLinear", "DequantizeLinear", "LUT", "BatchNormalization", "RequantizeLinear"
}


def split_top_level(s, sep=","):
    parts, depth, cur, quote = [], 0, [], None
    for ch in s:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            cur.append(ch)
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_attrs(attr_str):
    attrs = {}
    if not attr_str:
        return attrs
    for part in split_top_level(attr_str):
        if "=" not in part:
            continue
        key, _, raw = part.partition("=")
        key = key.strip()
        raw = raw.strip()
        if raw.startswith("[") and raw.endswith("]"):
            vals = [v.strip() for v in raw[1:-1].split(",") if v.strip()]
            parsed = []
            for v in vals:
                try:
                    parsed.append(int(v))
                except ValueError:
                    try:
                        parsed.append(float(v))
                    except ValueError:
                        parsed.append(v)
            attrs[key] = parsed
            continue
        if (raw.startswith("'") and raw.endswith("'")) or (
            raw.startswith("b'") and raw.endswith("'")
        ):
            attrs[key] = raw.strip("b").strip("'\"")
            continue
        try:
            attrs[key] = int(raw)
        except ValueError:
            try:
                attrs[key] = float(raw)
            except ValueError:
                attrs[key] = raw
    return attrs


def parse_dims(dims_str):
    if dims_str == "scalar":
        return []
    dims = []
    for d in dims_str.split("x"):
        if d == "?" or d == "":
            return None
        dims.append(int(d))
    return dims


def attr_list(attrs, key, default=None):
    v = attrs.get(key, default)
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return [v]
    return list(v)


def conv_out_and_macs(in_shape, w_shape, attrs):
    if not in_shape or len(in_shape) != 4:
        return None, None
    _, h, w, cin = in_shape
    kernel = attr_list(attrs, "kernel_shape", [1, 1])
    strides = attr_list(attrs, "strides", [1, 1])
    pads = attr_list(attrs, "pads", [0, 0, 0, 0])
    dilations = attr_list(attrs, "dilations", [1, 1])
    group = attrs.get("group", 1)
    kh, kw = kernel[0], kernel[1] if len(kernel) > 1 else kernel[0]
    sh = strides[0]
    sw = strides[1] if len(strides) > 1 else strides[0]
    dh = dilations[0]
    dw = dilations[1] if len(dilations) > 1 else dilations[0]
    pt, pl = pads[0], pads[1]
    pb = pads[2] if len(pads) > 2 else pads[0]
    pr = pads[3] if len(pads) > 3 else pads[1]
    oh = (h + pt + pb - dh * (kh - 1) - 1) // sh + 1
    ow = (w + pl + pr - dw * (kw - 1) - 1) // sw + 1
    if oh < 1 or ow < 1 or not w_shape or len(w_shape) != 4:
        return None, None
    macs = oh * ow * w_shape[0] * w_shape[1] * w_shape[2] * w_shape[3] // max(group, 1)
    cout = w_shape[3] if w_shape[2] == cin else w_shape[0]
    return [1, oh, ow, cout], macs


def pool_out_and_macs(in_shape, attrs, op):
    if not in_shape or len(in_shape) != 4:
        return None, None
    _, h, w, c = in_shape
    kernel = attr_list(attrs, "kernel_shape", [1, 1])
    strides = attr_list(attrs, "strides", [1, 1])
    pads = attr_list(attrs, "pads", [0, 0, 0, 0])
    kh, kw = kernel[0], kernel[1] if len(kernel) > 1 else kernel[0]
    sh = strides[0]
    sw = strides[1] if len(strides) > 1 else strides[0]
    pt, pl = pads[0], pads[1]
    pb = pads[2] if len(pads) > 2 else pads[0]
    pr = pads[3] if len(pads) > 3 else pads[1]
    if attrs.get("ceil_mode", 0):
        oh = -(-(h + pt + pb - kh) // sh) + 1
        ow = -(-(w + pl + pr - kw) // sw) + 1
    else:
        oh = (h + pt + pb - kh) // sh + 1
        ow = (w + pl + pr - kw) // sw + 1
    if oh < 1 or ow < 1:
        return None, None
    macs = oh * ow * c * kh * kw
    return [1, oh, ow, c], macs


def gemm_out_and_macs(in_shapes):
    if len(in_shapes) < 2:
        return None, None
    a, b = in_shapes[0], in_shapes[1]
    if not a or not b:
        return None, None
    b2 = [d for d in b if d != 1] or list(b)
    if len(b2) != 2:
        return None, None
    k, n = b2
    m = prod(a[:-1]) if len(a) >= 2 else prod(a)
    return [m, n], m * k * n


def prod(xs):
    out = 1
    for x in xs:
        out *= x
    return out


def infer_node(op, attrs, in_shapes):
    """Return (output_shape, macs) for a node; shape None when unknown."""
    if op in ("Conv", "Convolution", "ConvTranspose"):
        return conv_out_and_macs(in_shapes[0] if in_shapes else None,
                                 in_shapes[1] if len(in_shapes) > 1 else None, attrs)
    if op in ("AveragePool", "MaxPool"):
        return pool_out_and_macs(in_shapes[0] if in_shapes else None, attrs, op)
    if op == "GlobalAveragePool" or op == "GlobalMaxPool":
        s = in_shapes[0] if in_shapes else None
        if s and len(s) == 4:
            return [1, 1, 1, s[3]], prod(s[1:3]) * s[3]
        return None, None
    if op in ("Gemm", "MatMul"):
        return gemm_out_and_macs(in_shapes)
    if op == "Flatten":
        s = in_shapes[0] if in_shapes else None
        if s:
            return [s[0], prod(s[1:])], None
        return None, None
    if op == "Reshape":
        if len(in_shapes) >= 2 and in_shapes[1]:
            return list(in_shapes[1]), None
        return None, None
    if op == "Transpose":
        s = in_shapes[0] if in_shapes else None
        perm = attr_list(attrs, "perm")
        if s and perm and len(perm) == len(s):
            return [s[i] for i in perm], None
        return None, None
    if op == "Concat":
        s = in_shapes[0] if in_shapes else None
        return list(s) if s else None, None
    if op in PASSTHROUGH_OPS:
        s = in_shapes[0] if in_shapes else None
        return list(s) if s else None, None
    return None, None


def parse_info_file(path):
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()
    macsunknown = 0
    var_shapes = {}
    for line in lines:
        line = line.strip()
        m = VALUE_INFO_RE.match(line)
        if m and m.group(2) not in ("UNDEFINED",):
            dims = parse_dims(m.group(3))
            var_shapes.setdefault(m.group(1), dims)
            continue
        m = SHAPE_LINE_RE.match(line)
        if m:
            dims = [int(x) for x in m.group(2).replace(" ", "").split(",") if x]
            var_shapes.setdefault(m.group(1), dims)

    op_counts = Counter()
    total_macs = 0
    macs_known = True
    layers = []
    seen_outputs = set()
    graph_sections = 0

    for line in lines:
        line = line.strip()
        if line.startswith("graph "):
            graph_sections += 1
        m = NODE_RE.match(line)
        if not m:
            continue
        outs = [o.strip() for o in split_top_level(m.group("outs"))]
        key = tuple(outs)
        if key in seen_outputs:
            continue
        seen_outputs.add(key)
        op = m.group("op")
        attrs = parse_attrs(m.group("attrs"))
        in_names = [i.strip() for i in split_top_level(m.group("inputs")) if i.strip()]
        in_shapes = [var_shapes.get(n.lstrip("%")) for n in in_names]
        out_shape, macs = infer_node(op, attrs, in_shapes)
        if out_shape is None:
            macsunknown = macsunknown + 1
            print(f"op: {op}")
            print(f"attrs: {attrs}")
            print(f"in_shape: {in_shapes}")
            macs_known = False
        for o in outs:
            var_shapes[o.lstrip("%")] = out_shape
        op_counts[op] += 1
        if macs:
            total_macs += macs
        layers.append((outs[0], op, in_shapes, out_shape, macs))
    print(f"Macs unknown: {macsunknown}")
    return op_counts, total_macs, macs_known, layers, graph_sections


def infer_idx_seed(path):
    m = re.search(r"model(\d+)_(\d+)", os.path.basename(path))
    if m:
        return m.group(1), m.group(2)
    return "", ""


CSV_FIELDS = [
    "file", "idx", "seed", "dataset", "total_ops", "macs", "macs_complete",
    "graph_sections",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="a .info file or a directory to scan recursively")
    ap.add_argument("--output", default="ops_results.csv", help="CSV output path")
    ap.add_argument("--inspect", action="store_true", help="print parse details for one file and exit")
    ap.add_argument("--idx", default=None)
    ap.add_argument("--seed", default=None)
    ap.add_argument("--dataset", default="")
    ap.add_argument("--append", action="store_true", help="append to CSV instead of overwriting")
    args = ap.parse_args()

    if args.inspect:
        op_counts, total_macs, macs_known, layers, graph_sections = parse_info_file(args.path)
        print(f"file: {args.path}")
        print(f"graph sections (specializations): {graph_sections}")
        print(f"layers parsed: {len(layers)}")
        print(f"op counts: {dict(op_counts)}")
        print(f"total ops: {sum(op_counts.values())}")
        print(f"total MACs: {total_macs} ({total_macs / 1e6:.2f} MMACs)")
        print(f"shapes complete: {macs_known}")
        print("\nper-layer detail:")
        for name, op, in_shapes, out_shape, macs in layers:
            print(f"  {name:50s} {op:14s} in={in_shapes} out={out_shape} macs={macs}")
        return

    if os.path.isdir(args.path):
        files = []
        for root, _dirs, names in os.walk(args.path):
            files.extend(os.path.join(root, n) for n in names if n.endswith(".info"))
        files.sort()
        if not files:
            sys.exit(f"no .info files found under {args.path}")
    else:
        files = [args.path]

    parsed = []
    op_columns = set()
    for path in files:
        idx, seed = infer_idx_seed(path)
        idx = args.idx if args.idx is not None else idx
        seed = args.seed if args.seed is not None else seed
        op_counts, total_macs, macs_known, _, graph_sections = parse_info_file(path)
        parsed.append((path, idx, seed, op_counts, total_macs, macs_known, graph_sections))
        op_columns.update(f"n_{op}" for op in op_counts)

    fieldnames = CSV_FIELDS + sorted(op_columns)

    rows = []
    for path, idx, seed, op_counts, total_macs, macs_known, graph_sections in parsed:
        row = {
            "file": path,
            "idx": idx,
            "seed": seed,
            "dataset": args.dataset,
            "total_ops": sum(op_counts.values()),
            "macs": total_macs,
            "macs_complete": macs_known,
            "graph_sections": graph_sections,
        }
        row.update({f"n_{op}": c for op, c in op_counts.items()})
        rows.append(row)

    if args.append and os.path.exists(args.output):
        with open(args.output, newline="") as f:
            reader = csv.DictReader(f)
            old_rows = list(reader)
            old_fields = reader.fieldnames or []
        fieldnames = old_fields + [c for c in fieldnames if c not in old_fields]
        rows = old_rows + rows

    for row in rows:
        for col in fieldnames:
            if col not in row:
                row[col] = 0 if col.startswith("n_") else ""

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()