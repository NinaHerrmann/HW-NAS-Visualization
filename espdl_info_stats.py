#!/usr/bin/env python3
"""Derive operation counts and MACs for ESP-DL models from their .info files.

The .info file is the human-readable dump written next to the .espdl model by
esp-ppq's EspdlExporter. Its exact grammar is not documented, so this script
uses a tolerant line-based parser with all format assumptions concentrated in
one place (see LAYER_RE / OP_NAMES below). Run with --inspect on one real
.info file first to verify what it detects before batch-processing all models.

Usage:
    # validate parsing on a single file
    python espdl_info_stats.py path/to/model.info --inspect

    # batch: scan a directory tree, write one CSV row per model
    python espdl_info_stats.py /path/to/models --output ops_results.csv

    # integrate with the existing bash flow (same row columns as convert_to_csv)
    python espdl_info_stats.py "${2}/espdl/model${idx}_${seed}.info" \
        --output results/ops_results.csv --idx "$idx" --seed "$seed" --dataset imagenet --append
"""

import argparse
import csv
import math
import os
import re
import sys
from collections import Counter

KNOWN_OPS = [
    "ConvTranspose", "Convolution", "Conv", "Gemm", "MatMul", "BatchNormalization",
    "AveragePool", "GlobalAveragePool", "MaxPool", "GlobalMaxPool",
    "Resize", "ResizeNearest", "ResizeLinear", "Concat", "Split", "Slice", "Pad", "Crop",
    "Add", "Sub", "Mul", "Div", "Abs", "Exp", "Log", "Sqrt", "Pow",
    "Relu", "PRelu", "LeakyRelu", "Sigmoid", "Tanh", "Softmax", "LogSoftmax",
    "Flatten", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Clip", "Gather",
    "Equal", "Greater", "Less", "And", "Where", "LUT",
]

LAYER_RE = re.compile(
    r"^(?P<name>[^:\s]+)\s*:\s*(?P<op>[A-Za-z_][A-Za-z0-9_]*)\s*(?P<rest>.*)$"
)

SHAPE_RE = re.compile(r"\[?\s*(\d+(?:\s*,\s*\d+){0,5})\s*\]?")

CONV_ATTR_RE = re.compile(
    r"(?:kernel|pads|stride|dilation|group[s]?|groups)\s*[:=]\s*\[?([0-9,\s]+)\]?",
    re.IGNORECASE,
)


ATTR_TUPLE_RE = re.compile(r"\b\w+\s*[:=]\s*\[[0-9,\s]*\]")


def extract_shapes(rest):
    rest = ATTR_TUPLE_RE.sub(" ", rest)
    tuples = []
    for m in SHAPE_RE.finditer(rest):
        vals = [int(x) for x in m.group(1).split(",")]
        if len(vals) >= 1 and all(v >= 0 for v in vals):
            tuples.append(vals)
    return tuples


def extract_attrs(rest):
    attrs = {}
    for m in CONV_ATTR_RE.finditer(rest):
        key = m.group(0).split("=")[0].split(":")[0].strip().lower()
        vals = [int(x) for x in m.group(1).replace(" ", "").split(",") if x]
        if vals:
            attrs[key] = vals
    return attrs


def prod(xs):
    out = 1
    for x in xs:
        out *= x
    return out


def strip_batch(shape):
    return shape[1:] if len(shape) >= 2 and shape[0] == 1 else shape


COMPUTE_OPS = ("Conv", "Convolution", "Gemm", "MatMul", "AveragePool", "MaxPool")


def macs_for(op, shapes, attrs):
    """Best-effort MAC estimate for compute-heavy ops; None when shapes are missing."""
    if op in ("Conv", "Convolution"):
        if len(shapes) < 2:
            return None
        in_shape = strip_batch(shapes[0])
        out_shape = None
        w_shape = None
        for s in shapes[1:3]:
            stripped = strip_batch(s)
            if len(stripped) == 3 and out_shape is None:
                out_shape = stripped
            elif w_shape is None:
                w_shape = s
        if out_shape is None or len(in_shape) != 3:
            return None
        groups = attrs.get("group", attrs.get("groups", [1]))[0]
        kh = kw = None
        cin = None
        if w_shape and len(w_shape) == 4:
            if w_shape[3] == in_shape[2] and w_shape[0] == out_shape[2]:
                cin, kh, kw = w_shape[3], w_shape[1], w_shape[2]
            elif w_shape[0] == in_shape[2] and w_shape[3] == out_shape[2]:
                cin, kh, kw = w_shape[0], w_shape[1], w_shape[2]
            elif w_shape[0] == out_shape[0]:
                cin, kh, kw = w_shape[3], w_shape[1], w_shape[2]
        if kh is None and attrs.get("kernel"):
            kernel = attrs["kernel"]
            kh = kernel[0]
            kw = kernel[1] if len(kernel) > 1 else kernel[0]
        if cin is None:
            cin = in_shape[2]
        return prod(out_shape) * cin * kh * kw // max(groups, 1)
    if op in ("Gemm", "MatMul"):
        if len(shapes) < 2:
            return None
        a, b = shapes[0], shapes[1]
        if len(a) >= 2 and len(b) == 2 and a[-1] == b[0]:
            return prod(a[:-1]) * a[-1] * b[-1]
        return None
    if op in ("AveragePool", "MaxPool"):
        if len(shapes) < 2:
            return None
        in_shape = strip_batch(shapes[0])
        out_shape = next((strip_batch(s) for s in shapes[1:] if len(strip_batch(s)) == 3), None)
        if out_shape is None or len(in_shape) != 3:
            return None
        kernel = attrs.get("kernel", [2])
        k = kernel[0]
        k2 = kernel[1] if len(kernel) > 1 else kernel[0]
        return prod(out_shape) * in_shape[2] * k * k2
    return None


def parse_info_file(path):
    op_counts = Counter()
    total_macs = 0
    macs_known = True
    layers = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = LAYER_RE.match(line)
            if not m:
                for op in KNOWN_OPS:
                    if re.search(r"\b" + op + r"\b", line):
                        op_counts[op] += 1
                        break
                continue
            name, op, rest = m.group("name"), m.group("op"), m.group("rest")
            if op not in KNOWN_OPS:
                for known in KNOWN_OPS:
                    if known in rest:
                        op = known
                        break
                else:
                    continue
            op_counts[op] += 1
            shapes = extract_shapes(rest)
            attrs = extract_attrs(rest)
            macs = macs_for(op, shapes, attrs) if op in COMPUTE_OPS else None
            if op in COMPUTE_OPS and macs is None:
                macs_known = False
            elif macs is not None:
                total_macs += macs
            layers.append((name, op, shapes, macs))
    return op_counts, total_macs, macs_known, layers


def infer_idx_seed(path):
    m = re.search(r"model(\d+)_(\d+)", os.path.basename(path))
    if m:
        return m.group(1), m.group(2)
    return "", ""


CSV_FIELDS = [
    "file", "idx", "seed", "dataset", "total_ops", "macs", "macs_complete",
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
        op_counts, total_macs, macs_known, layers = parse_info_file(args.path)
        print(f"file: {args.path}")
        print(f"layers parsed: {len(layers)}")
        print(f"op counts: {dict(op_counts)}")
        print(f"total ops: {sum(op_counts.values())}")
        print(f"total MACs: {total_macs} ({total_macs / 1e6:.2f} MMACs)")
        print(f"MACs complete (no shape info missing on compute layers): {macs_known}")
        print("\nper-layer detail (first 50):")
        for name, op, shapes, macs in layers[:50]:
            print(f"  {name:40s} {op:12s} shapes={shapes} macs={macs}")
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

    write_header = not (args.append and os.path.exists(args.output))
    mode = "a" if args.append else "w"
    with open(args.output, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for path in files:
            idx, seed = infer_idx_seed(path)
            idx = args.idx if args.idx is not None else idx
            seed = args.seed if args.seed is not None else seed
            op_counts, total_macs, macs_known, _ = parse_info_file(path)
            row = {
                "file": path,
                "idx": idx,
                "seed": seed,
                "dataset": args.dataset,
                "total_ops": sum(op_counts.values()),
                "macs": total_macs,
                "macs_complete": macs_known,
            }
            row.update({f"n_{op}": c for op, c in sorted(op_counts.items())})
            all_fields = CSV_FIELDS + [c for c in w.fieldnames if c not in CSV_FIELDS]
            if set(row.keys()) - set(all_fields):
                w.fieldnames = all_fields
            w.writerow(row)
            print(f"{path}: ops={row['total_ops']} macs={total_macs:.3e} complete={macs_known}")


if __name__ == "__main__":
    main()
