#!/usr/bin/env python3

import argparse
import os

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Append a memory-usage CSV to a combined CSV.")
    parser.add_argument("input", help="Path to the input CSV file")
    parser.add_argument("-o", "--output", help="Path to output CSV file", default="output.csv")
    parser.add_argument("--idx", type=int, help="Architecture index")
    parser.add_argument("--seed", type=int, help="Seed")
    parser.add_argument("--dataset", help="Dataset", default="cifar10")
    parser.add_argument("--variant", help="Quantization Method", default="unknown")
    return parser.parse_args()


def main():
    args = parse_args()
    print("Arguments:", args)

    df = pd.read_csv(args.input)
    df = df.rename(columns={
        "Memory Type/Section": "name",
        "Used [bytes]": "used_bytes",
        "Used [%]": "used_pct",
        "Remain [bytes]": "remain_bytes",
        "Total [bytes]": "total_bytes",
    })

    # Sections start with "."; everything else is a memory type
    is_section = df["name"].str.startswith(".")
    df["memory_type"] = df["name"].where(~is_section).ffill()
    df["section"] = df["name"].where(is_section)
    df = df.drop(columns="name")

    df["idx"] = args.idx
    df["seed"] = args.seed
    df["dataset"] = args.dataset
    df["variant"] = args.variant

    df = df[["idx", "seed", "dataset", "variant", "memory_type", "section",
             "used_bytes", "used_pct", "remain_bytes", "total_bytes"]]

    exists = os.path.exists(args.output)
    df.to_csv(args.output, mode="a" if exists else "w", header=not exists, index=False)


if __name__ == "__main__":
    main()
