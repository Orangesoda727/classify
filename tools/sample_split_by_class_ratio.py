#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 class_id 从训练集抽取指定比例样本，val/test 保持不变。

你的数据已经按 M1/M2/M3/M4 分成独立 CSV，所以这里不再按 stage 分组；
stage 只作为 CSV 里的保留字段原样输出。

用法示例：
python tools/sample_split_by_class_ratio.py \
  --csvs splits/M1_split_drop_columns.csv splits/M2_split_drop_columns.csv splits/M3_split_drop_columns.csv splits/M4_split_drop_columns.csv \
  --ratios 0.1 0.2 0.5 \
  --out_dir splits_ratio \
  --seed 42

训练示例：
python train.py --csv_path splits_ratio/M1_split_drop_columns_ratio10.csv --backbone usfm
"""

import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd


def ratio_to_tag(ratio: float) -> str:
    pct = ratio * 100
    if abs(pct - round(pct)) < 1e-8:
        return f"{int(round(pct))}"
    return str(pct).replace(".", "p")


def calc_sample_n(total: int, ratio: float, round_mode: str, min_per_class: int) -> int:
    raw = total * ratio
    if round_mode == "floor":
        n = math.floor(raw)
    elif round_mode == "ceil":
        n = math.ceil(raw)
    else:
        # 四舍五入，避免 Python round 的 bankers rounding
        n = math.floor(raw + 0.5)

    if total > 0 and ratio > 0:
        n = max(min_per_class, n)
    return min(total, n)


def validate_ratio(ratios: list[float]) -> None:
    invalid = [ratio for ratio in ratios if ratio < 0 or ratio > 1]
    if invalid:
        raise ValueError(f"ratios 必须在 [0, 1] 范围内，当前非法值: {invalid}")


def validate_class_id_with_image_path(df: pd.DataFrame, csv_path: Path) -> None:
    """确认 CSV 的 class_id 与 image_path 父目录一致，避免抽样标签和训练标签错位。"""
    bad_rows = []
    for idx, row in df.iterrows():
        class_id = str(row["class_id"]).strip()
        parent_name = Path(str(row["image_path"]).strip()).parent.name
        if class_id != parent_name:
            bad_rows.append((idx, class_id, parent_name, row["image_path"]))
        if len(bad_rows) >= 5:
            break

    if bad_rows:
        examples = "\n".join(
            f"  row_index={idx}: class_id={class_id!r}, image_path父目录={parent_name!r}, image_path={image_path!r}"
            for idx, class_id, parent_name, image_path in bad_rows
        )
        raise ValueError(f"{csv_path} 中 class_id 与 image_path 父目录不一致:\n{examples}")


def sample_one_csv(
    csv_path: Path,
    out_dir: Path,
    ratios: list[float],
    seed: int,
    train_split: str,
    round_mode: str,
    min_per_class: int,
    keep_val_test: bool,
) -> None:
    df = pd.read_csv(csv_path, dtype={"class_id": str})

    required = {"split", "class_id", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} 缺少必要列: {sorted(missing)}")

    df["split"] = df["split"].astype(str).str.strip()
    df["class_id"] = df["class_id"].astype(str).str.strip()
    df["image_path"] = df["image_path"].astype(str).str.strip()
    validate_class_id_with_image_path(df, csv_path)

    # M1/M2/M3/M4 已经拆成独立 CSV，这里严格只按 class_id 抽样，不按 stage 拆分。
    group_cols = ["class_id"]

    split_norm = df["split"].astype(str).str.strip().str.lower()
    train_mask = split_norm.eq(train_split.lower())

    train_df = df.loc[train_mask].copy()
    other_df = df.loc[~train_mask].copy()

    if train_df.empty:
        raise ValueError(f"{csv_path} 中没有 split={train_split!r} 的训练样本")

    stem = csv_path.stem

    # 1) 先输出训练集每个 class_id 的原始数量
    train_counts = (
        train_df.groupby(group_cols, dropna=False)
        .size()
        .reset_index(name="train_count")
        .sort_values(group_cols)
    )
    if "class_name" in train_df.columns:
        class_names = (
            train_df.groupby("class_id", dropna=False)["class_name"]
            .agg(lambda x: x.dropna().astype(str).iloc[0] if len(x.dropna()) else "")
            .reset_index()
        )
        train_counts = train_counts.merge(class_names, on="class_id", how="left")

    train_counts_path = out_dir / f"{stem}_train_class_counts.csv"
    train_counts.to_csv(train_counts_path, index=False, encoding="utf-8-sig")
    print(f"[COUNT] {csv_path.name} -> {train_counts_path}")

    # 2) 对每个比例分别抽样
    for ratio in ratios:
        rng = np.random.default_rng(seed + int(round(ratio * 10000)))
        sampled_indices = []
        sampled_rows = []

        for key, g in train_df.groupby(group_cols, dropna=False, sort=True):
            n = calc_sample_n(len(g), ratio, round_mode, min_per_class)
            # 每个 class_id 内独立随机抽样
            random_state = int(rng.integers(0, 2**31 - 1))
            sampled_g = g.sample(n=n, replace=False, random_state=random_state)
            sampled_indices.extend(sampled_g.index.tolist())

            # 记录每类抽样数量
            if not isinstance(key, tuple):
                key = (key,)
            row = dict(zip(group_cols, key))
            row["train_count"] = len(g)
            row["ratio"] = ratio
            row["sample_count"] = n
            if "class_name" in g.columns:
                names = g["class_name"].dropna().astype(str)
                row["class_name"] = names.iloc[0] if len(names) else ""
            sampled_rows.append(row)

        sampled_train = df.loc[sampled_indices].copy()

        if keep_val_test:
            out_df = pd.concat([sampled_train, other_df], axis=0).sort_index()
        else:
            out_df = sampled_train.sort_index()

        tag = ratio_to_tag(ratio)
        out_csv = out_dir / f"{stem}_ratio{tag}.csv"
        out_stat = out_dir / f"{stem}_ratio{tag}_sample_counts.csv"

        out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        pd.DataFrame(sampled_rows).sort_values(group_cols).to_csv(
            out_stat, index=False, encoding="utf-8-sig"
        )

        print(
            f"[SAMPLE] {csv_path.name} ratio={ratio:g} "
            f"train {len(train_df)} -> {len(sampled_train)}; "
            f"total {len(df)} -> {len(out_df)} | {out_csv}"
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csvs", nargs="+", required=True, help="M1/M2/M3/M4 split csv 路径")
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.1, 0.2, 0.5])
    parser.add_argument("--out_dir", type=str, default="splits_ratio")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument(
        "--round_mode",
        choices=["round", "floor", "ceil"],
        default="round",
        help="每类抽样数量的取整方式；默认四舍五入",
    )
    parser.add_argument(
        "--min_per_class",
        type=int,
        default=1,
        help="ratio>0 时每个非空 class_id 至少抽几张",
    )
    parser.add_argument(
        "--train_only",
        action="store_true",
        help="只输出抽样后的 train；默认保留原 val/test",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    validate_ratio(args.ratios)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for csv_path in args.csvs:
        sample_one_csv(
            csv_path=Path(csv_path),
            out_dir=out_dir,
            ratios=args.ratios,
            seed=args.seed,
            train_split=args.train_split,
            round_mode=args.round_mode,
            min_per_class=args.min_per_class,
            keep_val_test=not args.train_only,
        )


if __name__ == "__main__":
    main()
