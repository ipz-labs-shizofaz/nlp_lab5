import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from settings import DATA_DIR, LISTINGS_JSON, OUTPUT_DIR


def load_listings() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, LISTINGS_JSON)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df = df[df["price_usd"] > 0]
    return df


def compute_statistics(df: pd.DataFrame) -> pd.DataFrame:
    stats = (
        df.groupby(["source", "category"])["price_usd"]
        .agg(["count", "mean", "median", "min", "max", "std"])
        .round(0)
        .reset_index()
    )
    return stats


def plot_count_comparison(df: pd.DataFrame, out_dir: str) -> None:
    pivot = df.groupby(["category", "source"]).size().unstack(fill_value=0)
    ax = pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_title("Number of Listings by Category and Platform")
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of Listings")
    ax.legend(title="Platform")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "listings_count_comparison.png"), dpi=150)
    plt.close()
    print("[OK] listings_count_comparison.png")


def plot_price_comparison(stats: pd.DataFrame, out_dir: str) -> None:
    pivot = stats.pivot(index="category", columns="source", values="mean").fillna(0)
    ax = pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_title("Average Price (USD) by Category and Platform")
    ax.set_xlabel("Category")
    ax.set_ylabel("Average Price (USD)")
    ax.legend(title="Platform")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "price_comparison.png"), dpi=150)
    plt.close()
    print("[OK] price_comparison.png")


def plot_price_boxplot(df: pd.DataFrame, out_dir: str) -> None:
    categories = df["category"].unique()
    sources = sorted(df["source"].unique())
    n_cats = len(categories)

    fig, axes = plt.subplots(1, n_cats, figsize=(6 * n_cats, 6), sharey=False)
    if n_cats == 1:
        axes = [axes]

    for ax, cat in zip(axes, sorted(categories)):
        cat_data = df[df["category"] == cat]
        box_data = [
            cat_data[cat_data["source"] == src]["price_usd"].values for src in sources
        ]
        bp = ax.boxplot(box_data, tick_labels=sources, patch_artist=True)
        colors = ["#4C72B0", "#55A868", "#C44E52"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(f"{cat.upper()}")
        ax.set_ylabel("Price (USD)")

    fig.suptitle("Price Distribution by Category and Platform", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "price_boxplot.png"), dpi=150)
    plt.close()
    print("[OK] price_boxplot.png")


_BRAND_ALIASES = {
    "Mercedes": "Mercedes-Benz",
    "Vaz": "ВАЗ",
    "Zaz": "ЗАЗ",
    "Vw": "Volkswagen",
    "Bmw": "BMW",
}


def _normalize_brand(brand: str) -> str:
    return _BRAND_ALIASES.get(brand, brand)


def plot_brand_popularity(df: pd.DataFrame, out_dir: str) -> None:
    brands = df[df["brand"] != "Unknown"]["brand"].map(_normalize_brand)
    top = brands.value_counts().head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    top.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("Top 15 Most Popular Brands (All Platforms)")
    ax.set_xlabel("Number of Listings")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "brand_popularity.png"), dpi=150)
    plt.close()
    print("[OK] brand_popularity.png")


def save_statistics(stats: pd.DataFrame, out_dir: str) -> None:
    path = os.path.join(out_dir, "comparative_statistics.csv")
    stats.to_csv(path, index=False, sep=";")
    print(f"[OK] {path}")


def main() -> None:
    df = load_listings()
    print(f"[INFO] Loaded {len(df)} listings")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    stats = compute_statistics(df)
    print("\nComparative Statistics")
    print(stats.to_string(index=False))
    print()

    plot_count_comparison(df, OUTPUT_DIR)
    plot_price_comparison(stats, OUTPUT_DIR)
    plot_price_boxplot(df, OUTPUT_DIR)
    plot_brand_popularity(df, OUTPUT_DIR)
    save_statistics(stats, OUTPUT_DIR)


if __name__ == "__main__":
    main()
