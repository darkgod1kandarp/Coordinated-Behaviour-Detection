"""
Exploratory data analysis / visualization for the coordination-detection task.

Run on the `dev` tier only (eval stays untouched until final scoring).
Produces a set of PNGs in outputs/figures/ and prints summary stats to stdout.
"""
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dev"
OUT = ROOT / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 110


def load_posts() -> pd.DataFrame:
    df = pd.read_json(DATA / "posts.jsonl", lines=True)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def load_accounts() -> pd.DataFrame:
    rows = []
    with open(DATA / "accounts.jsonl", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            meta = rec.get("profile", {}).get("metadata", {}) or {}
            rows.append(
                {
                    "account_id": rec["account_id"],
                    "followers_count": meta.get("followers_count"),
                    "following_count": meta.get("following_count"),
                    "posts_count": meta.get("posts_count"),
                    "verified": meta.get("verified"),
                    "is_blue_verified": meta.get("is_blue_verified"),
                    "favourites_count": rec.get("profile", {}).get("favourites_count"),
                    "location": rec.get("profile", {}).get("location"),
                }
            )
    return pd.DataFrame(rows)


def load_embeddings():
    table = pq.read_table(DATA / "embeddings.parquet")
    df = table.to_pandas()
    return df


def fig_posts_over_time(posts: pd.DataFrame):
    s = posts.set_index("created_at").resample("1h").size()
    fig, ax = plt.subplots(figsize=(12, 4))
    s.plot(ax=ax)
    ax.set_title("Post volume over time (hourly)")
    ax.set_xlabel("time")
    ax.set_ylabel("# posts")
    fig.tight_layout()
    fig.savefig(OUT / "01_posts_over_time.png")
    plt.close(fig)


def fig_posts_per_account(posts: pd.DataFrame):
    counts = posts.groupby("account_id").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(counts, bins=np.arange(1, counts.max() + 2) - 0.5, log=True)
    ax.set_title(f"Posts per account (dev, n_accounts={counts.shape[0]})")
    ax.set_xlabel("# posts by account in this snapshot")
    ax.set_ylabel("# accounts (log scale)")
    fig.tight_layout()
    fig.savefig(OUT / "02_posts_per_account.png")
    plt.close(fig)


def fig_language(posts: pd.DataFrame):
    counts = posts["language"].value_counts().head(20)
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.iloc[::-1].plot(kind="barh", ax=ax)
    ax.set_title("Top 20 languages")
    ax.set_xlabel("# posts")
    fig.tight_layout()
    fig.savefig(OUT / "03_top_languages.png")
    plt.close(fig)


def fig_hashtags(posts: pd.DataFrame):
    c = Counter(h for hs in posts["hashtags"] for h in hs)
    top = pd.Series(dict(c.most_common(20)))
    fig, ax = plt.subplots(figsize=(8, 5))
    top.iloc[::-1].plot(kind="barh", ax=ax)
    ax.set_title("Top 20 hashtags")
    ax.set_xlabel("# posts")
    fig.tight_layout()
    fig.savefig(OUT / "04_top_hashtags.png")
    plt.close(fig)
    return top


def fig_coactivity_group_sizes(posts: pd.DataFrame):
    """How big are groups of posts sharing the same thread / reply target / mention set?"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    thread_sizes = posts.dropna(subset=["thread_id"]).groupby("thread_id").size()
    axes[0].hist(thread_sizes, bins=50, log=True)
    axes[0].set_title("Posts per thread_id")
    axes[0].set_xlabel("# posts sharing thread_id")

    reply_sizes = posts.dropna(subset=["reply_to_post_id"]).groupby("reply_to_post_id").size()
    axes[1].hist(reply_sizes, bins=50, log=True)
    axes[1].set_title("Posts per reply_to_post_id")
    axes[1].set_xlabel("# posts sharing reply target")

    mention_counts = Counter()
    for ms in posts["mentions"]:
        for m in ms:
            mention_counts[m] += 1
    axes[2].hist(list(mention_counts.values()), bins=50, log=True)
    axes[2].set_title("Posts per mentioned account")
    axes[2].set_xlabel("# posts mentioning a given account")

    for ax in axes:
        ax.set_ylabel("count (log)")
    fig.tight_layout()
    fig.savefig(OUT / "05_coactivity_group_sizes.png")
    plt.close(fig)


def fig_account_meta(accounts: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(np.log10(accounts["followers_count"].clip(lower=1)), bins=40)
    axes[0].set_title("log10(followers_count)")
    axes[1].hist(np.log10(accounts["posts_count"].clip(lower=1)), bins=40)
    axes[1].set_title("log10(posts_count) [lifetime]")
    verified_rate = accounts["verified"].fillna(False).mean()
    axes[2].bar(["verified", "not verified"], [verified_rate, 1 - verified_rate])
    axes[2].set_title("Verified rate")
    fig.tight_layout()
    fig.savefig(OUT / "06_account_meta.png")
    plt.close(fig)


def fig_embedding_pca(posts: pd.DataFrame, emb: pd.DataFrame, top_hashtags):
    from sklearn.decomposition import PCA

    id_col = "post_id" if "post_id" in emb.columns else emb.columns[0]
    vec_cols = [c for c in emb.columns if c != id_col]
    if len(vec_cols) == 1 and emb[vec_cols[0]].apply(lambda x: hasattr(x, "__len__")).all():
        X = np.stack(emb[vec_cols[0]].to_numpy()).astype(np.float32)
    else:
        X = emb[vec_cols].to_numpy().astype(np.float32)

    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(X)
    emb_ids = emb[id_col].to_numpy()

    merged = posts.set_index("post_id").reindex(emb_ids)
    top5 = list(top_hashtags.index[:5])

    def tag_for(hs):
        for h in hs if isinstance(hs, list) else []:
            if h in top5:
                return h
        return "other"

    labels = merged["hashtags"].apply(tag_for).to_numpy()

    fig, ax = plt.subplots(figsize=(8, 7))
    for lab in ["other"] + top5:
        mask = labels == lab
        ax.scatter(coords[mask, 0], coords[mask, 1], s=4, alpha=0.5, label=lab)
    ax.set_title(f"PCA of post embeddings (explained var: {pca.explained_variance_ratio_.sum():.2f})")
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "07_embedding_pca.png")
    plt.close(fig)


def main():
    print("Loading posts...")
    posts = load_posts()
    print(f"  {len(posts)} posts, {posts['account_id'].nunique()} accounts, "
          f"{posts['created_at'].min()} -> {posts['created_at'].max()}")

    print("Loading accounts...")
    accounts = load_accounts()
    print(f"  {len(accounts)} account profiles")

    print("Loading embeddings...")
    emb = load_embeddings()
    print(f"  embeddings shape info: {emb.shape}, columns: {list(emb.columns)[:5]}")

    print("Plotting...")
    fig_posts_over_time(posts)
    fig_posts_per_account(posts)
    fig_language(posts)
    top_hashtags = fig_hashtags(posts)
    fig_coactivity_group_sizes(posts)
    fig_account_meta(accounts)
    try:
        fig_embedding_pca(posts, emb, top_hashtags)
    except Exception as e:
        print(f"  [!] embedding PCA plot failed: {e}")

    print(f"\nSaved figures to {OUT}")


if __name__ == "__main__":
    main()
