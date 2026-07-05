import json
import math
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dev"
OUT_FIGURES = ROOT / "outputs" / "figures"
OUT_DATA = ROOT / "outputs" / "data"
OUT_FIGURES.mkdir(parents=True, exist_ok=True)
OUT_DATA.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_posts() -> pd.DataFrame:
    df = pd.read_json(DATA / "posts.jsonl", lines=True)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def load_embeddings() -> pd.DataFrame:
    table = pq.read_table(DATA / "embeddings.parquet")
    return table.to_pandas()


def load_embeddings_matrix(emb_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return (post_ids array, float32 matrix of shape (n, 1024))."""
    post_ids = emb_df["post_id"].to_numpy()
    X = np.stack(emb_df["vector"].to_numpy()).astype(np.float32)
    return post_ids, X


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    normalized = X / norms
    return normalized @ normalized.T


# ---------------------------------------------------------------------------
# Piece 1: co-activity keys
# ---------------------------------------------------------------------------

def extract_coactivity_keys(posts_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each post, produce the tagged co-activity keys it participates in.
    Each mention carries a 'mention_group_size' -- how many mentions were in
    that post -- so build_weighted_edges can discount posts with huge
    auto-generated mention lists instead of treating each individual mention
    as fully independent evidence.
    """
    
    # Build a list of (key_type, key_value, account_id, post_id, mention_group_size) rows
    rows = []
    for row in posts_df.itertuples(index=False):
        # Fethcing the account_id and post_id for the current row
        account_id = row.account_id
        post_id = row.post_id

        # For each type of co-activity key, check if it is not null and append to the rows list
        if pd.notna(row.reply_to_post_id):
            rows.append(("reply", row.reply_to_post_id, account_id, post_id, 1))
        if pd.notna(row.thread_id):
            rows.append(("thread", row.thread_id, account_id, post_id, 1))
        if pd.notna(row.quoted_post_id):
            rows.append(("quote", row.quoted_post_id, account_id, post_id, 1))

        # For mentions, we need to account for the number of mentions in the post
        n_mentions = len(row.mentions)
        for m in row.mentions:
            rows.append(("mention", m, account_id, post_id, n_mentions))

    return pd.DataFrame(
        rows, columns=["key_type", "key_value", "account_id", "post_id", "mention_group_size"]
    )


# ---------------------------------------------------------------------------
# Piece 2: weighted edges
# ---------------------------------------------------------------------------

def build_weighted_edges(
    keys_df: pd.DataFrame,
    key_type_multiplier: dict | None = None,
    mention_deliberate_threshold: int = 3,
) -> pd.DataFrame:
    """
    Turn co-activity keys into a weighted account-pair edge list.

    key_type_multiplier: optional per-type scaling, e.g. {"reply": 1.0, "thread": 0.3}.
    Defaults to 1.0 for any type not specified.

    Mention weight is discounted only once a post's mention count exceeds
    mention_deliberate_threshold -- small mention counts (plausibly
    deliberate tagging) keep full weight; large ones (likely auto-generated,
    e.g. from replying into a busy thread) get proportionally discounted.

    Returns a DataFrame: account_a, account_b, weight.
    """
    if key_type_multiplier is None:
        key_type_multiplier = {}

    # Build a dictionary to accumulate edge weights
    edge_weights = defaultdict(float)

    # Iterate over each group of rows sharing the same key type and key value
    for (key_type, key_value), group in keys_df.groupby(["key_type", "key_value"]):
        # Get the distinct accounts that share this key
        distinct_accounts = sorted(set(group["account_id"]))
        # If fewer than 2 accounts share this key, skip it
        support = len(distinct_accounts)
        if support < 2:
            continue
        
        # Compute the base weight for this key based on its support
        # The base weight is inversely proportional to the logarithm of the support
        # Reasoning: a key shared by many accounts is less informative than one shared by few
        base_weight = 1.0 / math.log(support + 1, 2)
        # Get the multiplier for this key type, defaulting to 1.0 if not specified
        multiplier = key_type_multiplier.get(key_type, 1.0)
        # For mention keys, apply a discount based on the average mention group size
        # Reasoning: if a post mentions many accounts, it's less likely that each mention is deliberate
        # One more reasoning is that when we did not add this discount, we found that many large threads with many mentions were dominating the edge weights, 
        # leading to false positives in coordination detection. Because app is automatically fill in mentions when replying to a post, 
        # we want to discount the weight of edges formed by posts with many mentions, as they are less likely to represent deliberate coordination.
        if key_type == "mention":
            avg_group_size = group["mention_group_size"].mean()
            multiplier = min(1.0, mention_deliberate_threshold / avg_group_size)

        # Compute the final weight for this key by multiplying the base weight by the multiplier
        weight = base_weight * multiplier
        # Add this weight to the edge weights for each pair of distinct accounts sharing this key
        for a, b in combinations(distinct_accounts, 2):
            # Sort the account pair to ensure consistent ordering (a, b) vs (b, a)
            edge_weights[(a, b)] += weight

    # Convert the edge weights dictionary into a DataFrame
    edges = pd.DataFrame(
        [(a, b, w) for (a, b), w in edge_weights.items()],
        columns=["account_a", "account_b", "weight"],
    )
    return edges.sort_values("weight", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Piece 3: candidate clusters
# ---------------------------------------------------------------------------

def build_candidate_clusters(
    edges_df: pd.DataFrame, weight_threshold: float = 0.0
) -> Tuple[nx.Graph, List[set]]:
    """
    Build a graph from edges at or above weight_threshold, and extract
    connected components as candidate coordinated groups.

    Returns: (G, components) -- G is the networkx Graph, components is a
    list of sets of account_ids, one set per connected component.
    """
    # Filter edges to only those meeting the weight threshold
    filtered_edges = edges_df[edges_df["weight"] >= weight_threshold]

    # Build a graph from the filtered edges
    G = nx.Graph()
    # Add edges to the graph, using account_a and account_b as nodes and weight as the edge attribute
    for row in filtered_edges.itertuples(index=False):
        # Add an edge between account_a and account_b with the specified weight
        G.add_edge(row.account_a, row.account_b, weight=row.weight)
    # Extract the connected components of the graph, which represent candidate coordinated groups
    components = list(nx.connected_components(G))
    return G, components


def summarize_component_sizes(components: List[set]) -> pd.Series:
    # Summarize the sizes of the connected components, printing the number of components,
    # the size of the largest component, and a distribution of component sizes
    sizes = sorted((len(c) for c in components), reverse=True)
    # Create a pandas Series from the sizes for easy analysis
    sizes_series = pd.Series(sizes, name="component_size")
    print(f"Number of components: {len(sizes)}")
    print(f"Largest component size: {sizes[0] if sizes else 0}")
    print("\nSize distribution (size -> how many components of that size):")
    print(sizes_series.value_counts().sort_index())
    return sizes_series


def pull_posts_by_account(posts_df: pd.DataFrame, account_id: str) -> pd.DataFrame:
    # Return all posts from a given account, sorted by creation time.
    return posts_df[posts_df["account_id"] == account_id].sort_values("created_at")

# ---------------------------------------------------------------------------
# Content similarity inspection (manual read + saved evidence)
# ---------------------------------------------------------------------------

def check_cluster_content_similarity(
    account_ids,
    posts_df: pd.DataFrame,
    emb_df: pd.DataFrame,
    top_n: int = 15,
    dup_threshold: float = 0.85,
    cluster_label: str | None = None,
    output_path: Path = OUT_DATA / "cluster_inspection.jsonl",
) -> dict:
    """
    For one candidate cluster: compute pairwise cosine similarity between
    post embeddings (excluding same-account pairs, since one account
    repeating itself isn't cross-account coordination), print a summary +
    full listing + ranked top pairs, and append a record to output_path.
    """
    # Filter posts to only those from the accounts in this cluster
    cluster_posts = posts_df[posts_df["account_id"].isin(account_ids)]
    # Get the list of post IDs for these posts
    post_ids = list(cluster_posts["post_id"])

    # Load the embeddings for these posts from the embeddings DataFrame
    emb_subset = emb_df[emb_df["post_id"].isin(post_ids)]
    # Load the post IDs and embedding matrix for these posts
    ids, X = load_embeddings_matrix(emb_subset)
    # Create lookup dictionaries for post text, language, and account ID
    lookup = cluster_posts.set_index("post_id")
    
    # Create lookup dictionaries for post text, language, and account ID
    text_lookup = lookup["text"]
    lang_lookup = lookup["language"]
    account_lookup = lookup["account_id"]

    # Compute the pairwise cosine similarity matrix for the embeddings
    sims = cosine_similarity_matrix(X)
    # Fill the diagonal with NaN to ignore self-similarity
    np.fill_diagonal(sims, np.nan)

    # Mask out same-account pairs by setting their similarity to NaN, because diagonal would be the self-similarity
    post_accounts = np.array([account_lookup[pid] for pid in ids])
    # Create a boolean mask where True indicates that the two posts are from the same account
    same_account = post_accounts[:, None] == post_accounts[None, :]
    # Set the similarity of same-account pairs to NaN to exclude them from the analysis
    sims = np.where(same_account, np.nan, sims)

    all_nan = np.all(np.isnan(sims))
    # Compute summary statistics for the cluster: number of posts, mean similarity, min similarity, max similarity
    summary = {
        "n_posts": len(ids),
        "mean_similarity": float(np.nanmean(sims)) if not all_nan else 0.0,
        "min_similarity": float(np.nanmin(sims)) if not all_nan else 0.0,
        "max_similarity": float(np.nanmax(sims)) if not all_nan else 0.0,
    }
    # print(f"Posts in cluster: {summary['n_posts']}")
    # print(f"Pairwise cosine similarity (cross-account only) — mean: {summary['mean_similarity']:.3f}, "
    #       f"min: {summary['min_similarity']:.3f}, max: {summary['max_similarity']:.3f}\n")

    # Build a record of all posts in the cluster, including post ID, account ID, language, and text
    posts_record = [
        {"post_id": pid, "account_id": account_lookup[pid],
         "language": lang_lookup[pid], "text": text_lookup[pid]}
        for pid in ids
    ]

    # print("--- All posts in cluster ---")
    # for p in posts_record:
    #     print(f"[{p['language']}] ({p['account_id']}) {p['post_id']}: {p['text'][:120]}")

    # Build a list of all unique pairs of posts (i, j) with their similarity score, excluding NaN values
    n = len(ids)
    all_pairs = [
        (sims[i, j], ids[i], ids[j])
        for i in range(n)
        for j in range(i + 1, n)
        if not np.isnan(sims[i, j])
    ]
    all_pairs.sort(reverse=True, key=lambda x: x[0])
    
    top_pairs_record = []
    for score, pid_a, pid_b in all_pairs[:top_n]:
        # Determine if this pair is likely a near-duplicate based on the similarity score and the duplication threshold
        flag = score >= dup_threshold
        # Append the pair's information to the top_pairs_record list, including similarity score, duplication flag, 
        # post IDs, account IDs, languages, and texts
        top_pairs_record.append({
            "similarity": float(score), "likely_duplicate": bool(flag),
            "post_id_a": pid_a, "account_a": account_lookup[pid_a],
            "lang_a": lang_lookup[pid_a], "text_a": text_lookup[pid_a],
            "post_id_b": pid_b, "account_b": account_lookup[pid_b],
            "lang_b": lang_lookup[pid_b], "text_b": text_lookup[pid_b],
        })

    record = {
        "cluster_label": cluster_label,
        "account_ids": sorted(account_ids),
        "summary": summary,
        "posts": posts_record,
        "top_pairs": top_pairs_record,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record


def load_inspection_records(path) -> dict:
    """Load cluster_inspection.jsonl, indexed by frozenset(account_ids)."""
    records = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            records[frozenset(rec["account_ids"])] = rec
    return records


def analysing_posts_by_account(
    posts_df: pd.DataFrame,
    emb_df: pd.DataFrame,
    edges: pd.DataFrame,
    weight_threshold: float,
) -> List[set]:
    """Run content-similarity inspection over every cluster at weight_threshold, return the components used."""
    _, components = build_candidate_clusters(edges, weight_threshold=weight_threshold)

    for i, component in enumerate(sorted(components, key=len, reverse=True)):
        # print(f"Component {i + 1}: Size = {len(component)}, Members = {component}")
        check_cluster_content_similarity(
            component, posts_df, emb_df,
            cluster_label=f"component_{i + 1}",
            output_path=OUT_DATA / "cluster_inspection.jsonl",
        )

    return components

# ---------------------------------------------------------------------------
# Phase 5: scoring
# ---------------------------------------------------------------------------

def compute_structural_score(accounts, edges_df: pd.DataFrame) -> float:
    """
    Total internal edge weight, normalized by the NUMBER OF ACCOUNTS
    (not the number of possible pairs). Rewards broad convergence -- many
    accounts pulled into strong shared connections -- without letting the
    quadratic pair-count crush larger, genuinely coordinated groups.
    """
    accounts = sorted(accounts)
    n = len(accounts)
    if n < 2:
        return 0.0

    subset = edges_df[
        edges_df["account_a"].isin(accounts) & edges_df["account_b"].isin(accounts)
    ]
    if len(subset) == 0:
        return 0.0

    return subset["weight"].sum() / n


def compute_content_score(cluster_record: dict) -> float:
    """
    Combine max_similarity (is there at least one strong cross-account
    near-duplicate?) with the fraction of top pairs flagged as duplicates.
    """
    summary = cluster_record["summary"]
    top_pairs = cluster_record["top_pairs"]
    # Compute the content score as a weighted combination of the maximum similarity and the fraction of top pairs flagged as duplicates.
    max_sim = summary["max_similarity"]
    # Compute the fraction of top pairs that are flagged as likely duplicates. If there are no top pairs, set the fraction to 0.0.
    dup_fraction = (
        sum(p["likely_duplicate"] for p in top_pairs) / len(top_pairs)
        if top_pairs else 0.0
    )
    # Reason being using this formula: we want to reward clusters that have at least one strong cross-account near-duplicate (max_sim),
    # but also take into account the overall fraction of top pairs that are flagged as duplicates (dup_fraction). 
    # The final content score is a combination of these two factors, with max_sim being the primary driver and dup_fraction providing additional context.
    return max_sim * (0.5 + 0.5 * dup_fraction)


def _safe_normalize(series: pd.Series) -> pd.Series:
    """Min-max normalize to [0, 1]; if every value is identical, return 1.0 for all."""
    lo, hi = series.min(), series.max()
    if hi - lo == 0:
        return pd.Series(1.0, index=series.index)
    return (series - lo) / (hi - lo)

def build_results_json(score_df, inspection_records, threshold=0.15, output_path="results.json"):
    """
    Assemble the final results.json submission format:
        {"clusters": [{"post_ids": [...], "is_coordinated": bool, "coordination_score": float}]}
    """
    # Resulting clusters will be a list of dictionaries, each representing a cluster with its post IDs,
    # coordination status, and coordination score
    clusters = []
    # Iterate over each row in the score DataFrame to build the results
    for _, row in score_df.iterrows():
        accounts = frozenset(row["account_ids"])
        record = inspection_records.get(accounts)
        if record is None:
            continue
        # Extract the post IDs from the inspection record for this cluster
        post_ids = [p["post_id"] for p in record["posts"]]
        # Append a dictionary representing this cluster to the clusters list, including post IDs, coordination status, and coordination score
        clusters.append({
            "post_ids": post_ids,
            "is_coordinated": bool(row["coordination_score"] >= threshold),
            "coordination_score": float(row["coordination_score"]),
        })
    
    # Assemble the final results dictionary containing the list of clusters
    results = {"clusters": clusters}

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    n_coordinated = sum(c["is_coordinated"] for c in clusters)
    print(f"Wrote {len(clusters)} clusters to {output_path} ({n_coordinated} flagged as coordinated)")

    return results

def build_cluster_score(
    components: List[set], edges_df: pd.DataFrame, inspection_records: dict
) -> pd.DataFrame:
    """One row per cluster, sorted by coordination_score descending."""
    
    # Build a list of rows, each representing a cluster with its account IDs, number of accounts, structural score, and content score
    rows = []
    for accounts in components:
        # Retrieve the inspection record for this cluster of accounts
        record = inspection_records.get(frozenset(accounts))
        # If no inspection record is found for this cluster, print a warning and skip to the next cluster
        if not record:
            print(f"Warning: no inspection record found for cluster of size {len(accounts)}")
            continue
        # Append a dictionary representing this cluster to the rows list, including sorted account IDs, number of accounts, 
        # structural score, and content score
        rows.append({
            "account_ids": sorted(accounts),
            "n_accounts": len(accounts),
            "structural_score": compute_structural_score(accounts, edges_df),
            "content_score": compute_content_score(record),
        })

    # Convert the list of rows into a pandas DataFrame for further analysis and scoring
    df = pd.DataFrame(rows)
    # Normalize the structural and content scores to a [0, 1] range using the _safe_normalize function
    df["structural_norm"] = _safe_normalize(df["structural_score"])
    df["content_norm"] = _safe_normalize(df["content_score"])
    df["coordination_score"] = df["structural_norm"] * df["content_norm"]

    return df.sort_values("coordination_score", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------------------
# Ad hoc diagnostics -- call these manually on specific clusters
# ---------------------------------------------------------------------------

def check_shared_thread(account_ids, posts_df):
    """Check whether posts from these accounts share thread_id / reply_to_post_id."""
    cluster_posts = posts_df[posts_df["account_id"].isin(account_ids)]
    cols = ["post_id", "account_id", "thread_id", "reply_to_post_id", "mentions"]
    result = cluster_posts[cols].sort_values("thread_id")
    print(result.to_string(index=False))
    print("\nDistinct thread_ids:", cluster_posts["thread_id"].nunique())
    print("Distinct reply_to_post_ids:", cluster_posts["reply_to_post_id"].nunique())
    return result


def compare_mentions_across_threads(account_ids, posts_df):
    """Group by thread_id and show the mention set used in each -- checks for auto-tag artifacts."""
    cluster_posts = posts_df[posts_df["account_id"].isin(account_ids)].copy()
    cluster_posts["mention_set"] = cluster_posts["mentions"].apply(lambda m: frozenset(m))

    print("--- Mentions by thread_id ---")
    for thread_id, group in cluster_posts.groupby("thread_id"):
        print(f"\nthread_id: {thread_id}  ({len(group)} posts)")
        for _, row in group.iterrows():
            print(f"  account={row['account_id']}  reply_to={row['reply_to_post_id']}  "
                  f"mentions={sorted(row['mention_set'])}")
        print(f"  -> distinct mention sets used in this thread: {group['mention_set'].nunique()}")

    print("\n--- Accounts appearing in more than one thread ---")
    account_thread_counts = cluster_posts.groupby("account_id")["thread_id"].nunique()
    repeat_accounts = account_thread_counts[account_thread_counts > 1]
    print("None -- every account only appears in a single thread." if repeat_accounts.empty else repeat_accounts)

    print("\n--- Are the mention sets identical ACROSS all threads? ---")
    all_mention_sets = cluster_posts["mention_set"].unique()
    print(f"Distinct mention sets across the whole cluster: {len(all_mention_sets)}")
    for i, ms in enumerate(all_mention_sets):
        print(f"  set {i}: {sorted(ms)}")

    return cluster_posts

def show_cluster(rank, score_df, inspection_records, top_n=10):
    """
    Print the full post listing and top similar pairs for the cluster at
    the given rank in score_df -- pulls straight from inspection_records,
    no recomputation needed.
    """
    accounts = score_df.iloc[rank]["account_ids"]
    record = inspection_records[frozenset(accounts)]

    print(f"=== Rank {rank}: {accounts} ===\n")
    for p in record["posts"]:
        print(f"[{p['language']}] ({p['account_id']}) {p['post_id']}: {p['text']}")

    print(f"\n--- Top {top_n} similar pairs ---")
    for pair in record["top_pairs"][:top_n]:
        print(f"\nsimilarity={pair['similarity']:.3f}  duplicate={pair['likely_duplicate']}")
        print(f"  [{pair['lang_a']}] ({pair['account_a']}) {pair['text_a']}")
        print(f"  [{pair['lang_b']}] ({pair['account_b']}) {pair['text_b']}")

    return record

def find_most_common_key(coactivity_df, key_type="thread"):
    """
    Find the (key_type, key_value) pairs shared by the most distinct
    accounts -- these are your biggest known organic conversations/targets,
    good candidates for the control test.
    """
    subset = coactivity_df[coactivity_df["key_type"] == key_type]
    support = subset.groupby("key_value")["account_id"].nunique().sort_values(ascending=False)
    print(support.head(10))
    return support

# ---------------------------------------------------------------------------
# Getting Organic Crowd Control Test Data
# ---------------------------------------------------------------------------

def organic_crowd_control_test(key_type, key_value, coactivity_df, score_df):
    """
    Pull every account that shares this one common key, and check whether
    they show up in score_df, and if so, how they score. A known big,
    organic crowd should either not form a cluster at all, or score low.
    """
    accounts_in_crowd = set(
        coactivity_df[
            (coactivity_df["key_type"] == key_type) & (coactivity_df["key_value"] == key_value)
        ]["account_id"]
    ) 
    print(f"{len(accounts_in_crowd)} accounts share this {key_type}: {key_value}\n")

    found_any = False
    for i, row in score_df.iterrows():
        overlap = accounts_in_crowd & set(row["account_ids"])
        if overlap:
            found_any = True
            print(f"rank {i}: n={row['n_accounts']}  overlap={len(overlap)} accounts  "
                  f"structural={row['structural_score']:.3f}  content={row['content_score']:.3f}  "
                  f"score={row['coordination_score']:.3f}")

    if not found_any:
        print("None of these accounts appear in any candidate cluster -- "
              "correctly filtered out as pure crowd noise.")

    return accounts_in_crowd

def find_adaptive_cutoff(edges_df, max_component_size=15, weight_col="weight"):
    """
    Find the SMALLEST weight threshold such that the largest connected
    component has at most max_component_size accounts. Replaces a fixed
    percentile (which depends on each dataset's specific weight
    distribution) with a direct search for the actual thing we care about:
    no giant blob, regardless of how this dataset's weights are shaped.
    """
    # Sort the unique weights in ascending order to use as candidate thresholds
    # We will perform a binary search over these thresholds to find the optimal one
    # We want the smallest threshold that keeps the largest component size <= max_component_size
    candidate_thresholds = sorted(edges_df[weight_col].unique())
    # Initialize binary search bounds
    lo, hi = 0, len(candidate_thresholds) - 1
    # Initialize best threshold to the largest candidate (most strict) as a fallback
    best = candidate_thresholds[-1]

    # Perform binary search to find the optimal threshold
    while lo <= hi:
        # Calculate the midpoint index and get the corresponding threshold
        mid = (lo + hi) // 2
        # Get the candidate threshold at the midpoint
        threshold = candidate_thresholds[mid]
        # Build candidate clusters using the current threshold and get the connected components
        _, components = build_candidate_clusters(edges_df, weight_threshold=threshold)
        # Find the size of the largest connected component
        largest = max((len(c) for c in components), default=0)
        # Compare the size of the largest component to the maximum allowed size
        if largest <= max_component_size:
            best = threshold
            hi = mid - 1  # try an even smaller (less strict) threshold
        else:
            lo = mid + 1

    return best

def run_pipeline(
    tier: str,
    mention_deliberate_threshold: int = 3,
    cutoff_percentile: float = 0.998,
    is_coordinated_threshold: float = 0.15,
):
    """
    Run the full pipeline (extract keys -> weighted edges -> cutoff-tuned
    clusters -> content similarity -> scoring -> results.json) against a
    given tier ("dev" or "eval"), using parameters already calibrated on dev.
    """
    
    # Set up paths and load data
    data_dir = ROOT / "data" / tier
    out_dir = ROOT / "outputs" / "data" / tier
    out_dir.mkdir(parents=True, exist_ok=True)

    posts_df = pd.read_json(data_dir / "posts.jsonl", lines=True)
    posts_df["created_at"] = pd.to_datetime(posts_df["created_at"])

    table = pq.read_table(data_dir / "embeddings.parquet")
    emb_df = table.to_pandas()

    # Extract co-activity keys and save to CSV
    coactivity_df = extract_coactivity_keys(posts_df)
    coactivity_df.to_csv(out_dir / "coactivity_keys.csv", index=False)

    # Build weighted edges from co-activity keys and save to CSV
    edges = build_weighted_edges(coactivity_df, mention_deliberate_threshold=mention_deliberate_threshold)
    edges.to_csv(out_dir / "coactivity_edges.csv", index=False)
    print(f"[{tier}] {edges.shape[0]} edges")
    print(edges["weight"].describe())

    # Find the adaptive cutoff threshold for edge weights to limit the largest component size
    operating_cutoff = find_adaptive_cutoff(edges, max_component_size=15)
    print(f"[{tier}] operating cutoff at {cutoff_percentile} percentile: {operating_cutoff:.3f}")

    # Remove any existing cluster inspection file to start fresh
    inspection_path = out_dir / "cluster_inspection.jsonl"
    if inspection_path.exists():
        inspection_path.unlink()

    # Build candidate clusters using the adaptive cutoff and summarize their sizes
    _, components = build_candidate_clusters(edges, weight_threshold=operating_cutoff)
    summarize_component_sizes(components)
    
    print(f"[{tier}] adaptive cutoff: {operating_cutoff:.3f}")
    print(f"[{tier}] {len(components)} candidate clusters")
    summarize_component_sizes(components)

    # Run content similarity inspection for each candidate cluster and save the results
    for i, component in enumerate(sorted(components, key=len, reverse=True)):
        print(f"[{tier}] Component {i + 1}: Size = {len(component)}")
        check_cluster_content_similarity(
            component, posts_df, emb_df,
            cluster_label=f"component_{i + 1}",
            output_path=inspection_path,
        )

    # Load the inspection records and build the final cluster scores, saving to CSV
    inspection_records = load_inspection_records(inspection_path)
    # Build the final cluster scores based on structural and content scores
    score_df = build_cluster_score(components, edges, inspection_records)
    # Save the cluster scores to a CSV file for further analysis or reporting
    score_df.to_csv(out_dir / "cluster_scores.csv", index=False)
    # Save the final results in JSON format, indicating which clusters are considered coordinated based on the threshold
    results = build_results_json(
        score_df, inspection_records,
        threshold=is_coordinated_threshold,
        output_path=str(out_dir / "results.json"),
    )
    return score_df, inspection_records, results, coactivity_df, posts_df, emb_df, edges, operating_cutoff

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["dev", "eval"], default="dev")
    args = parser.parse_args()

    score_df, inspection_records, results, coactivity_df, posts_df, emb_df, edges, operating_cutoff = run_pipeline(args.tier, is_coordinated_threshold=0.10)
    print(score_df.head(10))
    
   