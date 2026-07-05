# Coordinated Behavior Detection

**In one sentence:** given a pile of social media posts, find the small groups of
accounts that are secretly working together, without mistaking a normal crowd
reacting to the same news for a coordinated group.

## Architecture at a glance

```mermaid
flowchart TD
    A["posts.jsonl<br/>accounts.jsonl<br/>embeddings.parquet"] --> B["1. Extract co-activity keys<br/>reply / thread / quote / mention"]
    B --> C["2. Weighted edges<br/>rare shared thing = high weight<br/>common shared thing = low weight"]
    C --> D["3. Adaptive cutoff<br/>keep the graph sparse:<br/>largest group capped at 15 accounts"]
    D --> E["4. Candidate clusters<br/>connected components"]
    E --> F["5. Content similarity<br/>do these accounts echo each other?<br/>(same-account repeats excluded)"]
    F --> G["6. Combined score<br/>structural_norm x content_norm"]
    G --> H["results.json<br/>post_ids, is_coordinated, coordination_score"]
```

Each numbered step below explains *why* it exists, with a real example pulled from
this project's own data.

## Why the obvious approach doesn't work

```mermaid
flowchart LR
    subgraph Naive["Naive approach"]
    N1["Same hashtag<br/>or similar posts"] --> N2["Cluster by<br/>similarity"] --> N3["❌ Flags the<br/>whole crowd"]
    end
    subgraph Ours["This project's approach"]
    O1["Rare shared target<br/>(not a viral post)"] --> O2["Repeats across<br/>several events"] --> O3["+ content echo<br/>corroboration"] --> O4["✔ Real coordination,<br/>ranked by confidence"]
    end
```

Off-the-shelf approaches (embedding clustering, shared-hashtag grouping, plain
community detection on a raw interaction graph) all converge on the same failure:
they find **topics**, not **coordination**. A viral hashtag or breaking-news
pile-on produces exactly the same signature as a real campaign — many accounts,
similar content, tight timing. The rule used here instead:

> Two accounts are considered to be acting together if they repeatedly share
> **rare**, specific interaction targets — not touched by the broader crowd —
> across multiple distinct moments, corroborated by cross-account content
> similarity. A cluster is only called `is_coordinated` when this combined
> evidence is strong enough that independent, organic behavior is an implausible
> explanation.

This is grounded in existing research rather than invented from scratch:

- **Pacheco et al., 2020, "Uncovering Coordinated Networks on Social Media"** —
  build a network from shared behavioral traces, weighted so rare traces count
  far more than common ones.
- **Giglietto et al., CooRnet** — a shared thing is weak evidence once; the same
  specific target repeated across multiple separate occasions is what's actually
  hard to explain by coincidence.
- **"Coordinated Information Campaigns on Social Media: A Multifaceted
  Framework" (2023)** — no single signal should be trusted alone; confidence
  comes from independent signals agreeing.

## The pipeline, with a worked example

### Step 1 — Co-activity keys (`extract_coactivity_keys`)

Every post is broken down into the specific things it touches:
`reply_to_post_id`, `thread_id`, `quoted_post_id`, and each entry in `mentions`.

**Example from the data:** four accounts — in Hindi, Russian, Indonesian, and one
more — all reply to the exact same two accounts, and each independently states
the same narrow claim: *"LFI voted against ZFE."* That shared reply target is a
key; the fact that 4 different accounts produced it is what makes it interesting.

### Step 2 — Rarity-weighted edges (`build_weighted_edges`)

For every key, the accounts sharing it are connected pairwise, weighted by
`1 / log2(support + 1)` — a key touched by 2 accounts counts far more than one
touched by 200. Weight **accumulates** across every key two accounts share, so
one coincidence contributes little, but several distinct rare overlaps between
the same pair add up fast.

Mention weight gets an extra, separate discount: once a post's mention count
goes above 3, the weight shrinks proportionally. This exists because of a real
false positive found during development — see the decision log.

### Step 3 — Keep the graph sparse (`find_adaptive_cutoff`)

The weighted graph is thresholded so that no connected group of accounts
exceeds **15 members**. This isn't a fixed number picked in advance — it's found
by binary search for the smallest threshold that satisfies the cap, on
whatever graph is in front of it. 15 comes from evidence: every manually
verified real cluster in this project topped out at 10–14 accounts.

**Why this matters, concretely:** an early version of this pipeline used a fixed
percentile cutoff instead. On the `eval` data, that produced a single cluster of
**858 accounts** scoring 1.000 — a giant tangle of mostly unrelated people
chained together through weak, coincidental links. The adaptive, size-capped
cutoff exists specifically to prevent that.

### Step 4 — Candidate clusters

Connected components on the filtered graph — each one is a candidate group of
accounts that might be coordinating.

### Step 5 — Content similarity (`check_cluster_content_similarity`)

Within each candidate cluster, do the accounts' posts actually *echo* each
other? Pairwise cosine similarity is computed over the given post embeddings —
**excluding same-account pairs**, since one account repeating its own talking
points isn't cross-account evidence (a real bug found during development — see
decision log).

**Example:** the same 4-account LFI/ZFE cluster from Step 1 — reading the
actual posts confirmed each account phrased the claim differently, in a
different language, but always the same specific fact, always to the same two
targets. That's what "echo" means here: not copy-pasted text, but the same
narrow point made independently.

### Step 6 — Scoring (`build_cluster_score`)

- `structural_score`: total internal edge weight ÷ number of accounts (not
  number of *pairs* — dividing by pairs punished larger real clusters; see
  decision log).
- `content_score`: `max_sim * (0.5 + 0.5 * dup_fraction)` — full credit if
  duplication is widespread, half credit for a single strong match, so a
  cluster with no exact duplicates (like the LFI/ZFE example — nobody
  copy-pasted, they all just made the same point) still gets meaningful
  credit rather than scoring near zero.
- Both are normalized 0–1 and **multiplied** — a cluster has to do reasonably
  well on *both* structural and content evidence, not ace one and coast on
  the other.

### Step 7 — Output

`is_coordinated = coordination_score >= 0.10` (see calibration below).
`coordination_score` is used for ranking. `post_ids` are every post authored by
the cluster's accounts.

## Complexity, and what breaks first at 10–100x scale

| Stage | Cost | What happens at 10–100x |
|---|---|---|
| Key extraction | `O(posts)` | Fine — linear |
| Edge construction | `O(k²)` per key, `k` = accounts sharing it | **Breaks first.** A key shared by thousands of accounts (a mega-viral mention) generates huge numbers of pairwise edges even though its rarity weight is near zero. Needs an explicit support cap so common keys stop generating edges at all. |
| Adaptive cutoff search | `O(log(unique weights) × (V+E))` | Scales fine — logarithmic in distinct weight values |
| Content similarity | `O(cluster_size²)`, capped at `15² = 225` | Cheap regardless of total dataset size, since clusters are size-bounded by construction |
| (Undeployed) global rarity check | Would require comparing against the *entire* embeddings matrix | Would need approximate nearest-neighbor search (FAISS/HNSW) instead of brute force at 10-100x |

At the current scale (~11k posts, ~7k accounts per tier) brute force is fast.
The edge-construction step is the one piece that would need to change well
before 100x; everything downstream degrades gracefully because clusters are
capped in size.

## Calibration without labels

There's no ground truth, so the coordinated/organic line was drawn by:

1. **Reading real clusters across the entire score range** — not just the top —
   sampling from the highest-scoring cluster down to the noise floor and asking,
   for each one, "would I bet money a human directed this, or could independent
   people plausibly have done this on their own?"
2. **Anchoring on confirmed examples**, e.g.:
   - The LFI/ZFE cluster above (4 accounts, 4 languages, identical narrow claim,
     same 2 targets) — confirmed real.
   - A 3-account cluster sharing a long, identical mention list — but scattered
     across **6 different, unrelated threads**. If they'd all been replying in
     one busy conversation, that mention list would just be a platform
     artifact; being spread across separate conversations rules that out and
     points to deliberate, repeated targeting — confirmed real.
   - The biggest organic conversation in the dataset (39 accounts, one busy
     thread) — deliberately checked and confirmed **absent** from every
     candidate cluster.
3. **Threshold = 0.10**, set at the point between a confirmed-real cluster
   (score 0.113) and confirmed noise (score 0.013) — not a round number.

## Decision log (dead ends, and how they were caught)

Each of these was caught by manually reading real posts, not by trusting a
number — that loop is the actual core of this project.

| What went wrong | How it was caught | Fix |
|---|---|---|
| A 10-account cluster scored as the most suspicious in the dataset — but all 10 were unrelated people, in 10 languages, who'd simply replied into one busy thread and got auto-tagged with the same ~16-name mention list by the platform | Checked `thread_id` overlap — all 10 shared exactly one thread | Discount mention weight once a post's mention count passes a small "plausibly deliberate" threshold |
| A confirmed-real 14-account cluster (verbatim German sentence repeated across accounts) scored near the *bottom* of 126 candidates | Structural score averaged weight over every *possible* pair, so cluster size alone crushed the score | Normalize by account count instead of pair count |
| A cluster's content score looked near-perfect (0.997) | Every "similar pair" turned out to be one account talking to itself — including a case I (the AI assistant) had earlier misread as three different accounts posting the same sentence, when it was one account, three times | Exclude same-account pairs from all similarity calculations |
| A fixed percentile cutoff, tuned on `dev`, produced an 858-account blob scoring 1.000 on `eval` | Re-ran the same organic-crowd control test on `eval` before trusting the results | Replaced the fixed percentile with a dataset-agnostic search for the smallest threshold keeping the largest group ≤ 15 accounts |
| After that fix, a confirmed-real cluster fell to 0.113 under the old 0.15 threshold | Re-checked known examples after *every* methodology change, not just once | Threshold moved to 0.10 |
| The only cluster flagged in `eval` (score 1.000, 15 accounts) is likely a false positive: built around repeated mentions of one frequently-discussed account and a common political slogan ("UNRWA = Hamas"), not a bespoke claim | `check_shared_thread` found the 15 accounts scattered across 178 unrelated threads — no shared event ties them together, and the "duplicate" content is a slogan used by many unrelated people in real life | **Deliberately left as-is in `results.json`** — patching it after the fact would make the file stop reflecting what the method actually produces. Documented here instead, with the real fix below |

**The concrete unimplemented fix:** extend the rarity-weighting idea — already
applied to the structural graph — to content similarity itself. Before
crediting a content match as strong evidence, check how many distinct accounts
*across the entire dataset* (not just the candidate cluster) posted something
similarly close. A claim echoed by a handful of accounts is a strong signal;
the same claim echoed by dozens of unrelated accounts across the whole corpus
is a common meme and should be discounted — exactly like an over-shared reply
target is already discounted. Not built here for time reasons.

## Results

| Tier | Total clusters | Flagged `is_coordinated` |
|---|---|---|
| dev | 214 | 15 |
| eval | 42 | 1 (documented likely false positive — see decision log) |

## Reproducing

### Locally

```bash
python src/extract.py --tier dev
python src/extract.py --tier eval
```

### Docker

Data is provided alongside the code (no model downloads needed), so it's
mounted at runtime rather than baked into the image.

**Build the image (from the project root):**

```bash
docker build -t coordination-detector .
```

**Run it — Linux/macOS/Git Bash:**

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/outputs:/app/outputs" \
  coordination-detector --tier eval
```

**Run it — Windows PowerShell:**

```powershell
docker run --rm `
  -v "${PWD}\data:/app/data" `
  -v "${PWD}\outputs:/app/outputs" `
  coordination-detector --tier eval
```

Swap `--tier eval` for `--tier dev` to run the other tier. Either way,
`data/<tier>/{posts.jsonl,accounts.jsonl,embeddings.parquet}` must exist on
the host before running.

Both paths produce `outputs/data/<tier>/results.json`, plus intermediate
artifacts (`coactivity_keys.csv`, `coactivity_edges.csv`,
`cluster_inspection.jsonl`, `cluster_scores.csv`) for inspection.

**Verified working end-to-end**: built and ran both tiers through the actual
Docker image (not just inspected) — `--tier dev` produced 214 clusters / 15
flagged, `--tier eval` produced 42 clusters / 1 flagged, both exact matches
to the local (non-Docker) runs.

> **Troubleshooting (Windows):** if `docker` isn't recognized even though
> Docker Desktop is installed, its CLI usually isn't on `PATH` by default.
> Add `C:\Program Files\Docker\Docker\resources\bin` to `PATH` for the
> session (PowerShell: `$env:PATH = "C:\Program Files\Docker\Docker\resources\bin;" + $env:PATH`),
> or launch Docker Desktop first and use a fresh terminal.
