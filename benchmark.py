"""Benchmark product rerankers on the US slice of Amazon ESCI Task 1."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.request import urlretrieve

import numpy as np
import pandas as pd


BASE_URL = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/"
FILES = {kind: f"shopping_queries_dataset_{kind}.parquet" for kind in ("examples", "products")}
SHA256 = {
    "examples": "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
    "products": "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
}
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
FEATURES = ["coverage", "bm25", "jaccard", "phrase_match", "title_length", "query_length"]
DISCOUNT = 1 / np.log2(np.arange(2, 12))


def tokenize(text):
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def get_dataset(directory, download):
    paths = {kind: directory / filename for kind, filename in FILES.items()}
    for kind, path in paths.items():
        if not path.is_file() and download:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".part")
            urlretrieve(BASE_URL + path.name, temporary)
            with temporary.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256[kind]:
                    raise ValueError(f"Download checksum mismatch for {path.name}.")
            temporary.replace(path)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Use --download or supply --data-dir.")

    examples = pd.read_parquet(paths["examples"], columns=[
        "query_id", "query", "product_id", "product_locale", "esci_label", "split"],
        filters=[("small_version", "==", 1), ("product_locale", "==", "us")])
    products = pd.read_parquet(paths["products"], columns=[
        "product_id", "product_locale", "product_title"],
        filters=[("product_locale", "==", "us")])
    pairs = examples.merge(products, how="left", on=["product_id", "product_locale"], validate="many_to_one")
    if pairs.empty or pairs[["query_id", "query", "product_id"]].isna().any().any():
        raise ValueError("Missing query or product identifiers.")
    if pairs.duplicated(["query_id", "product_id"]).any():
        raise ValueError("Duplicate query-product pairs.")
    pairs["gain"] = pairs["esci_label"].map(GAINS)
    if pairs["gain"].isna().any():
        raise ValueError("Unexpected relevance label.")
    missing_titles = int(pairs["product_title"].isna().sum())
    pairs["product_title"] = pairs["product_title"].fillna("")
    train = pairs.loc[pairs["split"].eq("train")].reset_index(drop=True)
    test = pairs.loc[pairs["split"].eq("test")].reset_index(drop=True)
    if train.empty or test.empty or set(train["query_id"]) & set(test["query_id"]):
        raise ValueError("Expected disjoint official train and test query IDs.")
    return train, test, missing_titles


def feature_frames(train, test):
    catalog = pd.concat([train, test]).drop_duplicates("product_id")
    titles = {product: tokenize(title) for product, title in
              catalog[["product_id", "product_title"]].itertuples(index=False, name=None)}
    counts_by_product = {product: Counter(title) for product, title in titles.items()}
    title_text = {product: " ".join(title) for product, title in titles.items()}
    training_ids = train["product_id"].unique()
    frequencies = Counter(term for product in training_ids for term in counts_by_product[product])
    size = len(training_ids)
    avg_length = max(1.0, sum(len(titles[product]) for product in training_ids) / size)
    idf = {term: math.log1p((size - df + 0.5) / (df + 0.5)) for term, df in frequencies.items()}
    unseen_idf = math.log1p((size + 0.5) / 0.5)

    def transform(frame):
        query_tokens = {query: tokenize(query) for query in frame["query"].unique()}
        query_sets = {query: set(words) for query, words in query_tokens.items()}
        query_text = {query: " ".join(words) for query, words in query_tokens.items()}
        rows = []
        for query, product in frame[["query", "product_id"]].itertuples(index=False, name=None):
            terms = query_sets[query]
            counts = counts_by_product[product]
            length = len(titles[product])
            matched = terms.intersection(counts)
            denominator = 1.2 * (0.25 + 0.75 * length / avg_length)
            bm25 = math.fsum(idf.get(term, unseen_idf) * 2.2 * counts[term] /
                             (counts[term] + denominator) for term in matched)
            phrase = bool(terms) and f" {query_text[query]} " in f" {title_text[product]} "
            rows.append((len(matched) / max(len(terms), 1), bm25,
                         len(matched) / max(len(terms) + len(counts) - len(matched), 1),
                         int(phrase), length, len(query_tokens[query])))
        return pd.DataFrame(rows, columns=FEATURES, index=frame.index)

    return transform(train), transform(test)


def evaluate(candidates, scores):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per candidate.")
    work = candidates[["query_id", "product_id", "gain"]].assign(score=scores)
    ranked = work.sort_values(["query_id", "score", "product_id"], ascending=[True, False, True])
    ideal = work.sort_values(["query_id", "gain", "product_id"], ascending=[True, False, True])

    def dcg(frame):
        position = frame.groupby("query_id", sort=False).cumcount().to_numpy()
        in_top = position < len(DISCOUNT)
        top = frame.loc[in_top]
        return top["gain"].mul(DISCOUNT[position[in_top]]).groupby(top["query_id"]).sum()

    ideal_scores = dcg(ideal)
    ndcg = dcg(ranked).div(ideal_scores.where(ideal_scores.gt(0))).fillna(0)
    top1 = ranked.drop_duplicates("query_id")["gain"].eq(GAINS["E"]).mean()
    return {"ndcg_at_10": float(ndcg.mean()), "exact_at_1": float(top1),
            "zero_ideal_queries": int(ideal_scores.eq(0).sum())}, ndcg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=Path("data"), type=Path)
    parser.add_argument("--output-dir", default=Path("results"), type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    args = parser.parse_args()
    if args.semantic and args.lexical_only:
        parser.error("--semantic and --lexical-only cannot be combined.")
    train, test, missing_titles = get_dataset(args.data_dir, args.download)
    print(f"Train: {len(train):,} pairs. Test: {len(test):,} pairs.", flush=True)
    train_features, test_features = feature_frames(train, test)
    predictions = {"word_overlap": test_features["coverage"], "bm25": test_features["bm25"]}
    if not args.lexical_only:
        from catboost import CatBoostRanker, Pool

        sorted_train = train.sort_values("query_id", kind="stable")
        pool = Pool(train_features.loc[sorted_train.index], sorted_train["gain"],
                    group_id=sorted_train["query_id"].astype(str), thread_count=4)
        ranker = CatBoostRanker(loss_function="PairLogit", iterations=350, depth=6,
                               learning_rate=0.1, random_seed=42, thread_count=4,
                               allow_writing_files=False, verbose=100)
        ranker.fit(pool)
        predictions["catboost_ranker"] = ranker.predict(test_features, thread_count=4)

    if args.semantic:
        from semantic import (LOW_OVERLAP_LIMIT, MAX_TOKENS, MODEL_FILE, MODEL_ID, MODEL_REVISION,
                              RRF_K, overlap_slices, reciprocal_rank_fusion, semantic_scores)

        dense = semantic_scores(test)
        predictions["minilm"] = dense
        for baseline in ("bm25", "catboost_ranker"):
            predictions[f"{baseline}_minilm_rrf"] = reciprocal_rank_fusion(
                test["query_id"], predictions[baseline], dense)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics, per_query = {}, {}
    for method, scores in predictions.items():
        metrics[method], per_query[method] = evaluate(test, scores)
    report = {
        "dataset": "Amazon ESCI Task 1, US locale, official split",
        "train": {"queries": int(train["query_id"].nunique()), "pairs": len(train)},
        "test": {"queries": int(test["query_id"].nunique()), "pairs": len(test)},
        "missing_titles": missing_titles,
        "overlapping_query_texts": len(set(train["query"].map(tokenize)) & set(test["query"].map(tokenize))),
        "metrics": metrics,
    }
    if args.semantic:
        report["semantic"] = {"model": MODEL_ID, "revision": MODEL_REVISION, "file": MODEL_FILE,
                              "max_tokens": MAX_TOKENS, "rrf_k": RRF_K,
                              "low_overlap_limit": LOW_OVERLAP_LIMIT}
        report["slices"] = {}
        for label, mask in overlap_slices(test, test_features["coverage"]).items():
            subset = test.loc[mask]
            if subset.empty:
                continue
            report["slices"][label] = {
                "queries": int(subset["query_id"].nunique()),
                "metrics": {method: evaluate(subset, np.asarray(scores)[mask])[0]
                            for method, scores in predictions.items()},
            }
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(per_query).rename_axis("query_id").to_csv(args.output_dir / "ndcg_by_query.csv")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
