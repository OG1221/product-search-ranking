"""CPU semantic scoring for the existing ESCI candidate sets."""

import numpy as np
import pandas as pd


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "d83dd3760b5bfe921f2fe125446b17bf0b7eda8c"
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
MAX_TOKENS = 64
BATCH_SIZE = 64
RRF_K = 60
LOW_OVERLAP_LIMIT = 0.5


def semantic_scores(candidates):
    from huggingface_hub import hf_hub_download
    import onnxruntime as ort
    from tokenizers import Tokenizer

    model_path = hf_hub_download(MODEL_ID, MODEL_FILE, revision=MODEL_REVISION)
    tokenizer_path = hf_hub_download(MODEL_ID, "tokenizer.json", revision=MODEL_REVISION)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model_path, sess_options=options, providers=["CPUExecutionProvider"])
    input_keys = [node.name for node in session.get_inputs()]
    output_key = session.get_outputs()[0].name

    row_count = len(candidates)
    pair_texts = pd.concat([candidates["query"], candidates["product_title"]], ignore_index=True)
    codes, unique = pd.factorize(pair_texts)
    # Similar-length strings share a batch so the padding cost stays low.
    indices = sorted(range(len(unique)), key=lambda index: (len(unique[index]), index))
    embeddings = np.empty((len(unique), 384), dtype=np.float32)
    print(f"Encoding {len(unique):,} unique queries and titles.", flush=True)
    for begin in range(0, len(indices), BATCH_SIZE):
        batch = indices[begin:begin + BATCH_SIZE]
        encodings = tokenizer.encode_batch([unique[index] for index in batch])
        fields = {
            "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encodings], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encodings], dtype=np.int64),
        }
        hidden, = session.run([output_key], {key: fields[key] for key in input_keys})
        mask = fields["attention_mask"].astype(np.float32)
        pooled = np.einsum("btd,bt->bd", hidden, mask) / mask.sum(axis=1, keepdims=True)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        embeddings[batch] = pooled / np.maximum(norms, 1e-12)
        if begin % (BATCH_SIZE * 250) == 0:
            print(f"Encoded {min(begin + len(batch), len(unique)):,}/{len(unique):,} texts.", flush=True)

    scores = np.empty(row_count, dtype=np.float32)
    for begin in range(0, row_count, 8192):
        end = min(begin + 8192, row_count)
        query = embeddings[codes[begin:end]]
        title = embeddings[codes[row_count + begin:row_count + end]]
        scores[begin:end] = np.einsum("bd,bd->b", query, title)
    return scores


def reciprocal_rank_fusion(query_ids, first, second):
    fused = np.zeros(len(query_ids), dtype=float)
    for scores in (first, second):
        rank = pd.Series(np.asarray(scores), index=query_ids.index).groupby(query_ids).rank(
            method="average", ascending=False)
        fused += 1 / (RRF_K + rank.to_numpy())
    return fused


def overlap_slices(candidates, coverage):
    exact = candidates["esci_label"].eq("E")
    best_coverage = coverage.loc[exact].groupby(candidates.loc[exact, "query_id"]).max()
    low_overlap = best_coverage.index[best_coverage.le(LOW_OVERLAP_LIMIT)]
    high_overlap = best_coverage.index[best_coverage.gt(LOW_OVERLAP_LIMIT)]
    return {
        "low_overlap": candidates["query_id"].isin(low_overlap).to_numpy(),
        "higher_overlap": candidates["query_id"].isin(high_overlap).to_numpy(),
    }
