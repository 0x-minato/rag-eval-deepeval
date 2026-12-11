# Retriever Evaluation Notes

## 1. How a Retriever Fails

A retriever tries to find relevant chunks from a knowledge base for a query.

It can fail in several ways:

- **Miss / false negative:** A relevant chunk exists, but the retriever does not return it.
- **Noise / false positive:** The retriever returns an irrelevant chunk.
- **Ranking failure:** It returns relevant chunks, but places them below irrelevant chunks.
- **Incomplete chunk:** The relevant chunk is returned, but it contains only part of the required information.
- **Chunk-boundary failure:** A fact is split across chunks, so no individual chunk contains enough context.
- **Query mismatch:** The query and relevant document use different terminology.
- **Metadata/filter failure:** A filter removes the relevant document or metadata is not used correctly.

Example:

```text
Relevant documents: [D1, D2]
Retrieved top-3:     [D1, X, Y]
```

- D2 is a **miss**.
- X and Y are **noise**.
- Recall is incomplete because D2 was missed.
- Precision is low because only one of three retrieved documents is relevant.

---

## 2. Miss, Noise, Recall, and Precision

### Recall

Recall asks:

> “Did the retriever find all the relevant documents?”

```text
Recall = Relevant documents retrieved / All relevant documents
```

In classification terms:

```text
Recall = TP / (TP + FN)
```

- **TP:** relevant document retrieved
- **FN:** relevant document missed

A recall of `1.0` means no relevant document was missed.

### Precision

Precision asks:

> “How much of what the retriever returned was actually relevant?”

```text
Precision = Relevant documents retrieved / All documents retrieved
```

In classification terms:

```text
Precision = TP / (TP + FP)
```

- **TP:** relevant document retrieved
- **FP:** irrelevant document retrieved

A precision of `1.0` means every returned document was relevant.

### Recall@k and Precision@k

For a fixed `k`:

```text
Recall@k = Relevant documents in top-k / All relevant documents
Precision@k = Relevant documents in top-k / k
```

Example:

```text
Relevant documents: D1, D2
Retrieved top-5: [D1, X, Y, Z, W]
```

```text
Recall@5 = 1 / 2 = 0.50
Precision@5 = 1 / 5 = 0.20
```

If the retriever returns `[D1, D2, X, Y, Z]`:

```text
Recall@5 = 2 / 2 = 1.00
Precision@5 = 2 / 5 = 0.40
```

For a dataset, calculate each query's score and average the scores.

---

## 3. Precision–Recall Trade-off When Increasing k

Increasing `k` usually increases the chance of finding more relevant documents.

However, additional documents are usually less relevant, so precision tends to decrease.

Example:

```text
Top-3: [D1, D2, X]
Top-5: [D1, D2, X, Y, Z]
```

```text
Precision@3 = 2/3 = 0.67
Precision@5 = 2/5 = 0.40
```

Recall may stay the same or increase:

```text
Recall@3 = 2/2 = 1.0
Recall@5 = 2/2 = 1.0
```

In this example, increasing `k` did not improve recall because both relevant documents were already present. It only added noise and lowered precision.

Important distinction:

- Increasing `k` can improve recall.
- It does not guarantee improved recall.
- It generally lowers precision.
- A good reranker can reduce this trade-off by placing relevant chunks before irrelevant ones.

---

## 4. Reference-Based vs Reference-Free Evaluation

### Reference-based evaluation

A reference-based evaluation has a predefined correct answer or reference.

Example:

```json
{
  "query": "What is recall?",
  "ideal_answer": "Recall measures how many relevant documents were retrieved."
}
```

The output is compared against `ideal_answer`.

Advantages:

- More objective
- Easier to measure correctness and completeness
- Useful for regression testing

Disadvantages:

- References may be incomplete or overly specific.
- Multiple valid answers may exist.
- Writing and maintaining goldens takes effort.

The current golden set contains `ideal_answer`, so these scripts perform reference-based evaluation.

### Reference-free evaluation

Reference-free evaluation has no predefined correct answer.

It judges outputs using the query, context, and a rubric.

Examples:

- “Is this chunk relevant to this query?”
- “Is the answer grounded in the retrieved context?”
- “Does the answer address the query?”

Advantages:

- Does not require ideal answers
- Useful for live production traffic
- More flexible

Disadvantages:

- The judge has no canonical truth.
- Scores can be subjective.
- Judge errors and prompt biases are harder to detect.

The current `ContextualRecallMetric` and `ContextualPrecisionMetric` are reference-based because they use `expected_output`.

---

## 5. Recall@k vs DeepEval Contextual Recall

### Recall@k

Recall@k requires a known set of relevant documents:

```text
Recall@k = Retrieved relevant documents / All relevant documents
```

It is deterministic and exact when document labels are available.

Example:

```text
Relevant IDs: [D1, D2]
Retrieved IDs: [D1, X, Y]
Recall@3 = 1/2 = 0.5
```

This method requires:

- Relevant document IDs
- Stable chunk IDs
- A correct relevance label for every query

### DeepEval Contextual Recall

DeepEval's `ContextualRecallMetric` does not require a labeled relevant-document set.

Instead, it:

1. Splits `expected_output` into statements.
2. Asks an LLM whether each statement is attributable to any retrieved chunk.
3. Calculates:

```text
Contextual Recall =
    Attributable statements / Total statements
```

Example:

```text
Expected answer statements:
1. RAG has a retriever.
2. RAG has a generator.
3. The retriever fetches context.
4. The generator answers from context.

Retrieved context supports statements 1, 2, and 4.
```

```text
Contextual Recall = 3/4 = 0.75
```

### Why DeepEval uses contextual recall

DeepEval contextual recall is useful because:

- Relevant chunk IDs are often unavailable.
- Chunk IDs can change after re-chunking.
- A fact may be supported by several chunks.
- A chunk may be relevant even if it was not manually labeled.
- It evaluates whether the ideal answer's facts were present in the retrieved context.

The trade-off is that it is LLM-judged and therefore less deterministic than recall@k.

If exact relevant chunk labels exist, recall@k is preferable because it is auditable and deterministic. Contextual recall is useful when only an ideal answer is available.

---

## 6. LLM-as-Judge Recall and Precision

### Contextual recall calculation

The LLM judge receives:

- `input`
- `expected_output`
- `retrieval_context`

It extracts statements from `expected_output`.

For each statement, it returns a verdict:

```text
Statement 1: attributable = yes
Statement 2: attributable = yes
Statement 3: attributable = no
Statement 4: attributable = yes
```

Then:

```text
Contextual Recall = 3/4 = 0.75
```

The metric uses `expected_output`, not `actual_output`, because recall measures whether the retriever found everything needed for the ideal answer.

### Contextual precision calculation

Contextual precision is a ranking metric.

The judge examines every retrieved node and decides whether it is useful for arriving at the expected answer.

For a retrieved list:

```text
[R, I, R]
```

The relevance labels are:

```text
r1 = 1
r2 = 0
r3 = 1
```

DeepEval uses weighted cumulative precision:

```text
WCP =
  1 / (# relevant nodes)
  × Σ[
      (Relevant nodes seen up to position k / k) × r_k
    ]
```

For `[R, I, R]`:

```text
k=1: (1/1) × 1 = 1.0
k=2: (1/2) × 0 = 0.0
k=3: (2/3) × 1 = 0.667
```

```text
WCP = (1.0 + 0 + 0.667) / 2 = 0.833
```

This metric rewards relevant chunks appearing early.

For `[I, R, R]`:

```text
WCP = (0 + 0.5 + 0.667) / 2 = 0.583
```

The same chunks in a worse order receive a lower score.

This makes contextual precision useful for evaluating rerankers.

---

## 7. Explanation of the Evaluation Files

### [eval_retriever.py](../evals/eval_retriever.py)

This script:

1. Loads the golden JSON through `load_goldens()`.
2. Runs an injected retriever for every query.
3. Converts retrieved `Document` objects into page-content strings.
4. Builds an `LLMTestCase` for each golden:

```python
LLMTestCase(
    input=g["query"],
    expected_output=g["ideal_answer"],
    retrieval_context=retrieval_context,
    actual_output="(generator not evaluated in this run)",
)
```

5. Runs:

- `ContextualRecallMetric`
- `ContextualPrecisionMetric`

6. Uses a threshold of `0.7`.
7. Returns a per-metric summary through `summarize_by_metric()`.

The placeholder `actual_output` is acceptable because these metrics evaluate retrieval, not generation.

The `run(retriever)` function allows another retriever to be injected. `run_local()` currently uses `RerankingRetriever()`.

Configuration mismatches:

- The hyperparameter says `"retriever": "reranker"`, but this label does not enforce anything.
- The hyperparameter says `"top_k": 3`, but `RerankingRetriever()` defaults to `top_k=5`.
- The hyperparameter top-k is metadata only; it does not change the actual retriever.

Therefore, the actual retriever is returning five documents while the report claims three.

### [eval_retriever_with_reranker.py](../evals/eval_retriever_with_reranker.py)

This script is a standalone reranker evaluation.

It:

1. Loads the golden JSON directly.
2. Creates `RerankingRetriever()` with default settings:
   - `fetch_k=10`
   - `top_k=5`
3. Runs the retriever for every query.
4. Builds test cases.
5. Runs contextual recall and contextual precision.
6. Calls `evaluate()` directly without the shared summary harness.

Configuration mismatches:

- Hyperparameters say `"retriever": "base_k5"`, but the actual object is `RerankingRetriever`.
- Hyperparameters say `"embedding_model": "text-embedding-3-small"`, but [src/retriever.py](../src/retriever.py) actually creates `text-embedding-3-large`.
- The judge model is `gpt-4.1-mini`, while [eval_retriever.py](../evals/eval_retriever.py) uses `gpt-4o-mini`.

The two scripts are not directly comparable without making their judge model and configuration identical.

### [reranker.py](../src/reranker.py)

`RerankingRetriever` performs two stages:

1. **Candidate retrieval**

```python
candidates = store.similarity_search(query, k=self.fetch_k)
```

It asks the vector database for ten candidates by default.

2. **Cross-encoder reranking**

```python
scores = self.reranker.predict(
    [(query, doc.page_content) for doc in candidates]
)
```

The cross encoder evaluates each query–chunk pair together.

3. **Final selection**

```python
ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
return [doc for doc, _ in ranked[: self.top_k]]
```

It keeps the best five by default.

The reranker can improve precision and ranking, but it cannot recover a relevant document that was not among the ten candidates.

Therefore:

```text
fetch_k controls candidate recall
top_k controls final context size and precision
reranker controls ranking quality
```

---

## 8. Ways to Improve Both Recall and Precision

### 1. Increase candidate recall without increasing final top-k

Use:

```python
RerankingRetriever(fetch_k=20, top_k=5)
```

This gives the reranker more candidates while keeping the final context at five documents.

The reranker can remove irrelevant candidates and keep useful ones.

A useful sweep is:

```text
fetch_k: 10, 20, 30
top_k: 3, 5
```

### 2. Improve base retrieval

Try:

- Dense + lexical hybrid retrieval
- Query rewriting
- Multi-query retrieval
- Synonym or terminology expansion
- Metadata filtering
- Better embedding model
- Domain-specific embeddings

These methods can improve candidate recall.

### 3. Improve reranking

Try:

- A stronger cross encoder
- Domain-specific reranking
- Query-aware scoring
- Better reranker prompts or models

A reranker improves precision by placing relevant chunks first, but cannot recover missing candidates.

### 4. Tune chunking

Experiment with:

- Smaller chunks for more precise matching
- Larger chunks for preserved context
- More overlap for facts split across boundaries
- Parent-child retrieval, where small chunks retrieve and larger parent chunks provide context

The current chunk size is 1000 with 150-token overlap.

### 5. Improve the golden set

For contextual recall:

- Keep ideal answers concise and factual.
- Avoid excessive optional details.
- Ensure the answer is actually present in the knowledge base.
- Avoid ambiguous or multi-part questions.

For exact recall@k:

- Preserve source/chunk metadata.
- Define relevant chunk IDs or session IDs.
- Avoid using only session-level labels when chunk-level relevance is required.

### 6. Make evaluation runs comparable

Use the same:

- Golden set
- Judge model
- Judge prompt/eval mode
- Threshold
- Chunking settings
- Embedding model
- `fetch_k`
- `top_k`

For example, configure the actual retriever explicitly:

```python
RerankingRetriever(fetch_k=20, top_k=5)
```

and record those exact values in hyperparameters.

Do not compare `gpt-4o-mini` and `gpt-4.1-mini` results as though they are the same judge.

### 7. Use both metrics together

- Low contextual recall: relevant information is missing.
- Low contextual precision: the returned context contains noise or bad ranking.
- High recall but low precision: the retriever finds relevant chunks but also returns too much noise.
- High precision but low recall: the retriever is selective but misses relevant chunks.

The best strategy is usually:

```text
Over-retrieve candidates
→ Rerank them
→ Keep only the most useful top-k
```

That is the core approach used by `RerankingRetriever`.