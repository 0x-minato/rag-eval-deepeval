# RAG Pipeline Evaluation Notes

## 1. The RAG Triad

The RAG triad evaluates three different parts of a RAG pipeline:

```text
Query
  -> Retrieved context
  -> Generated answer
```

The three metrics are:

1. **Contextual relevancy:** Is the retrieved context relevant to the query?
2. **Faithfulness:** Is the generated answer supported by the retrieved context?
3. **Answer relevancy:** Does the generated answer address the query?

They answer different questions and should not be treated as substitutes.

### Contextual relevancy

Contextual relevancy evaluates the retriever's returned context.

It asks:

> “How much of the retrieved context is relevant to this query?”

It is a signal-to-noise metric for retrieval:

```text
Contextual Relevancy =
    Relevant statements in retrieval_context /
    Total statements in retrieval_context
```

A high score means the returned context contains mostly query-relevant material.

A low score means the context contains substantial noise, even if it also contains some useful material.

### Faithfulness

Faithfulness evaluates the generator's claims.

It asks:

> “Are the claims in the generated answer supported by the retrieved context?”

It compares:

```text
actual_output -> retrieval_context
```

The metric extracts claims from the generated answer and checks whether each claim is supported by the context.

```text
Faithfulness =
    Supported claims / Total claims
```

A high faithfulness score means the answer is grounded in the retrieved context.

A low faithfulness score means the generator added unsupported claims or contradicted the context.

### Answer relevancy

Answer relevancy evaluates whether the generated answer addresses the user's query.

It asks:

> “Does the answer respond to the query?”

It compares:

```text
actual_output -> input
```

The metric extracts statements from the answer and checks whether each statement is relevant to the query.

```text
Answer Relevancy =
    Relevant answer statements / Total answer statements
```

A high answer relevancy score means the answer stays on topic and addresses the query.

A low score means the answer is off-topic, incomplete, vague, or contains unrelated statements.

### A useful comparison

```text
Contextual relevancy:
Is the retrieved context useful for the query?

Faithfulness:
Does the answer stay within the retrieved context?

Answer relevancy:
Does the answer actually address the query?
```

The metrics can fail independently:

```text
High contextual relevancy, low faithfulness:
The context is useful, but the generator makes unsupported claims.

High contextual relevancy, low answer relevancy:
The context is useful, but the generator gives an off-topic answer.

Low contextual relevancy, high faithfulness:
The answer is grounded, but the retrieved context contains a lot of noise.

High faithfulness, high answer relevancy:
The answer is both grounded and directly responsive.
```

---

## 2. Contextual Relevancy in More Detail

Contextual relevancy is different from contextual recall and contextual precision.

It does not ask whether all relevant documents were retrieved. It also does not primarily ask whether relevant documents are ranked first.

It asks:

> “What fraction of the returned context is relevant to the query?”

DeepEval's `ContextualRelevancyMetric` uses an LLM judge:

1. Extract statements from `retrieval_context`.
2. Compare each statement with `input`.
3. Mark each statement as relevant or irrelevant.
4. Calculate:

```text
Contextual Relevancy =
    Relevant statements / Total statements
```

Example:

```text
Query:
"What is online evaluation?"

Retrieved context statements:
1. Online evaluation runs on live production traffic.       -> relevant
2. It works without an answer key.                         -> relevant
3. Offline evaluation uses a golden dataset.               -> irrelevant
4. A model leaderboard can shortlist candidate models.     -> irrelevant
```

Then:

```text
Contextual Relevancy = 2 / 4 = 0.50
```

The same context can have:

- High contextual recall because the required facts are present
- High contextual precision because the relevant chunks are ranked first
- Low contextual relevancy because the retrieved chunks contain substantial irrelevant text

This distinction is important:

```text
Contextual recall:
Did the retriever find the required information?

Contextual precision:
Were relevant chunks ranked above irrelevant chunks?

Contextual relevancy:
How clean is the retrieved context as a whole?
```

Contextual relevancy is reference-free because it compares `retrieval_context` with `input`. It does not require `expected_output`.

---

## 3. Why Recall and Precision Can Be Good but Contextual Relevancy Is Low

Recall and precision can be good at the chunk or document level while contextual relevancy is low because of **noise inside each chunk**.

Suppose a retrieved chunk is labeled relevant because it contains the answer:

```text
Chunk D1:
- The required definition of online evaluation
- A long discussion of offline evaluation
- An unrelated example about model leaderboards
```

At the chunk level, D1 is considered relevant because it contains the required information. Therefore, it can contribute positively to recall and precision.

However, contextual relevancy extracts statements from the whole chunk and evaluates every statement against the query. The unrelated statements inside D1 are counted as noise.

For example:

```text
Statements in D1:
1. Online evaluation runs on live traffic.       -> relevant
2. It works without an answer key.               -> relevant
3. Offline evaluation uses a golden dataset.      -> irrelevant
4. Leaderboards shortlist models.                -> irrelevant
```

The chunk-level result may be:

```text
D1 is relevant -> recall/precision improve
```

But contextual relevancy is:

```text
2 relevant statements / 4 total statements = 0.50
```

This is the key difference:

```text
Recall and precision may operate at the document/chunk level.
Contextual relevancy operates at the statement level inside the context.
```

The same issue can occur when:

- A chunk starts with a useful paragraph and ends with unrelated text.
- A transcript chunk contains multiple topics.
- Chunk boundaries cut through a long discussion.
- A chunk includes navigation text, repeated explanations, or background material.
- A relevant chunk contains a large amount of tangential context.

Therefore, a retriever can find the right chunks and still return a noisy context.

This is why the fix may require more than improving retrieval ranking:

- Smaller chunks
- Less overlap
- Better chunk boundaries
- Parent-child retrieval
- Context filtering
- Removing irrelevant sentences
- Lowering `top_k`
- A stronger reranker or document-level filter

The goal is not only to retrieve a relevant chunk. The goal is to return context whose statements are mostly relevant to the query.

---

## 4. Explanation of [rag_pipeline.py](../src/rag_pipeline.py)

[rag_pipeline.py](../src/rag_pipeline.py) defines `RagPipeline`.

### Initialization

```python
class RagPipeline:
    def __init__(self, fetch_k=10, top_k=5):
        self.retriever = RerankingRetriever(
            fetch_k=fetch_k,
            top_k=top_k,
        )
```

The pipeline creates one `RerankingRetriever`.

The defaults are:

```text
fetch_k = 10
top_k = 5
```

This means:

1. The base retriever fetches ten candidates.
2. The reranker scores them.
3. The pipeline keeps the best five documents.

### Invocation

```python
def invoke(self, query: str) -> dict:
    docs = self.retriever.invoke(query)
    context = [doc.page_content for doc in docs]
    answer = generate(query, context)

    return {
        "query": query,
        "context": context,
        "answer": answer,
    }
```

The pipeline performs three steps:

1. **Retrieve**

```python
docs = self.retriever.invoke(query)
```

The reranking retriever returns the top five documents.

2. **Unpack**

```python
context = [doc.page_content for doc in docs]
```

The generator expects a list of strings, so the pipeline extracts each document's `page_content`.

3. **Generate**

```python
answer = generate(query, context)
```

The generator receives the query and retrieved context and returns an answer.

The returned dictionary contains all three legs needed for RAG triad evaluation:

```text
query
context
answer
```

The pipeline is traced with LangSmith:

```python
@traceable(run_type="chain", name="RagPipeline")
```

This allows the full pipeline invocation to be observed in LangSmith.

---

## 5. Explanation of [eval_rag_pipeline.py](../evals/eval_rag_pipeline.py)

[eval_rag_pipeline.py](../evals/eval_rag_pipeline.py) evaluates the full RAG pipeline in a live, end-to-end flow.

### Step 1: Load the golden queries

```python
GOLDEN_PATH = "goldens/faithfulness_dataset.json"
goldens = load_goldens(GOLDEN_PATH)
```

The script reuses the faithfulness dataset's queries.

It does not use `ideal_context` because the pipeline's retriever now supplies the context.

### Step 2: Run the injected pipeline

```python
result = rag.invoke(g["query"])
```

The pipeline performs:

```text
query -> retrieve -> rerank -> generate
```

The result contains:

```text
query
context
answer
```

### Step 3: Build an LLM test case

```python
LLMTestCase(
    input=g["query"],
    actual_output=result["answer"],
    retrieval_context=result["context"],
)
```

The test case contains:

- `input`: the query
- `actual_output`: the generated answer
- `retrieval_context`: the live context returned by the retriever

The script does not provide `expected_output`.

That is appropriate because the three triad metrics used here are reference-free:

- Contextual relevancy compares context to the query.
- Faithfulness compares the answer to the context.
- Answer relevancy compares the answer to the query.

### Step 4: Configure the triad metrics

```python
metrics = [
    ContextualRelevancyMetric(
        threshold=0.7,
        model="gpt-4o-mini",
        include_reason=True,
    ),
    FaithfulnessMetric(
        threshold=0.7,
        model="gpt-4o-mini",
        include_reason=True,
    ),
    AnswerRelevancyMetric(
        threshold=0.7,
        model="gpt-4o-mini",
        include_reason=True,
    ),
]
```

The threshold is `0.7`.

The judge model is `gpt-4o-mini`.

`include_reason=True` makes the evaluation explain why a metric passed or failed.

### Step 5: Evaluate and summarize

```python
result = evaluate(test_cases=test_cases, metrics=metrics)
return summarize_by_metric(result)
```

The script:

- Runs all three metrics on every test case
- Prints DeepEval's evaluation report
- Returns a per-metric summary
- Prints the summary when run directly

### Isolation versus end-to-end behavior

The pipeline evaluation is different from the generator-only evaluation:

```text
Generator evaluation:
Golden context -> generator -> answer

Pipeline evaluation:
Query -> retriever -> reranker -> generator -> answer
```

The pipeline evaluation can reveal:

- Retrieval context that is noisy
- A generator that ignores the context
- An answer that does not address the query
- A failure caused by the interaction between retrieval and generation

It cannot isolate the retriever and generator as cleanly as the separate component evaluations.

---

## 6. How to Diagnose a Low Triad Score

Use the metric results together:

### Low contextual relevancy only

The retriever is returning noisy context.

Likely fixes:

- Reduce `top_k`
- Improve reranking
- Use smaller chunks
- Improve chunk boundaries
- Filter context before generation

### Low faithfulness only

The generator is adding unsupported claims.

Likely fixes:

- Strengthen grounding instructions
- Require abstention when context is insufficient
- Use a lower-temperature model
- Improve prompt examples

### Low answer relevancy only

The generator is not directly answering the query.

Likely fixes:

- Require direct answers
- Address every part of a multi-part query
- Remove unrelated details
- Use query decomposition

### Low contextual relevancy and low faithfulness

The context is noisy and the generator is not reliably grounding its answer.

Fix retrieval context quality first, then inspect generator grounding.

### Low contextual relevancy and low answer relevancy

The pipeline may be retrieving context for the wrong topic or the generator may be drifting from the query.

Inspect the query, retrieved chunks, and generated answer together.

The metric reasons are especially important because they show:

- Which context statements were irrelevant
- Which answer claims were unsupported
- Which answer statements were off-topic