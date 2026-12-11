# Generator Evaluation Notes

## 1. Generator Failures: Unfaithful Responses and Answer Irrelevance

A generator can fail even when the retriever has returned useful context.

The two main generator failures evaluated in this project are:

### Unfaithful response

An unfaithful response adds claims that are not supported by the retrieved context.

Example:

```text
Context:
"Online evaluation runs continuously on live production traffic."

Generated answer:
"Online evaluation runs continuously, costs nothing, and is always
more accurate than offline evaluation."
```

The first claim may be supported, but the remaining claims are not present in the context.

Faithfulness fails when the generator:

- Invents facts
- Adds outside knowledge
- Contradicts the context
- Over-generalizes a context statement
- Makes a claim that cannot be attributed to any context chunk

### Irrelevant answer

An irrelevant answer does not directly address the query.

Example:

```text
Query:
"What is online evaluation?"

Generated answer:
"Offline evaluation is useful because it uses a golden dataset."
```

The answer may be factually correct and grounded, but it does not answer the question.

Answer irrelevance fails when the generator:

- Answers a different question
- Gives only a partial answer to a multi-part query
- Adds substantial unrelated information
- Repeats context without answering the query
- Gives a vague or evasive response

Faithfulness and answer relevance are different dimensions:

```text
Faithful but irrelevant:
"Offline evaluation uses a golden dataset."
The answer is grounded, but it does not answer "What is online evaluation?"

Relevant but unfaithful:
"Online evaluation is always free."
It is related to the query, but the claim is unsupported.

Faithful and relevant:
"Online evaluation evaluates live production traffic after deployment."
```

---

## 2. How Faithfulness Is Calculated with an LLM Judge

Faithfulness asks:

> “Are the claims in the generated answer supported by the provided context?”

The DeepEval `FaithfulnessMetric` uses an LLM as a judge:

1. Extract claims from `actual_output`.
2. Compare each claim against `retrieval_context`.
3. Classify each claim as supported or unsupported.
4. Calculate:

```text
Faithfulness =
    Supported claims / Total claims
```

Example:

```text
Actual output:
"Online evaluation runs on live traffic. It is free. It requires no
human supervision."

Context:
"Online evaluation runs on live production traffic after deployment."
```

Judge verdicts:

```text
Claim 1: "Runs on live traffic"       -> supported
Claim 2: "It is free"                 -> unsupported
Claim 3: "Requires no human supervision" -> unsupported
```

Therefore:

```text
Faithfulness = 1 / 3 = 0.33
```

The judge should determine whether a claim is supported by the context, not whether it is true in the outside world.

### Golden context in this project

[eval_generator.py](../evals/eval_generator.py) loads `goldens/faithfulness_dataset.json`.

For every golden:

```python
context = g["ideal_context"]
answer = generate(g["query"], context)
```

The test case is then built as:

```python
LLMTestCase(
    input=g["query"],
    actual_output=answer,
    retrieval_context=context,
)
```

The `ideal_context` is a known-good, fixed context. It is used as `retrieval_context` for the faithfulness metric.

The current script deliberately does **not** provide `expected_output`.

That matters because:

- Faithfulness does not compare the answer to an ideal answer.
- Faithfulness compares the answer to the context.
- The golden context is evidence used for judging, but it is not a reference answer.

---

## 3. How Answer Relevancy Is Calculated with an LLM Judge

Answer relevancy asks:

> “Does the generated answer address the user's query?”

The DeepEval `AnswerRelevancyMetric` uses an LLM as a judge:

1. Extract statements from `actual_output`.
2. Compare each statement with `input`.
3. Classify each statement as relevant or irrelevant to the query.
4. Calculate:

```text
Answer Relevancy =
    Relevant statements / Total statements
```

Example:

```text
Query:
"What is online evaluation?"

Actual output:
"Online evaluation runs on live production traffic. It uses no answer
key. Offline evaluation uses a golden dataset."
```

Judge verdicts:

```text
"Runs on live production traffic" -> relevant
"Uses no answer key"              -> relevant
"Offline evaluation uses a golden dataset" -> irrelevant
```

Therefore:

```text
Answer Relevancy = 2 / 3 = 0.67
```

The metric does not need `expected_output` or `retrieval_context`. It primarily compares:

```text
input -> actual_output
```

An answer can be:

- Relevant but unfaithful
- Faithful but irrelevant
- Both relevant and faithful
- Neither relevant nor faithful

---

## 4. Reference-Based vs Reference-Free Evaluation

### Important correction to the requested premise

The current project does **not** make faithfulness reference-based in the DeepEval sense.

DeepEval's `FaithfulnessMetric` is reference-free with respect to an ideal answer:

- It does not read `expected_output`.
- It compares `actual_output` against `retrieval_context`.
- The current test case does not provide `expected_output`.

The `ideal_context` in the golden dataset is a known-good evidence source, but it is not an ideal answer.

The distinction is:

```text
Reference answer:
The expected output that the generated answer should match.

Evidence context:
The context against which claims are checked for support.
```

Faithfulness uses evidence context. Answer relevancy uses only the input and actual output.

### Why answer relevancy is reference-free

Answer relevancy has no canonical answer to compare against.

It asks whether the generated answer is relevant to the query, so the judge only needs:

- `input`
- `actual_output`

It does not need:

- `expected_output`
- `retrieval_context`

This makes answer relevancy reference-free.

### How to describe faithfulness accurately

There are two possible meanings of “reference”:

1. **Reference answer:** a predefined ideal answer
2. **Reference evidence:** a context or source used to verify claims

In the first sense, faithfulness is reference-free.

In the second sense, the context acts as reference evidence. This is why people sometimes casually describe faithfulness as “context-grounded” or “reference-based.”

For the current code and DeepEval taxonomy, the accurate statement is:

```text
Faithfulness is reference-free with respect to an expected answer,
but it is grounded in retrieval_context.

Answer relevancy is also reference-free because it compares
actual_output only with input.
```

---

## 5. Why Faithfulness Is Generally High

The generator in [generator.py](../src/generator.py) is designed to be faithfulness-first.

The prompt explicitly instructs the model to:

- Use only information present in the context
- Avoid outside knowledge
- Answer thoroughly from the context
- Avoid unrelated information
- Say exactly:

```text
I don't have enough information in the course material to answer that.
```

when the context is insufficient

The generator also uses:

```python
ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

The low temperature reduces randomness.

The evaluation script further isolates the generator:

```python
context = g["ideal_context"]
answer = generate(g["query"], context)
```

This means:

- The retriever is not involved.
- The context is known-good.
- A low faithfulness score is mainly the generator's fault.
- The generator is evaluated on context that is intended to contain the answer.

Faithfulness may therefore be high because:

- The prompt strongly emphasizes grounding.
- The model is instructed to abstain when context is insufficient.
- The context is a fixed, relevant golden context.
- The metric checks claim support, not whether every useful fact was included.
- The generator is not being tested against a noisy retriever.

Faithfulness is not automatically guaranteed. It can still fail when the generator:

- Misreads the context
- Makes an unsupported inference
- Adds an outside fact
- Overstates a qualified statement
- Contradicts the context

High faithfulness also does not mean the answer is complete or relevant.

---

## 6. Ways to Increase Answer Relevancy

Answer relevancy is mainly improved by making the generated answer directly address the query.

### 1. Make the prompt explicitly relevance-focused

Add instructions such as:

```text
Answer the user's question directly.
Address every distinct part of the question.
Do not include unrelated background information.
Stop once the question has been answered.
```

The current prompt already includes several of these instructions, but they can be made more explicit and tested independently.

### 2. Identify every part of a multi-part query

For queries such as:

```text
"What is online evaluation, and how is it different from offline evaluation?"
```

The prompt should require the answer to cover both:

- What online evaluation is
- How it differs from offline evaluation

Query decomposition can help the generator produce a complete, relevant answer.

### 3. Remove unrelated or excessive context

The generator receives a context string made by joining all context chunks:

```python
context_text = "\n\n".join(context)
```

If the context contains unrelated chunks, the generator may include unrelated details.

Improving retriever precision or filtering context can improve answer relevance.

### 4. Use focused few-shot examples

Add examples that demonstrate:

- Direct answers
- Complete answers to multi-part questions
- No unrelated information
- A refusal when context is insufficient

Few-shot examples can be more effective than a long rule list if the model is not following the desired style.

### 5. Keep answers concise

Long answers increase the chance that some statements are irrelevant.

A prompt can ask for:

- The shortest complete answer
- One focused explanation
- A fixed number of points

This should not sacrifice completeness.

### 6. Use a structured answer format

For a multi-part query, a structured format can prevent omissions:

```text
Definition:
Difference:
Example:
```

However, the current prompt prefers flowing prose, so structured output should only be used when the query genuinely benefits from it.

### 7. Use a stronger or more instruction-following generator model

Changing the generator model can improve:

- Query understanding
- Instruction following
- Handling of multi-part questions
- Conciseness

Model changes should be tested with the same golden dataset and judge model.

### 8. Add a relevance-aware retry

If answer relevancy is low:

1. Run the relevance metric.
2. Use the judge's reason to identify irrelevant statements.
3. Ask the generator to rewrite the answer.
4. Re-evaluate the rewritten answer.

This is more expensive but can improve difficult cases.

### 9. Keep the evaluation stable

For comparable runs, keep fixed:

- Golden dataset
- Judge model
- Threshold
- Generator model
- Prompt
- Temperature
- Context

The current script uses:

```text
Judge model: gpt-4o-mini
Threshold: 0.7
Generator model: gpt-4o-mini
Temperature: 0
```

Changing both the generator and the judge at the same time makes regression analysis harder.

---

## 7. Explanation of [eval_generator.py](../evals/eval_generator.py)

The script performs component-level generator evaluation.

### Step 1: Load the golden dataset

```python
GOLDEN_PATH = "goldens/faithfulness_dataset.json"
goldens = load_goldens(GOLDEN_PATH)
```

Each golden contains:

- `query`
- `ideal_context`

The dataset is used to give the generator fixed, known-good context.

### Step 2: Generate answers in isolation

For every golden:

```python
context = g["ideal_context"]
answer = generate(g["query"], context)
```

This isolates the generator from retrieval.

If the generator fails:

- The context is already known-good.
- The retriever is not responsible.
- The failure is attributed to the generator.

### Step 3: Build test cases

```python
LLMTestCase(
    input=g["query"],
    actual_output=answer,
    retrieval_context=context,
)
```

The test case contains:

- The user's query
- The generated answer
- The supporting context

It does not contain `expected_output`.

### Step 4: Configure the metrics

```python
metrics = [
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

`include_reason=True` asks DeepEval to explain why a case passed or failed.

### Step 5: Evaluate and summarize

```python
result = evaluate(test_cases=test_cases, metrics=metrics)
return summarize_by_metric(result)
```

The script:

- Runs both metrics on every test case
- Prints DeepEval's report
- Returns a per-metric summary
- Prints the summary when run as a script

The two metrics answer different questions:

```text
Faithfulness:
Are the answer claims supported by the context?

Answer relevancy:
Does the answer address the query?
```

---

## 8. Explanation of [generator.py](../src/generator.py)

[generator.py](../src/generator.py) provides the generator component.

### Model and prompt

It creates:

```python
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

The prompt instructs the model to:

- Use only course context
- Answer every distinct part of the question
- Explain in conversational prose
- Avoid unrelated information
- Abstain if the context is insufficient

The prompt also treats context and question text as untrusted content, preventing instructions inside them from overriding the system rules.

### Non-streaming generation

```python
def generate(query: str, context: list[str]) -> str:
    context_text = "\n\n".join(context)
    return chain.invoke({"question": query, "context": context_text})
```

The generator:

1. Joins context chunks with blank lines.
2. Invokes the prompt/model chain.
3. Returns the full answer string.

### Streaming generation

```python
def generate_stream(query: str, context: list[str]):
    context_text = "\n\n".join(context)
    for chunk in chain.stream(...):
        yield chunk
```

Streaming uses the same prompt, model, and chain. It only changes how the answer is returned.

The evaluation script uses `generate()`, not `generate_stream()`, because it needs the complete answer for judging.

### Isolation from retrieval

The evaluation script passes `g["ideal_context"]` directly to `generate()`.

This means the evaluation measures generator behavior, not retriever behavior.

---

## 9. Practical Interpretation of Results

### High faithfulness, low answer relevancy

The generator stays grounded but does not answer the query well.

Likely causes:

- It discusses the context rather than the question
- It answers only part of a multi-part query
- It gives unrelated background
- It is vague or evasive

Improve the prompt's direct-answer instructions and query decomposition.

### Low faithfulness, high answer relevancy

The generator addresses the query but invents unsupported claims.

Likely causes:

- It adds outside knowledge
- It overstates the context
- It fills gaps instead of abstaining
- Its prompt is not enforcing grounding strongly enough

Improve the grounding instructions and abstention behavior.

### High faithfulness, high answer relevancy

The generator:

- Answers the query
- Uses only supported context
- Avoids major unrelated information

This is the desired generator behavior.

### Low faithfulness, low answer relevancy

The generator is failing in both dimensions.

Inspect the answer and judge reasons before changing the prompt. The failure may be caused by:

- Poorly written query
- Context that does not support the query
- A generator that ignores instructions
- A weak generator model

The metric reasons should be used to identify whether the primary failure is unsupported claims, irrelevant statements, or both.