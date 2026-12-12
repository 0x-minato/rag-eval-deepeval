# Application-Level Evaluation Notes

## 1. Count-Based vs. Judgment-Based Evaluation Metrics

### Count-based metrics

A count-based metric uses a fixed rule or a countable unit.

Examples:

```text
Number of correct answers
Number of claims supported by context
Number of expected keywords present
Number of exact-match outputs
```

Count-based metrics are:

- Deterministic
- Cheap
- Easy to explain
- Easy to reproduce

But they assume that the desired quality can be reduced to a count or exact rule.

This works for some tasks:

```text
Did the answer contain the exact required category?
Did the SQL query return the expected table?
Did the classifier return "refund"?
```

It does not work well for open-ended language.

### Judgment-based metrics

A judgment-based metric asks a capable evaluator to interpret the output and judge a quality dimension.

Examples:

```text
Is the answer factually correct?
Does it cover the important points?
Is its tone appropriate?
Is its teaching style intuitive?
```

Judgment-based metrics are useful because:

- Language has many valid formulations.
- A good answer can be shorter or longer.
- The same fact can be expressed in different words.
- Subjective qualities such as tone and style cannot be expressed by exact matching.

The current application evaluation uses judgment-based G-Eval metrics:

```text
Correctness
Completeness
Style
```

These metrics use an LLM judge to evaluate semantic quality rather than count exact strings.

---

## 2. Why Claim-Counting Fails for Correctness and Style

### Claim-counting is not enough for correctness

A naive correctness metric might:

1. Extract claims from the expected answer.
2. Count how many claims appear in the actual answer.
3. Return:

```text
Matched claims / Total expected claims
```

This is a coverage metric, not a correctness metric.

Example:

```text
Expected:
"Online evaluation runs on live production traffic."

Actual:
"Online evaluation runs on live production traffic.
It is always free."
```

Claim-counting can say that the first claim matched.

It may not detect that the second claim is false.

Correctness needs to judge:

- Whether stated claims contradict the expected output
- Whether a claim is factually false
- Whether extra correct information is acceptable
- Whether omissions are errors or merely missing detail

This is why the current correctness metric explicitly says:

```text
Judge truth, not completeness.
Do not deduct for brevity or omitted points.
Additional correct information must never lower the score.
```

### Claim-counting is not enough for style

Style is not a countable set of claims.

A style metric might be tempted to count:

- Number of bullets
- Number of sentences
- Presence of an analogy
- Presence of jargon

These counts are poor proxies.

For example:

```text
Answer A:
Five short bullets with clear explanations.

Answer B:
One conversational paragraph with a clear explanation.
```

The answer with more bullets is not automatically worse.

The answer with no analogy is not automatically worse.

Style requires judgment of:

- Tone
- Clarity
- Readability
- Conversational quality
- Whether jargon is explained
- Whether the answer feels like a teaching explanation

The current style metric therefore judges the teaching voice rather than counting formatting features.

It also explicitly says that an analogy is a bonus, not a requirement.

---

## 3. The Two Core Flaws of Standard LLM-as-a-Judge

A standard LLM-as-a-judge often asks the model:

```text
Evaluate the answer.
Return a score from 0 to 10.
```

This has two core flaws.

### Flaw 1: No structured evaluation process

A direct score prompt does not tell the evaluator:

- What to inspect
- In what order to inspect it
- Which dimension to prioritize
- What should not affect the score

The model may mix dimensions.

For example, a correctness evaluator may accidentally penalize:

- Missing detail
- Short length
- Poor tone
- Extra correct information

The evaluator has no explicit process for separating correctness from completeness or style.

### Flaw 2: Discrete integer scores create ties and low variance

An LLM often outputs a whole-number score:

```text
0, 1, 2, ..., 10
```

Many outputs receive the same score.

For example:

```text
Answer A: 8
Answer B: 8
Answer C: 8
```

The score does not show that A is slightly better than B or C.

This creates:

- Ties
- Low score resolution
- Poor ranking between similar outputs
- Reduced correlation with human judgments

G-Eval addresses these two flaws with:

1. Chain-of-thought evaluation steps
2. Probability-weighted scoring

---

## 4. How Probability Jitter Causes High Evaluation Variance

An LLM judge is probabilistic.

Even when the prompt is unchanged, the model may assign slightly different probabilities to candidate score tokens.

Example:

```text
Run 1:
P(8) = 0.54
P(9) = 0.46

Run 2:
P(8) = 0.47
P(9) = 0.53
```

If the judge returns only the most likely integer, the output may switch:

```text
Run 1 -> 8
Run 2 -> 9
```

This is probability jitter.

A tiny change in token probabilities can change the selected score, especially when two scores have nearly equal probabilities.

The result is high evaluation variance:

- The same answer receives different scores on repeated runs.
- Regression comparisons become unstable.
- Small prompt changes can alter results.
- A metric may appear to improve or regress because of judge randomness.

Probability-weighted scoring reduces this problem by using the full score distribution instead of only the highest-probability score.

For example:

```text
P(8) = 0.54
P(9) = 0.46

Weighted score =
    8 × 0.54 + 9 × 0.46
    = 8.46
```

The score becomes continuous and reflects uncertainty.

Probability weighting does not remove all variance, but it avoids throwing away information from less-likely score tokens.

For reproducible evaluations:

- Pin the judge model.
- Keep the prompt and rubric stable.
- Use low or zero temperature when possible.
- Repeat important evaluations.
- Compare average scores and pass rates.
- Use the same threshold across runs.

---

## 5. G-Eval Innovation 1: Converting Criteria to Steps via Chain of Thought

G-Eval uses chain-of-thought to convert a general criterion into a more explicit evaluation procedure.

For example, a general criterion may be:

```text
Evaluate correctness.
```

G-Eval converts this into steps such as:

```text
1. Extract factual claims from the actual output.
2. Compare each claim against the expected output.
3. Identify contradictions or factual errors.
4. Ignore omissions when judging correctness.
5. Assign a correctness score.
```

This improves the judge because:

- It follows a repeatable process.
- It knows what to inspect.
- It knows which dimensions to ignore.
- It is less likely to mix correctness with completeness or style.

G-Eval can generate evaluation steps automatically from a criterion.

The current application script does not rely on auto-generated steps. It provides explicit `evaluation_steps` for each metric.

This is often preferable when:

- The rubric is important
- The metric needs strict separation of dimensions
- The evaluator must avoid over-correction
- The metric must be stable across runs

The explicit steps in [eval_application.py](../evals/eval_application.py) tell the judge:

- What to evaluate
- What to ignore
- What should not lower the score

---

## 6. G-Eval Innovation 2: Probability-Weighted Scoring via Logprobs

G-Eval's second innovation is probability-weighted scoring.

Instead of asking the judge to output only one integer score, G-Eval uses the model's token probabilities or log probabilities for possible score tokens.

If the possible scores are:

```text
0, 1, ..., 10
```

and the model assigns probabilities:

```text
P(8) = 0.60
P(9) = 0.30
P(7) = 0.10
```

the weighted score is:

```text
8 × 0.60 + 9 × 0.30 + 7 × 0.10
= 8.20
```

This is a continuous score.

The advantages are:

- It preserves uncertainty.
- It distinguishes close answers better.
- It reduces ties.
- It avoids a single integer dominating the result.
- It gives a finer-grained comparison.

The raw model output is usually expressed as log probabilities.

The log probability is the logarithm of a token probability:

```text
logprob = log(P(token))
```

The evaluator converts logprobs into probabilities and uses them in the weighted sum.

In practice, G-Eval implementations may not expose every score token or may use a normalized subset of score probabilities.

The important idea is:

```text
Use the probability distribution over scores,
not only the single score that is most likely.
```

---

## 7. Evaluating Metric 1: Correctness — Factuality vs. Expected Output

The current correctness metric is reference-based.

It compares:

```text
actual_output -> expected_output
```

It judges factuality, not completeness.

The metric asks:

> “Are the factual claims in the actual output correct relative to the expected output?”

It does not ask:

> “Did the actual output include every point in the expected output?”

That is a separate metric: completeness.

### Correctness evaluation steps

The current correctness metric instructs the judge to:

1. Compare only factual claims.
2. Mark a claim wrong only when it contradicts the expected output or is factually false.
3. Give factually accurate answers a score of at least `0.9`, even if they are shorter.
4. Do not deduct for omissions.
5. Never lower the score for additional correct information.

This prevents the evaluator from turning correctness into coverage.

### Correctness rubric

The current rubric defines:

```text
9-10:
All stated claims are factually correct and consistent.

5-8:
Mostly correct but has one minor inaccuracy.

0-4:
Contains a clear factual error or contradiction.
```

The rubric is intentionally simple.

It treats brevity and missing detail as acceptable for correctness.

It does not let extra correct information lower the score.

### Factuality versus expected output

The expected output is the reference for factuality.

If the actual output contains a real-world truth that is absent from the expected output, the judge should still be cautious:

- The metric is reference-based.
- The expected output is the reference for the evaluation.
- A claim that is not in the reference must not automatically be considered wrong.
- The current steps say to judge whether it is factually false or contradictory.

The expected output is therefore used as the reference, but the metric is not a string-match comparison.

---

## 8. Evaluation Steps vs. Explicit Scoring Rubrics

Evaluation steps and rubrics serve different purposes.

### Evaluation steps

Evaluation steps describe the process:

```text
What should the judge inspect?
In what order?
What should it ignore?
What should it prioritize?
```

Example:

```text
Compare factual claims against the expected output.
Do not penalize omissions.
Do not consider tone.
```

Evaluation steps are procedural instructions.

### Explicit scoring rubrics

A rubric describes the score outcomes:

```text
What does a 9-10 answer look like?
What does a 5-8 answer look like?
What does a 0-4 answer look like?
```

Example:

```text
9-10: all claims correct
5-8: mostly correct with one minor error
0-4: clear factual error
```

Rubrics are outcome definitions.

### Why both are useful

Evaluation steps tell the judge how to reason.

Rubrics tell the judge how to map the result to a score.

The current application script uses both:

```text
evaluation_steps -> process
rubric -> score ranges and outcomes
```

This makes the metric more controllable than a single natural-language criterion.

---

## 9. Explanation of [eval_application.py](../evals/eval_application.py)

[eval_application.py](../evals/eval_application.py) performs application-level quality evaluation.

### Step 1: Load the golden dataset

```python
GOLDEN_PATH = "goldens/correctness_goldens.json"
goldens = load_goldens(GOLDEN_PATH)
```

The golden dataset contains:

- `question`
- `ideal_answer`

The ideal answer is the reference for correctness and completeness.

### Step 2: Run the full RAG pipeline

For each golden:

```python
result = rag.invoke(g["question"])
```

The pipeline performs:

```text
query -> retrieve -> rerank -> generate
```

The evaluation script uses the live generated answer:

```python
actual_output=result["answer"]
```

This is application-level evaluation because it evaluates the whole pipeline as the user experiences it.

### Step 3: Build test cases

For correctness and completeness:

```python
LLMTestCase(
    input=g["question"],
    actual_output=result["answer"],
    expected_output=g["ideal_answer"],
)
```

For style:

```python
LLMTestCase(
    input=g["question"],
    actual_output=result["answer"],
)
```

The style test case does not include `expected_output`.

This is intentional because style is reference-free.

### Step 4: Create the correctness metric

The correctness metric:

- Uses `INPUT`
- Uses `ACTUAL_OUTPUT`
- Uses `EXPECTED_OUTPUT`
- Has explicit evaluation steps
- Uses a 0-10 rubric
- Uses `gpt-4o-mini`
- Has threshold `0.7`
- Uses `strict_mode=False`

Its purpose is factual correctness only.

### Step 5: Create the completeness metric

The completeness metric:

- Uses `INPUT`
- Uses `ACTUAL_OUTPUT`
- Uses `EXPECTED_OUTPUT`
- Checks coverage of key points
- Does not judge factual correctness
- Does not penalize extra information

It is a separate metric because a short, accurate answer can be correct but incomplete.

### Step 6: Create the style metric

The style metric:

- Uses `INPUT`
- Uses `ACTUAL_OUTPUT`
- Does not use `EXPECTED_OUTPUT`
- Judges teaching tone and style
- Does not judge correctness or completeness
- Does not require an analogy or example

This metric is reference-free.

### Step 7: Evaluate

```python
result = evaluate(
    test_cases=test_cases,
    metrics=[correctness, completeness, style],
)
```

The script runs all three metrics on every test case.

It returns a per-metric summary:

```python
return summarize_by_metric(result)
```

When run directly:

```python
print_summary("application", run_local())
```

The script prints the pass rate and score statistics for each metric separately.

---

## 10. How to Improve Correctness

Improve correctness by making the evaluator distinguish truth from coverage.

### 1. Use explicit factuality steps

Tell the judge:

```text
Extract claims.
Compare each claim to the expected output.
Identify contradictions.
Ignore missing details.
Ignore extra correct information.
```

The current correctness metric already uses these guardrails.

### 2. Keep the reference answer focused

The ideal answer should contain:

- Essential facts
- Clear statements
- A manageable number of key claims

If the ideal answer contains optional details, the judge may treat them as required truth.

### 3. Add edge-case examples

Add test cases for:

- Short but accurate answers
- Long but accurate answers
- A single factual contradiction
- Extra correct information
- Missing optional details
- Different wording of the same fact

These cases reveal whether the metric is over-correcting.

### 4. Keep the judge model stable

Changing the judge model can change:

- What it considers a contradiction
- How strictly it interprets the rubric
- How it extracts claims

Use the same judge model for comparisons.

### 5. Inspect judge reasons

The metric uses `include_reason` only in some other scripts, but the G-Eval metrics here do not set it.

For debugging, enable or inspect the reason where supported.

Use the reason to determine whether a low score came from:

- A real factual error
- A misunderstanding of the reference
- An over-correction for brevity
- A completeness mistake

---

## 11. How to Improve Completeness

Improve completeness by measuring coverage independently.

### 1. Identify key points

The expected output should identify the key points that matter.

The evaluator should check:

```text
Was each key point addressed?
Was it only partially addressed?
Was it omitted?
```

### 2. Do not judge correctness inside completeness

The current completeness metric says:

```text
Do not lower the score because a covered point is stated incorrectly.
```

That prevents completeness from becoming correctness.

### 3. Do not penalize extra information

Additional correct or useful information should not reduce coverage.

Extra information may reduce answer relevancy or style, but it should not reduce completeness.

### 4. Define “key point” clearly

Avoid ideal answers that contain:

- Long background explanations
- Optional examples
- Redundant statements
- Multiple minor details

The evaluator must know which points are essential.

### 5. Use a structured reference

For larger applications, convert the ideal answer into:

```text
Required points
Optional points
Forbidden contradictions
```

This improves rubric clarity.

---

## 12. How to Improve Tone and Style

Tone and style are related but not identical.

### Tone

Tone is the emotional and social register:

- Respectful
- Friendly
- Professional
- Calm
- Non-judgmental

### Style

Style is the writing and presentation:

- Conversational prose
- Clear structure
- Intuitive explanation
- Plain language
- Appropriate use of lists
- Explanations before jargon

The current style metric combines these into a single “CampusX teaching voice.”

### Improve the style metric

Make the rubric explicit:

```text
High:
Intuitive, conversational, plain-language teaching prose.

Medium:
Clear and understandable, but formal or list-heavy.

Low:
Dry, robotic, jargon-heavy, or difficult to follow.
```

Use examples that show:

- A good conversational explanation
- A good concise explanation without an analogy
- A stiff but correct answer
- A list-heavy answer with no explanation
- A jargon-heavy answer

Do not require an analogy or example as a mandatory feature.

### Keep style separate from correctness

An answer can be:

- Correct but stiff
- Incorrect but conversational
- Complete but dry
- Concise but highly intuitive

Separate metrics make these failures visible.

---

## 13. Handling Over-Correction in Evaluator Rubrics

Over-correction happens when a rubric penalizes something that the metric is not supposed to evaluate.

Example:

```text
Correctness metric:
The answer is accurate but short.
Rubric: penalize for brevity.
```

This is over-correction because brevity is a completeness or conciseness issue, not a correctness issue.

### How the current rubrics prevent over-correction

The current script uses explicit guardrails:

#### Correctness guardrails

```text
Judge truth, not completeness.
Do not deduct for brevity or omissions.
Additional correct information must never lower the score.
```

#### Completeness guardrails

```text
Judge coverage only.
Do not lower the score for incorrect covered points.
Do not penalize extra information.
```

#### Style guardrails

```text
Judge tone and style only.
Do not reward or penalize correctness, completeness, or length.
An analogy or example is optional.
```

These guardrails prevent one metric from absorbing another metric's failure.

### General rules for preventing over-correction

1. **Define the metric's single responsibility**

   ```text
   Correctness = factual truth
   Completeness = coverage
   Style = tone and presentation
   ```

2. **State what must not affect the score**

   Explicitly say:

   ```text
   Do not penalize omissions here.
   Do not penalize extra correct information.
   Do not judge factual correctness in style.
   ```

3. **Use separate metrics**

   Do not combine correctness, completeness, tone, and style into one score.

4. **Use negative examples**

   Include cases where:

   - A short answer is correct
   - A complete answer is inaccurate
   - A correct answer has poor style
   - A conversational answer lacks an analogy

5. **Check metric confusion**

   Compare the metric reasons:

   ```text
   Did the correctness metric mention missing points?
   Did the completeness metric mention factual errors?
   Did the style metric mention correctness?
   ```

   Such language indicates dimension leakage.

6. **Keep rubrics non-overlapping**

   The current rubric ranges are:

   ```text
   9-10
   5-8
   0-4
   ```

   They do not overlap.

   Each answer should map to one clear score range.

7. **Use a threshold, not a binary intuition**

   The current threshold is `0.7`.

   A score above the threshold passes, but the score and reason should still be inspected during metric development.

---

## 14. Practical Workflow for Improving the Application Metrics

1. Run the current application evaluation.
2. Group failures by metric:

   ```text
   Correctness
   Completeness
   Style
   ```

3. Inspect the judge reason for every failure.
4. Determine whether the failure is:

   ```text
   Real quality failure
   Rubric ambiguity
   Judge variance
   Dimension leakage
   Over-correction
   ```

5. Change one thing at a time:

   ```text
   Evaluation steps
   Rubric wording
   Golden reference
   Judge model
   Threshold
   ```

6. Add an edge-case golden for the corrected behavior.
7. Re-run the evaluation.
8. Compare average score, pass rate, and per-case reasons.

The best application evaluator is not the one with the longest rubric.

It is the one that:

- Measures one dimension clearly
- Provides explicit evaluation steps
- Uses a clear score rubric
- Avoids cross-dimension penalties
- Is stable across repeated runs