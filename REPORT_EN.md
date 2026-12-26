# 花兒 · Hua

> 窗前那一句，是一句鄉。
> — S5 · 1024

**Vocabulary Expansion for a Sub-Million-Parameter Chinese Poetry Language Model**

This study extends Daughter, the character-level Chinese poetry model in [OpenAI’s public sampler](https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html). We kept the two-layer architecture, hidden width of 128 and context window of 128 positions fixed. Vocabulary size grew from 384 to 1024 entries (+166.7%), while the number of stored scalars rose from 638,976 to 966,656 (+51.3%).

Five stages compared freezing schedules, corpus construction, training objectives and initialization from different checkpoints. **The selected 1024 model inherited the 512 weights directly.** All four 768 trials failed the naturalness criterion. We retained one for comparison.

Three AI judges from the same model family, each in a separate context, rated 800 poems and made 600 group choices, yielding 2,400 individual ratings. Relative to 512, the 1024 model gained 0.17 points in inventiveness but incurred 11.5 percentage points more severe errors. The paired 95% interval for first-choice share included zero. Changes in data, training budgets and starting checkpoints preclude attributing these differences to vocabulary size alone.

[中文报告](REPORT.md) · [Training routes](#training-routes) · [Architecture](#architecture) · [Corpus](#corpus) · [Training](#training) · [Evaluation](#evaluation) · [Experiments](#experiments) · [Four-way comparison](#four-way-comparison) · [Reproduction](#reproduction)

## Motivation

On Christmas Eve 2026, the initial experiment added three Chinese characters to Hua’s 384-entry vocabulary to test whether the model could complete a name it previously could not represent in full.

This led to four research questions.

1. How can we introduce trainable parameters for new characters while preserving existing IDs and weights?
2. How do freezing and unfreezing schedules affect new-character prediction and retention of existing language patterns?
3. At fixed width and depth, which interventions reduce repetition, truncation and semantic errors?
4. How can we distinguish reference-text prediction, fluency in free generation and aesthetic preference?

## Training routes

Arrows indicate weight inheritance. S1 tested the expansion procedure. S2 restarted from the original model. Candidate letters are local to each stage. Numeric suffixes identify training seeds.

```mermaid
flowchart TD
    O["Original · 384"] --> P["S1 · 387 · probe"]
    O --> A["S2 · 416 · C1225"]
    A --> B["S3 · 512 · B1225"]
    B --> C["S4 · 768 · C1225"]
    C --> X["S5 A · 1024"]
    B ==>|add 512 characters| Y["S5 B · 1024 · B1224 selected"]
    O --> Z["S5 C · 1024"]
```

|Stage|Variable|Selection and role|
|---|---|---|
|Original|Original weights|384 baseline|
|S1|Update only input and output vectors for three additions|Test expansion and inference|
|S2|Four parameter update policies|C1225, local 416 demo|
|S3|Frozen backbone vs. staged unfreezing|B1225, accepted 512 reference|
|S4|Short-poem and end-token weighting, learning rates, teacher and pair penalties|C1225, 768 research comparison only|
|S5|Initialize from 384, 512 or 768|B1224, experimental 1024 model. Retain 512 as reference|

## Architecture

1. Each input embedding sums a character-specific vector and a linear projection of its descriptor. The output side has separate vectors and a separate projection.
2. Each of two layers has two causal attention heads. Each head adds its output to the residual stream. The first 64 key dimensions shift one position later, while the remaining 64 stay aligned. The network uses RMSNorm, positional score tables and ReLU feed-forward layers.
3. A shared softmax scores vocabulary entries and previously read positions. Each position contributes its probability to the character at that position. This copy mechanism means repeated hits on the same character within a poem provide correlated evidence.

### Parameter accounting

Each new entry adds 128 values to each of four tables covering input vectors, output vectors, descriptors and position-specific biases. Other shapes remain fixed. V denotes vocabulary size.

|V|Input and output vector tables combined|Stored scalars, 442368 + 512V|
|---:|---:|---:|
|384|98,304|638,976|
|387|99,072|640,512|
|416|106,496|655,360|
|512|131,072|704,512|
|768|196,608|835,584|
|1024|262,144|966,656|

Subtracting the descriptor, bias and three position tables from the original total yields the sampler’s reported 491,520 trainable parameters. Tensor shapes alone cannot establish the original optimization policy. S1 added 1,536 stored values and updated only 768.

Entries include spaces, newlines, punctuation and a boundary marker. Each addition costs 512 stored scalars. Even with inherited weights frozen, new output logits change the softmax denominator. Each expansion therefore has its own untrained baseline.

## Corpus

The original page lists 1,689 excerpts. We lacked the texts and item-level provenance. Codex and GPT-family models generated themed short poems in Traditional Chinese for the expansion. Some early records lack exact model identifiers. S2 excluded the sixteen S1 practice lines. S5 reused S4 training material and added new poems.

|Batch|Training|Validation|Confirmation or test|
|---|---:|---:|---:|
|S2|120 / 4413|12 / 476|12 / 479|
|S3|1155 / 32833|111 / 3103|135 / 3526|
|S4 C|2430 / 116470|130 / 2717|129 / 2697|
|S5|3587 / 200128|164 / 10925|162 / 10898|

Cells give poems / body characters, including punctuation and excluding boundaries. Each poem contributes one additional end-token target, giving 203,715 training targets per S5 epoch.

### Character selection, deduplication and splitting

- Preserve IDs, including spaces and line breaks. Draft poems about weather, ferry crossings, forests and daily activities. Check vocabulary membership, length and provenance. Keep revisions separate from originals.
- Split by whole poem. S2 grouped similar narratives. S3 added 136 poems only to training after the initial split. S4 screened punctuation-stripped drafts against available history and one another using bidirectional sequence similarity at 0.65 and blocked exact 16-character overlaps. Targeted supplements entered training only.
- Require at least 30 occurrences across 10 poems and at least 8 distinct neighbors on each side. Count punctuation but exclude boundary markers. S2 tracked name characters separately. In S3, 棠 had few distinct left neighbors, so high frequency could reflect a fixed expression.
- Every new S5 character appeared in training, but 200 of the latest 256 missed at least one criterion. There was no exhaustive human review. Short overlaps, paraphrases and overlap with unknown upstream texts remain possible.

The [historical splits](corpus/README.md) preserve the texts used in the experiments. Private revision logs and source metadata are excluded. Coverage measures exposure. Semantic generalization requires separate testing.

### Training coverage

A character must meet all four criteria. Denominators refer to the additions under evaluation in each batch.

|Batch|Poems|Body characters|New characters meeting all criteria|
|---|---:|---:|---:|
|S2|120|4,413|0/29 excluding names|
|S3|1,155|32,833|51/96|
|S4 A|2,046|108,854|230/256|
|S4 B–D|2,430|116,470|230/256|
|S5|3,587|200,128|294/512 relative to 512, including 56/256 in the latest block|

All 96 S3 additions appeared across 1,000 continuations, including awkward combinations such as 不棠 and 藍昏. The S5 corpus exceeded its minimum by 128 characters, reaching 200,128. Of the latest 256 additions, 219 appeared in 1,000 generations and 56 met all training coverage criteria. Corpus size, vocabulary use and context diversity quantify different properties.

## Training

Frame each poem with boundary markers and shift targets by one character. Exclude padding from loss. Context length is at most 128 positions. Store old and new columns separately. Initialize new input and output vectors from a normal distribution with mean 0 and standard deviation 0.01, new biases at −4 and descriptors at the mean of existing columns. Freeze positional tables, descriptors and old biases.

S1 used full-batch Adam at 0.008 for 60 updates. Main S2–S5 runs used AdamW with zero weight decay, batch size 8 and gradient norm clipping at 1. The inherited group includes existing vectors, descriptor projections, attention, feed-forward and pointer parameters.

|Batch|New learning rate|Inherited learning rate|Policy|
|---|---:|---:|---|
|S2 A / B / C|0.003|0.00003 for C only|A trains new vectors, B adds new biases, C also updates inherited parameters|
|S2 D|0.001|0.001|Reinitialize trainable matrices and zero new biases|
|S3 A / B|0.003|0.00003 for B only|Start with new vectors and biases. B unfreezes inherited parameters in epoch two|
|S4 A|0.003|0.00003|Unfreeze in epoch two|
|S4 B|0.001|0.00003|Weight short poems and end tokens|
|S4 C / D and S5|0.002|0.0002|Keep weighting and unfreeze in epoch two|

S2 and S3 ran up to 30 epochs with patience 3 on validation loss. S4 ran 12 epochs per trial. From S4 B onward, targets in poems of at most 35 body characters received weight 3 and others weight 1. End tokens received an additional multiplier of 2.25. Divide by the batch weight sum. Validation remained unweighted. S4 D added teacher cross-entropy on existing characters with coefficient 1 and an unseen-pair probability penalty with coefficient 2. S5 reused C’s objective.

### Loss decomposition and selection

For target positions $I$, compute mean negative log-likelihood (NLL) using natural logarithms.

$$
\mathrm{NLL}(I)=-\frac{1}{|I|}\sum_{t\in I}\log p_\theta(x_t\mid x_{<t})
$$

|Subset|Positions|Purpose|
|---|---|---|
|All|All valid targets including end tokens|Overall prediction|
|New|Target in the designated new block|New-character prediction|
|Old in mixed contexts|Old target with potentially new characters in the prefix|Decompose overall loss|
|Old-only poems|Entire poem uses the previous vocabulary|Retention|
|After a new character|Immediately preceding character is new|Continuation quality|

S2 and S3 selected groups by overall validation loss. S4 and S5 required old-only validation loss at most 1.10 times S3’s and improvement in each new block over its untrained baseline. Rank eligible checkpoints by new-target loss, then overall loss, then earlier epoch. Evaluate confirmation data after locking selection. Retire each confirmation set after use.

## Evaluation

Reference NLL conditions on true prefixes. Free generation feeds sampled characters back into the model, allowing early errors to propagate. We report these tests separately and assess aesthetic preferences through blinded comparisons.

### Fixed generation tests

Stage tests used 10 prompts with 100 seeds each, temperature 0.85 and a limit of 64 generated characters. Sampling stopped at the end token. Repetition means a span of 1–8 characters repeated at least three consecutive times. Truncation means reaching the limit without an end token. Both can occur together.

|Comparison|Sample|Purpose|
|---|---|---|
|Stage screening|20 pairs per batch|One judge in S2, two on the same pairs in S3–S5. Agreement on lower naturalness blocked replacement in S4 and S5|
|S4 follow-up|200 pairs|Compare 512 and 768 after excluding previously judged combinations from two 1,000-sample pools|
|Final comparison|200 groups|Four versions, fresh matched seeds and randomized presentation. Earlier decisions remain fixed|

S4 and S5 required old-only loss within 1.10 times the 512 reference and improvement over each untrained new block. Repetition and truncation limits were 7.5% and 5.5%. Review each training overlap of at least 16 consecutive characters. Browser and PyTorch next-character probabilities had to agree within 0.00002 maximum absolute error on short prefixes. This checks numerical fidelity only.

### Individual ratings and direct preference

Judges scored poetic quality, inventiveness, naturalness and style on ordinal scales from 1 to 5. For naturalness, 1 means nearly unintelligible, 3 understandable with flaws and 5 fluent. Save, severe error and first choice are binary.

|Field|Definition|
|---|---|
|natural|Word combinations, syntax and coherence, 1–5|
|poetry|Imagery and resonance, 1–5|
|inspiration|Unexpected but apt associations, 1–5|
|style|Short lines, ellipsis, associative leaps and deliberate repetition, 1–5|
|error|Semantic breakdown or an unintelligible central line. Metaphor and deliberate omissions alone do not qualify|
|collect|Judge would save the poem|
|excellent|Poetic quality and inventiveness both ≥ 4 and naturalness ≥ 3 in the same rating|
|preferred|Direct choice based on the entire poem. Ties allowed, none in the final comparison|

Two judges independently scored the same 20 pairs in S4 and S5. If both gave the candidate lower mean naturalness than the reference, the reference stayed in place. This was a selection rule, not a significance test.

## Experiments

Lower NLL is better throughout. Validation and confirmation sets and the definition of new characters varied by stage. Absolute losses across stages cannot rank model versions.

### S1 · Conditional probability probes

Only the input and output vectors of three new characters changed. After 60 updates, the specified next-character probabilities on two training-related prefixes rose from 0.000198 to 0.021012 and from 0.000026 to 0.886773. The final probabilities differed by a factor of about 42 even as mean training loss fell from 4.5935 to 2.9668. Two probes cannot establish generalization.

### S2 · Parameter freezing

Append 32 characters to the original vocabulary. Select the group with the lowest mean overall validation loss across three seeds, then its median seed. The last four columns report held-out and generation results for seed 1225.

|Route|Mean validation NLL|New NLL|Old-only NLL|Repeats/1k|Truncated/1k|
|---|---:|---:|---:|---:|---:|
|Original|—|—|4.754|56|164|
|Untrained expansion|—|7.559|4.755|52|148|
|A New vectors only|4.681|5.415|4.776|59|149|
|B Add new biases|4.687|5.580|4.773|54|162|
|C Also tune inherited network|4.119|4.937|3.972|47|72|
|D Reset trainable parameters|4.832|5.896|4.704|52|200|

C1225 won. D retained fixed tables, limiting its value as a from-scratch control. The holdout had just 12 new targets, four of them 岸 in one poem. One AI judge gave C 12 wins, 1 tie and 7 losses across 20 pairs, while naturalness fell from 2.55 to 2.10.

### S3 · Overall loss versus new-character loss

Append 96 characters to 416. A kept the inherited network frozen. B unfroze it in epoch two.

|Route|Mean validation NLL over three seeds|Epoch for 1225|New confirmation NLL|Old-only confirmation NLL|Repeats/1k|Truncated/1k|
|---|---:|---:|---:|---:|---:|---:|
|A|4.07294|8|5.571|3.956|29|66|
|B|3.68039|19|5.781|3.567|25|5|

The prespecified overall loss criterion selected B1225. Judges chose it 15 and 16 times in 20 pairs. Only 360 of 3,214 validation targets were new. All three B seeds minimized new-character loss at epoch 8. For B1225 this loss rose from 5.081 to 5.355 by epoch 19. Starting in S4, selection prioritized new-target loss after filtering for old-only performance.

### S4 · Four trials at 768

Each trial started from S3. Results use primary seed 1225. The last column gives the two judges’ mean naturalness differences on 20 pairs per trial, 768 minus 512.

|Route|Change|New confirmation NLL (targets)|Repeats/1k|Truncated/1k|Naturalness differences|
|---|---|---:|---:|---:|---|
|A|Initial corpus|5.530 (2015)|32|150|−1.15, −1.20|
|B|Add short poems, upweight endings, lower new-column learning rate|5.344 (126)|24|33|−0.50, −0.45|
|C|Retain B texts, raise both learning rates|5.149 (304)|15|24|−0.35, −0.45|
|D|Add teacher and unseen-pair constraints|5.937 (433)|22|33|−0.25, −0.30|

Of A’s 2,046 training poems, 1,489 had at least 50 characters and only 23 had fewer than 30. Truncation fell in B, but training data and loss weights both changed. B’s confirmation set covered only 94 new characters. Different confirmation and judging samples preclude interpreting the last column as steady improvement. All four trials triggered the veto. C remained a research comparison.

#### Teacher and unseen-pair ablation

The 512 teacher constrained the distribution over existing characters on prefixes containing no new characters. A separate penalty reduced probability mass on adjacent Chinese character pairs involving a new character and absent from training. We isolated the two interventions on one development set at seed 1225, epoch six and 713,400 training targets.

|Treatment|Total variation on old characters ↓|Unseen-pair NLL ↓|Overall NLL ↓|
|---|---:|---:|---:|
|C Neither|0.389|6.984|4.216|
|T Teacher only|0.291|6.945|4.209|
|U Penalty only|0.392|7.813|4.298|
|D Both|0.293|7.772|4.289|

Teacher supervision reduced drift in the conditional distribution over old characters. With or without a teacher, adding the penalty raised loss by about 0.83 across 200 unseen-pair positions. It reduced the probability of genuine unseen combinations in reference texts. This single-seed diagnostic cannot explain all failures in A–C.

#### Corpus replacement at fixed character count

E replaced 48 short poems among 2,430 while holding character count, initialization and the six-epoch budget fixed. The two judges scored C at 2.40 and 2.50 for naturalness and E at 2.10 each. We stopped expanding this intervention.

The independent development probe contained 60 poems. Arrows compare C with E at equal training budgets.

|Seed|Overall C → E|New targets C → E|After new characters C → E|Old-only E|
|---|---|---|---|---|
|1225|3.83176 → 3.81311|5.49851 → 5.42384|3.90851 → 3.90261|3.76107|
|1224|3.75957 → 3.73001|5.42253 → 5.34455|3.80311 → 3.82524|3.67864|
|1226|3.81283 → 3.77745|5.43321 → 5.37705|3.82423 → 3.77066|3.74084|

Overall and new-target NLL fell for every seed, but prediction after a new character worsened for 1224. The experiment estimates only the joint effect of the 48 substitutions. It cannot separate the effects of removing and adding texts.

#### Follow-up on 200 pairs at 512 and 768

After excluding 117 previously judged combinations from the two matched S4 C pools of 1,000, we drew 20 pairs per prompt from 883 remaining pairs. Three judges received independent orderings. B denotes S3 B1225 and C denotes S4 C1225. Proportion differences are in percentage points (pp).

|Metric|B|C|C−B and paired 95% interval|
|---|---:|---:|---:|
|Naturalness|2.383|2.317|−0.067 [−0.210, +0.080]|
|Poetic quality|2.520|2.333|−0.187 [−0.337, −0.037]|
|Inventiveness|2.815|2.968|+0.153 [+0.005, +0.300]|
|Style|3.368|3.195|−0.173 [−0.307, −0.040]|
|Save|7.17%|6.00%|−1.17 pp [−5.67, +3.50]|
|High-rated|8.00%|6.17%|−1.83 pp [−6.67, +3.00]|
|Severe error|44.0%|51.0%|+7.0 pp [−2.0, +16.2]|

All three judges scored C lower on naturalness, but the paired interval included zero. The 512 model received 317 votes, 768 received 260, and 23 were ties. The original decision stood.

### S5 · Three initialization routes and seed replication

Seed 1225 screened starting checkpoints. Seeds 1224 and 1226 replicated the winning route. Target counts cover full runs, including updates after the selected epoch.

|Route|Start|Actual targets|Selected epoch|New validation NLL|Overall validation NLL|
|---|---|---:|---:|---:|---:|
|A1225|768 C1225|1,017,699|4|5.8407|3.7919|
|B1225|512 B1225|2,444,580|5|5.8286|3.7827|
|C1225|384 original|2,444,580|5|5.8457|3.7866|
|B1224|512 B1225|2,444,580|6|5.7982|3.7669|
|B1226|512 B1225|2,444,580|6|5.7799|3.7678|

The preregistered budget charged A for all 1,426,800 S4 targets, although the inherited checkpoint had seen only 713,400. Stopping at a poem boundary left 81 targets unused. This accounting affects the comparison. Small screening margins do not establish a general advantage for bypassing 768.

All three B seeds qualified. Median new-target loss selected B1224. In confirmation, NLL fell from 10.0763 to 5.3559 for IDs 512–767 and from 10.0642 to 6.4064 for IDs 768–1023. The set missed 55 new characters. Old-only loss rose 2.98%.

|Matched 1,000 generations|Repeats|Truncated|Empty|Training overlap ≥ 16 consecutive characters|
|---|---:|---:|---:|---:|
|512|25|5|0|0|
|1024|24|55|0|0|

In 20 pairs the judges recorded 10/1/9 and 11/1/8 wins/ties/losses for 1024. Naturalness was unchanged for one judge and slightly higher for the other. High-rated share rose from 10% to 20%, severe errors from 47.5% to 52.5%, and truncation reached the limit. B1224 remained experimental. In the later four-way comparison, the high-rated gap narrowed to 4.5 percentage points with an interval spanning zero.

#### Implementation checks and resampling

Across 133 prefixes, the largest absolute difference between JavaScript and PyTorch next-character probabilities for S5 B1224 was 6.26 × 10⁻⁷. Across 1,000 continuations, the model used 254 and 219 distinct characters from the two new blocks.

A later reader allowed up to two retries for empty, truncated or repetitive output. Among 1,000 independent seeds, 943 needed no retry, 52 needed one and 5 needed two. Truncations fell from 38 to 1 and repetitions from 22 to 0. Semantic errors were not reassessed. The four-way comparison used no retries.

## Four-way comparison

### Sampling, randomization and units of analysis

We fixed four checkpoints in advance and assigned 20 seeds per prompt across 10 prompts, sequentially from 30600001 to 30600200. Versions shared the seed within each group. Temperature was 0.85 with a 64-character continuation limit. All original outputs were retained.

Three judges from the same model family read in separate contexts. Group order and within-group positions were independently shuffled per judge. Ratings were locked before revealing identities. Vocabulary could reveal the version. These judgments do not establish human preferences.

Judges 1–3 used Python Random seeds 25122501–25122503 respectively. Each version contributed 200 poems judged three times. Error and save rates each use 600 judgments per version. First-choice shares use all 600 group decisions. There were no ties.

### Results

|Vocabulary|Severe error|Naturalness|Poetic quality|Inventiveness|Style|Save|High-rated|First choice|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|384|9.2%|3.295|2.553|2.213|3.952|2.0%|0.8%|15.3%|
|512|19.0%|2.560|2.850|3.135|3.777|11.0%|10.8%|29.7%|
|768|37.8%|2.325|2.578|3.125|3.475|7.5%|8.0%|23.0%|
|1024|30.5%|2.572|2.827|3.303|3.623|15.3%|15.3%|32.0%|

The original led in naturalness and style and had the fewest severe errors. Among expanded versions, 512 had the lowest error rate and highest poetic quality. The 1024 model led on inventiveness, saves, high-rated share and first choices. The 768 error rate exceeded 512 by 18.8 percentage points and 1024 by 7.3.

### Errors by judge and generation failures

|Vocabulary|Judge 1 error|Judge 2|Judge 3|Majority error count|Empty|Repeats|Truncated|
|---|---:|---:|---:|---:|---:|---:|---:|
|384|8.0%|6.0%|13.5%|15|0|13|33|
|512|16.5%|17.5%|23.0%|36|0|7|0|
|768|34.5%|36.5%|42.5%|72|0|1|6|
|1024|25.5%|30.0%|36.0%|55|0|5|8|

Majority error requires at least two judges to flag a severe error. The last four columns count poems out of 200 per version. The original had the most truncations and the lowest severe error rate. These measures capture different failure modes.

### Paired differences between 1024 and 512

Within each prompt, resample 20 groups with replacement, keeping all four versions and all three judges together. Use NumPy default_rng(251225) for 10,000 replicates and take the 2.5th and 97.5th percentiles. Differences use unrounded means.

|Metric|1024 − 512|Paired 95% interval|
|---|---:|---:|
|Naturalness|+0.01|[-0.12, +0.14]|
|Poetic quality|-0.02|[-0.14, +0.10]|
|Inventiveness|+0.17|[+0.04, +0.30]|
|Style|-0.15|[-0.26, -0.05]|
|Save (pp)|+4.33|[-1.83, +10.67]|
|High-rated (pp)|+4.50|[-1.67, +10.83]|
|Severe error (pp)|+11.50|[+4.50, +18.83]|
|First choice (pp)|+2.33|[-7.17, +11.67]|

The 1024 model received 192 votes and 512 received 178. Intervals included zero for first choices, saves and high-rated share. They excluded zero for higher inventiveness, lower style retention and higher severe error rate. These exploratory intervals have no multiplicity correction.

### Matched examples

The first seed of the first prompt was 30600001. Original Chinese outputs include the prompt, punctuation and line breaks.

**384**

~~~text
今夜的月。春風聲的忘有我。我喚你。
日歲，日歲的。。我知道你的時候。亦有月。
~~~

**512**

~~~text
今夜的月光寄起來的路，說你的腳步，走到天明，我還是在春天。
~~~

**768**

~~~text
今夜的月光已經從對面鏡子，說對下，忽然到了滿天。
~~~

**1024**

~~~text
今夜的月亮不從舊鄉到河邊。
~~~

The local gallery keeps the first group for each of the ten prompts. The opening quotation is sample 808 from the earlier S5 comparison of 20 pairs, outside the final evaluation.

## Limitations

- **Attribution.** Vocabulary, corpus, optimization, initialization and compute budgets varied together. The experiment cannot isolate the effect of vocabulary size.
- **Coverage.** Training exposure, use in generation and prediction on independent confirmation texts measure different properties. The missing original corpus prevents a full overlap check.
- **Judge calibration.** The same 512 checkpoint received 44% severe errors in the two-way follow-up and 19% in the final comparison. Dividing reading order into five blocks gives 169/480 errors in the first and 90/480 in the last. Sample composition and calibration may both matter.
- **Generalization.** Paired intervals reflect group sampling conditional on these prompts and judges. They omit uncertainty from judge selection, training seeds and prompt distributions. Separate contexts within one AI family cannot substitute for human readers.

## Reproduction

### Independent verification of ratings

The [ratings CSV](evaluation/ratings.csv) records anonymous judge, reading order, original group, display position, version and individual judgments. The [summary JSON](evaluation/results.json) contains per-judge and overall means, intervals for six version pairs and generation checks. The [Chinese protocol](METHODS.md) documents the fields and rubric.

From the repository root with Python 3.10+ and NumPy installed, run the following read-only check.

~~~bash
python3 evaluation/verify.py
~~~

The [verification script](evaluation/verify.py) checks 2,400 ratings, judge and overall means, majority error counts and 48 intervals. Verifying poem assignments, repeats and truncations also requires the full outputs.

### Inference and training with the complete archive

S3 recorded Python 3.12.3 and PyTorch 2.12.0+cu130 with training on CPU.

The following instructions apply to the original workspace. They require the original training scripts, sampler and complete archive layout. See the [README](README_EN.md) for the two bundled models. Use CPU execution with PyTorch, NumPy and Node.js. Browser regression tests also require Playwright and Chromium. Keep Python assertions enabled.

**Inference.** Open original.html for 384, s2/choice-local.html for 416, s3/spring512.html for 512, s4/runs/C1225/reader.html for 768 or s5/winter/B1224/reader.html for 1024. Where configurable, use a starting boundary, temperature 0.85 and limit 64. Final judging used raw samples. The later s5/finale/reader.html defaults to two possible retries.

**Training.** Run from the archive root with fresh output paths. S3 and S4 read archived predecessor weights. These independent replays do not automatically consume the new outputs of earlier commands.

~~~bash
set -eu
sha256sum -c SHA256SUMS
for phase in smoke rest select; do
    python3 s2/train2.py s2/rerun01 "$phase"
done
python3 s2/offline.py s2/rerun01
for phase in smoke rest select; do
    python3 s3/train3.py s3/rerun01 "$phase"
done
python3 -B s4/engine/adapt.py fit s4/runs/replayC s4/vocab.json s4/data03 --seed 1225 --epochs 12
python3 -B s4/engine/adapt.py export s4/runs/replayC
~~~

The original S5 entry point, `python3 -B s5/winter/run.py s5/check20`, exclusively creates registration and output files at fixed paths. Use only a fresh working copy with prerequisites and no existing S5 outputs. Previously evaluated confirmation sets cannot serve as independent tests for future tuning.

## Contributions and release scope

This unofficial derivative study builds on [OpenAI’s report](https://openai.com/index/surprising-agent-behavior-in-eim1/) and sampler. Codex assisted with implementation, training, testing and statistical analysis. GPT-family models contributed corpus writing and review. AI judges worked in separate contexts. Human evaluation has not been conducted.

The repository includes weights and vocabularies for 512 and 1024, historical data splits and raw generations. It excludes the original, 416 and 768 checkpoints, the original training scripts and embedded sampler pages. Upstream redistribution terms remain unresolved. The [MIT License](LICENSE) applies to original code contributions only. See [scope](THIRD_PARTY.md).

---

圣诞快乐，花儿。
