# Extracting customer complaints in Kazakh and Russian

DSSC5113 · Individual Deep Learning Project · Option C

**Status** — Pre-experiment plan. Training and evaluation results are pending.

## Research question

For Kazakh, Russian and mixed-language complaints about cosmetics, how much extraction accuracy does each adaptation method provide for its training time, peak GPU memory and inference latency?

All three methods use [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). The main comparison is LoRA versus five-shot prompting. The secondary comparison measures how much GPU memory 4-bit QLoRA saves relative to LoRA and whether accuracy changes.

**Hypothesis** — LoRA will improve mean field accuracy over five-shot prompting. QLoRA will use less peak GPU memory during training than LoRA while losing at most two percentage points of mean field accuracy. The two-point margin is a proposed practical tolerance for this project.

## Task

The model receives only the complaint text. It must produce one JSON object with four fields, followed on a new line by a short, polite reply in the customer's language. For mixed input, the reply should follow the customer's dominant language and use natural wording.

**Illustrative example** — Synthetic, excluded from evaluation.

> Мен сусабынға тапсырыс бердім, бірақ қораптан бетке арналған крем шықты. Сусабынға ауыстырып беріңізші.

Expected output

```text
{"product":"shampoo","problem_type":"wrong","customer_request":"replacement","language":"kaz"}
Тапсырысыңызда қате кеткені үшін кешірім сұраймыз. Тауарды ауыстыру үшін сатушыға тапсырыс парақшасы арқылы хабарласыңыз.
```

The ordered product is shampoo. The cream is what arrived.

## Test Set Freeze

The test dataset was collected and manually annotated
before model training.

- Source: Kaspi.kz
- Dataset type: Real customer complaints
- Frozen commit: <COMMIT_SHA>
- Freeze date: <DATE>
- Test file: test.csv

The test set was excluded from training, prompt selection,
hyperparameter tuning and model selection.

## Data and split policy

- [test.csv](./test.csv) contains real customer complaints. The primary source is [Kaspi Магазин](https://kaspi.kz/shop/). Keep the original reviews and screenshots for source verification. Cite each source in a separate index keyed by review ID and exclude personal information from public files.
- The planned training set contains 1,500 synthetic complaints. The planned validation set contains 300 separate synthetic complaints. Each synthetic record will have a source flag, the four target fields and a reference reply. These sizes are targets.
- Generate training and validation examples independently of the test reviews. Do not use test text, translations or paraphrases as generation prompts, training examples or demonstrations. Check for duplicates and keep related examples from the same author or scenario in one split. Discard any overlapping training or validation examples.
- Freeze the public test commit before training. Select prompts, ranks, checkpoints and decoding settings on validation data only. Run all finalized configurations in one test evaluation stage. Keep the test file unchanged.

The test schema is `id`, `complaint`, `product`, `problem_type`, `customer_request`, `language`. The ID joins predictions to references. Only `complaint` goes into the model.

## Annotation rules

Apply the same mapping to all splits. Use only facts stated in the complaint. Preserve spelling and code-switching in the original text.

### Product

Label the ordered or affected item. For an incorrect shipment, prefer the item the customer ordered. Do not infer the product from a seller name, listing, package size or scent alone.

- `cream` covers face and body creams, including SPF creams. `foundation` covers foundation, BB and CC creams.
- `serum`, `toner`, `powder`, `mascara`, `eyelashes`, `shampoo`, `balm` and `perfume` identify their named categories. `lipstick` also includes lip gloss.
- `other` means the item is identifiable but outside the vocabulary, such as a hair mask. `unknown` means the text does not identify it.

### Problem type

- `wrong` — Incorrect item, shade, quantity, size or missing part of the order.
- `damaged` — Broken, leaking, dried out, expired or defective product, or damaged or opened packaging.
- `late` — Delivery took longer than promised or the customer explicitly reports a delay.

For multiple problems, use `wrong` before `damaged` before `late`. A missing dispenser component counts as incomplete. A dispenser that is present but broken counts as damaged. A disliked scent alone does not establish a defect.

### Customer request

Use `refund` for money back, `replacement` for an exchange, `contact` for a request to get in touch and `delivery` for a request to deliver or send a missing item. Use `not_specified` when no action is requested. A question about how to exchange an item counts as a request. An unanswered phone call alone does not. If the customer offers alternatives, record the first explicit remedy.

### Language

Use `kaz` for Kazakh, `rus` for Russian and `combo` for meaningful phrases in both languages. A brand name or an isolated borrowed word such as «заказ» does not by itself make a Kazakh sentence mixed.

### Additional synthetic examples

- «Флакон разбился в дороге. Верните деньги, пожалуйста.» → `unknown / damaged / refund / rus`
- «Жеткізу екі күнге кешікті. Крем целый, спасибо.» → `cream / late / not_specified / combo`
- «Шашқа арналған масканың қақпағы сынған. Маған хабарласыңызшы.» → `other / damaged / contact / kaz`

## Experiment plan

1. **Five-shot baseline.** Use the original model with five labeled demonstrations from the training split. Keep the instruction and output format fixed.
2. **LoRA.** Freeze the base weights and train adapters at ranks 8 and 32. Compare average validation field accuracy across seeds. Choose the smaller rank in a tie. Record the count and percentage of trainable parameters.
3. **QLoRA.** Repeat the selected LoRA setup with a 4-bit quantized base model. Keep the data, adapter targets, rank, training steps and effective batch size fixed.

Use seeds 13, 42 and 2026. For the baseline, each seed selects and orders a reproducible set of five demonstrations. Save their IDs. For adapter training, seeds control initialization and data shuffling. Use the same decoding settings and output budget in all runs. Keep failed runs in the experiment log.

## Evaluation

**Primary metric** — For each complaint, score each of the four fields as 1 for an exact match and 0 otherwise. Average the four scores, then average across complaints. Three correct fields earn 0.75. Report the mean and standard deviation across seeds.

Parse the leading JSON object separately from the reply. Invalid JSON earns zero for all four fields. For a valid object, missing or non-string values score zero for the affected fields. Trim surrounding whitespace and lowercase string values before comparison. Use the fixed English labels above. Do not apply fuzzy matching or add aliases after seeing predictions.

**Uncertainty** — For each complaint, average the paired LoRA minus baseline score differences across seeds. Resample complaint IDs with replacement 10,000 times, keeping the two methods paired. Report the observed mean difference and the 2.5th and 97.5th percentiles of the bootstrap means as a 95% confidence interval, in percentage points.

**Other measures**

- Report per-field accuracy and the fraction of outputs with a parseable leading JSON object.
- Flag hallucination if the JSON or reply invents a concrete fact, such as an unstated product or request, a confirmed refund, a delivery date or an action already taken. A suggestion to contact the seller is allowed. Record one flag per complaint and divide the number flagged by all outputs. Score invalid formatting separately.
- Compare peak GPU memory for training and inference separately. Measure batch-one latency on the same GPU after warm-up, including prompt processing and generation. Record training time per run. The baseline requires no training.
- Report errors and sample counts by language and problem type. Check whether high request accuracy comes mainly from predicting `not_specified`. Report performance on explicit requests separately. Review reply language, politeness and unsupported promises.

## Results and reproducibility

No scores are reported yet. The final comparison will show all three methods together, including accuracy, JSON validity, hallucination rate, memory, latency and training time. Discuss the measured trade-offs and at least one unsuccessful experiment.

Before release, add the frozen test commit, source index, split counts, model revision, pinned dependencies, hardware, run configurations, experiment log, exact reproduction commands, saved predictions, adapter weights and a one-cell inference demo. Document AI assistance and verification in the final report.
