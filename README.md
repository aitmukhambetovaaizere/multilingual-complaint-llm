# Adapting Qwen for customer complaints in Kazakh and Russian

DSSC5113 · Individual Deep Learning Project · Option C

**Research question.** How much extraction accuracy do five-shot prompting, LoRA and 4-bit QLoRA deliver for their training time, GPU memory and response latency on Russian, Kazakh and mixed-language cosmetics complaints?

On 160 real reviews, **LoRA improved mean field accuracy by 32.97 percentage points over five-shot prompting** (paired 95% bootstrap CI 28.02 to 37.71). QLoRA achieved the highest field accuracy and used the least GPU memory during inference. LoRA trained faster, responded faster and got all four fields right together slightly more often.

[Results](#test-results) · [Data](#data-and-test-freeze) · [Annotation rules](#annotation-rules) · [Error analysis](#error-analysis) · [Reproduce the scores](#reproduce-the-scores) · [Demo](#inference-demo)

## Task

Given a complaint, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) predicts the ordered product, the main problem, the requested action and the language. The model then writes a short, polite reply in the customer's language. For mixed input, the instruction asks for the dominant language.

**Synthetic example**

> Мен сусабынға тапсырыс бердім, бірақ қораптан бетке арналған крем шықты. Сусабынға ауыстырып беріңізші.

Expected output

```text
{"product":"shampoo","problem_type":"wrong","customer_request":"replacement","language":"kaz"}
Тапсырысыңызда қате кеткені үшін кешірім сұраймыз. Тауарды ауыстыру үшін сатушымен тапсырыс чаты арқылы байланысыңыз.
```

The customer ordered shampoo and received cream. The product field tracks the ordered item.

## Test results

Each method processed the same 160 reviews with seeds 13, 42 and 2026. This yielded 480 predictions per method and 1,440 predictions in total. Field accuracy is the mean ± sample standard deviation across seeds. Other columns show means. Lower hallucination rates, memory use and times are preferable.

| Method | Field accuracy | Valid JSON | Hallucinations¹ | Peak training GiB | Peak inference GiB | Seconds/request | Training min/run |
|---|---:|---:|---:|---:|---:|---:|---:|
| Five-shot | 40.47% ± 0.95 pp | 100% | 95.42% | — | 0.987 | 1.93 | — |
| LoRA, r=32 | 73.44% ± 2.44 pp | 100% | 53.13% | 5.92 | 0.974 | 3.38 | 7.41 |
| QLoRA, r=32 | 75.36% ± 1.18 pp | 100% | 48.13% | 7.00 | 0.762 | 4.81 | 9.38 |

¹ **Preliminary.** The [annotation file](results/preliminary/hallucination_annotations.csv) contains a binary label for each prediction. Review is still pending for 251 predictions, including 68 five-shot, 97 LoRA and 86 QLoRA outputs. The table includes their provisional labels. The five-point gap between the adapter methods may change.

**Measurement protocol.** Training times include the training loop and its validation and checkpoint steps. Inference latency covers prompt construction, tokenization, generation and decoding for one request after warm-up on a Tesla T4. GPU memory is peak allocation reported by PyTorch, averaged over three runs. Reply lengths vary. Five-shot prompting requires no fine-tuning.

**Hypotheses and negative result.** The initial plan predicted that LoRA would outperform prompting and that QLoRA would use less training memory while losing at most two percentage points of accuracy. The first prediction held. QLoRA stayed within the accuracy tolerance, but training memory **increased by 18.35%**. Test inference memory fell by about 21.8%. Quantizing base weights does not reduce all training allocations. These measurements do not isolate the cause of the higher training peak.

[Per-run test metrics](results/final_test/all_test_results.csv) · [Predictions](results/final_test/all_test_predictions.csv) · [Training comparison](results/lora_vs_qlora.csv) · [Experiment log](experiment_log.csv)

## Data and test freeze

| Split | Source | Russian | Kazakh | Mixed | Total | Purpose |
|---|---|---:|---:|---:|---:|---|
| [Train](train.csv) | Synthetic | 500 | 500 | 500 | 1,500 | Demonstrations and adapter training |
| [Validation](validation.csv) | Synthetic | 100 | 100 | 100 | 300 | Checkpoint and rank selection |
| [Test](test.csv) | Real [Kaspi](https://kaspi.kz/shop/) reviews | 80 | 58 | 22 | 160 | Final evaluation |

The [frozen test file](https://github.com/aitmukhambetovaaizere/multilingual-complaint-llm/blob/874460eafb86bb7e8f799c6e5509f561cb66ea51/test.csv) was recorded on 20 December 2026. The original upload (`d794462`) used the filename `test .csv`. After decoding with UTF-8 BOM handling and normalizing line endings and trailing newlines, the two versions matched. The frozen commit is `874460eafb86bb7e8f799c6e5509f561cb66ea51`.

The test set contains 84 incorrect orders, 48 damaged items and 28 delayed deliveries. Only the complaint text enters the prompt for the evaluated item. The ID joins predictions to the reference labels. Checks found no repeated test IDs or exact text overlap across splits after case and whitespace normalization. These checks cannot rule out paraphrases. Synthetic rows include a reference reply and a source flag. The test set has four reference labels and no reference replies.

## Annotation rules

| Field | Labels and decision rule |
|---|---|
| `product` | Use the ordered or affected item. Labels are `cream` (including SPF cream), `foundation` (including BB and CC creams), `serum`, `toner`, `powder`, `mascara`, `eyelashes`, `shampoo`, `balm`, `perfume`, `lipstick` (including lip gloss), `other` and `unknown`. Use `other` for identifiable items outside the list and `unknown` when the text does not identify the item. |
| `problem_type` | `wrong` covers the wrong item, size, shade or quantity and incomplete orders. `damaged` covers broken, defective, leaking, dried-out or expired items and damaged or opened packaging. `late` requires a stated delay. Resolve multiple issues in the order `wrong` → `damaged` → `late`. A missing dispenser component counts as incomplete. A broken dispenser counts as damage. |
| `customer_request` | Select the first explicit remedy from `refund`, `replacement`, `contact` and `delivery`. Otherwise use `not_specified`. Asking how to exchange an item counts as a request. Reporting an unanswered call alone does not. |
| `language` | Use `rus`, `kaz` or `combo`. Mixed complaints contain meaningful phrases in both languages. A brand or isolated loanword alone is insufficient. |

Additional synthetic examples in field order

- «Флакон разбился в дороге. Верните деньги, пожалуйста.» → `unknown / damaged / refund / rus`
- «Жеткізу екі күнге кешікті. Крем целый, спасибо.» → `cream / late / not_specified / combo`

## Model and training

The decoder-only causal language model receives a system instruction and a customer message. Five-shot prompting supplies five training examples selected and ordered by seed. For fine-tuning, the base weights stay frozen. LoRA adds trainable low-rank matrices to the attention projections `q_proj`, `k_proj`, `v_proj` and `o_proj`. QLoRA uses NF4 base weights, double quantization and FP16 computation.

| Configuration | Trainable parameters | Mean validation field accuracy |
|---|---:|---:|
| Five-shot | 0 | 33.17% |
| LoRA r=8, α=16 | 1,081,344 (0.2184%) | 74.25% |
| LoRA r=32, α=64 | 4,325,376 (0.8679%) | 82.89% |
| QLoRA r=32, α=64 | 4,325,376 (0.8679%) | 82.17% |

Each adapter run started from the base model. The checkpoint with the lowest validation loss was retained per run. Rank 32 achieved the higher mean validation field accuracy and was used for both final adapter methods.

- **Loss.** Next-token cross-entropy on the assistant JSON and reply. Instruction, complaint and padding labels are masked with `-100`.
- **Optimization.** AdamW, learning rate 0.0002, cosine schedule, 29 warm-up steps, weight decay 0.01, LoRA dropout 0.05, three epochs and 282 update steps. Four examples per batch with four accumulation steps give an effective batch size of 16.
- **Generation.** Greedy decoding, up to 150 new tokens, the same [system prompt](results/final_test/system_prompt.txt) and [evaluation configuration](results/final_test/evaluation_config.json) across runs.

## Scoring and uncertainty

Parse the leading JSON object separately from the reply. A failed parse or a non-object scores zero for all fields. For each field, trim surrounding whitespace and lowercase the string before exact comparison. Missing, non-string and incorrect values score zero. The score per review is the number of matching fields divided by four. A parseable object can still contain invalid labels. Exact match requires all four fields to be correct.

For the **primary comparison**, average the paired LoRA minus five-shot differences across seeds for each review. Resample 160 review IDs with replacement 10,000 times using NumPy seed 42. The 2.5th and 97.5th percentiles give the interval. This holds the three seeds fixed and preserves pairing across methods.

| Comparison | Difference | 95% paired bootstrap CI |
|---|---:|---:|
| LoRA − Five-shot (primary) | +32.97 pp | +28.02 to +37.71 pp |
| QLoRA − Five-shot (exploratory) | +34.90 pp | +30.10 to +39.48 pp |
| QLoRA − LoRA (exploratory) | +1.93 pp | +0.05 to +3.80 pp |

The last interval narrowly excludes zero. The exploratory comparisons have no multiplicity correction. [Bootstrap results](results/final_test/bootstrap_confidence_intervals.csv)

### Hallucination rubric

Count an output once if the JSON or reply asserts at least one unsupported product, problem, request, detail, completed action or promise. Divide the number flagged by all 480 predictions per method, including outputs with no reply. Check the original complaint when a reference label is ambiguous.

- **Flag** a claim that a refund has already been issued without evidence, or a delay invented in response to a shade mismatch.
- **Do not flag** a suggestion to contact the seller, poor grammar, a missing reply or a wrong language tag alone. Selecting a received item mentioned in the complaint instead of the ordered item is an extraction error. Both items are supported by the text.

## Error analysis

Mean field accuracy by reference language, averaged across the three seeds

| Language | Unique reviews | Five-shot | LoRA | QLoRA |
|---|---:|---:|---:|---:|
| Russian | 80 | 34.48% | 85.10% | 85.73% |
| Kazakh | 58 | 53.16% | 61.06% | 62.64% |
| Mixed | 22 | 28.79% | 63.64% | 71.21% |

- **Russian.** In review 12, the customer ordered serum and received toner. Both adapters at seed 13 extracted the received item. This reverses the roles of two products mentioned in the complaint.
- **Kazakh.** In review 41, the customer ordered brown and received black. QLoRA at seed 13 predicted damage and apologized for a delay. Across seeds, QLoRA identified only 25 of 123 predictions for Kazakh `wrong` cases correctly (41 unique reviews).
- **Mixed.** Code-switching was often missed. QLoRA labelled 29 of 66 mixed-language inputs as Kazakh across the three runs. The group contains only 22 distinct reviews.
- **Label quality.** Review 153 describes breakage but has the reference label `late`. Both adapters predicted `damaged` across seeds. Scores retain the frozen reference.
- **Request imbalance.** Only 11 reviews contain an explicit request. QLoRA scored 90.83% on this field overall and 39.39% on explicit requests. Always predicting `not_specified` would yield 93.13% overall and zero on explicit requests.

Both adapters returned nonempty replies on every test example, yet some Kazakh replies were incoherent. Full four-field exact match reached 35.42% for LoRA and 34.79% for QLoRA. The gap between synthetic validation and real reviews limits how far these results generalize.

[Problem confusion matrices](figures/problem_type_normalized.png) · [Language confusion matrices](figures/language_normalized.png)

## Reproduce the scores

The following check runs from the repository root with Python 3 and uses only saved predictions. No GPU, model downloads or retraining are needed.

```bash
python - <<'PY'
import csv
from collections import defaultdict
from statistics import mean, stdev

runs = defaultdict(dict)
fields = ["product", "problem_type", "customer_request", "language"]
with open("results/final_test/all_test_predictions.csv", encoding="utf-8-sig", newline="") as src:
    for row in csv.DictReader(src):
        key = (row["method"], int(row["seed"]))
        assert row["id"] not in runs[key]
        score = sum(row["pred_" + f] == row["true_" + f] for f in fields) / 4
        assert score == float(row["field_accuracy"])
        runs[key][row["id"]] = score

assert len(runs) == 9 and all(len(x) == 160 for x in runs.values())
for method in ("few_shot", "lora_r32", "qlora_r32"):
    scores = [mean(runs[method, s].values()) for s in (13, 42, 2026)]
    print(method, f"{mean(scores):.2%}", f"SD {100 * stdev(scores):.2f} pp")
PY
```

### Notebook workflow

The experiments used Google Colab with a Tesla T4. See [requirements.txt](requirements.txt) for the recorded versions. The notebooks use Google Drive under `MyDrive/DSSC5113/results/`. To reuse saved results, copy the contents of [results](results/) into that directory. Use an empty, separate output directory for fresh training because completed runs may be skipped.

| Notebook | Purpose |
|---|---|
| `01_Few_Shot_Baseline.ipynb` | Select five examples per seed and evaluate on validation |
| `02_LoRA_Fine_Tuning.ipynb` | Train both ranks and compare validation scores |
| `03_QLoRA_Fine_Tuning.ipynb` | Train the selected rank with a 4-bit base |
| `04_Final_Evaluation.ipynb` | Load saved adapters and evaluate the frozen test set |
| `05_Error_Analysis.ipynb` | Analyze saved predictions and reproduce confusion matrices |
| `06_Inference_Demo.ipynb` | Generate a reply for a new complaint |

Open the [notebooks directory](notebooks/) and run the relevant setup cells in order. The saved test outputs support analysis without rerunning the final evaluation.

### Inference demo

The demo uses LoRA rank 32, seed 13. It needs the base model, the saved system prompt and the trained adapter. The adapter files are separate from the results archive.

**Adapter access.** The demo currently expects a local Google Drive copy. A public download link is pending.

```text
MyDrive/DSSC5113/results/
├── final_test/system_prompt.txt
└── lora_r32/seed_13/best_adapter/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

Run the setup cells in notebook 06 once, then run the interactive cell for each new complaint. The model generates text only. It cannot issue refunds, contact sellers or change an order.

## Sources and AI assistance

- [Kaspi Магазин](https://kaspi.kz/shop/) supplied the real cosmetics reviews. The original screenshots support source verification. A per-review public source index is pending.
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) supplied the base weights and tokenizer. The exact model revision was not recorded in the evaluation configuration.
- ChatGPT and Codex assisted with synthetic data generation, code, debugging, analysis of saved predictions, preliminary annotation, figures and documentation. The student ran the training and test notebooks in Colab. The hallucination annotations still require review.
