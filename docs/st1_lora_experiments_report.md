# ArtEmotion-28 ST1 — Complete Project Report

**Project:** Cross-Cultural Emotion Prediction from Art in 28 Languages  
**Shared task:** ArtEmotion-28, Subtask 1 (ST1) — Cross-Cultural Emotion Prediction  
**Student:** Samuel Oyeneye  
**Report status:** Project history and latest verified experiment results as of **18 December 2026**  
**Primary implementation environment:** Google Colab, NVIDIA A100-SXM4-40GB, BF16, Google Drive  
**Current best local validation candidate:** Stage B3 — weighted concatenation of adapted XLM-R text features, frozen ViT painting features and a learned language embedding; **0.4902 mean per-language macro-F1**.

---

## Executive summary

This project began as the practical component of the Advanced Language and Multimodal Models course. Students could choose between the MMCultureQA shared task and ArtEmotion-28. We selected **ArtEmotion-28** and focused first on **ST1**, the eight-class emotion-prediction task.

ST1 asks a system to receive a painting and a caption written by a native speaker in one of 28 languages, then predict the single emotion label associated with that artwork–caption instance. The eight labels are **amusement, anger, awe, contentment, disgust, excitement, fear and sadness**. The task requires two prediction modes:

1. **Text-only:** predict from the caption and language information without relying on the painting.
2. **Multimodal:** predict using both the caption and its painting, with evidence that the image genuinely affects the prediction.

The project evolved through several increasingly capable experiments:

- An attempted reproduction of the official full-fine-tuning baseline exposed a serious runtime problem: the text-only training took nearly three hours on an A100, and the multimodal run did not finish in the available session.
- A fast 20%-data frozen-feature baseline was introduced to obtain a complete diagnostic result, but multimodal fusion initially underperformed text-only.
- XLM-R LoRA was introduced to adapt the text encoder efficiently while keeping the visual encoder frozen. With 20% of training rows, multimodal performance then exceeded text-only.
- The approach was expanded to 100% of the training data. Text and multimodal results improved substantially.
- Stage A continued XLM-R LoRA from epoch 4 through epoch 8.
- Stage B performed EDA and five controlled fusion ablations. The best score was obtained by **B3, a concatenation-based multimodal model**, at **0.4902**, narrowly ahead of weighted gated fusion at 0.4901.
- Stage C applied LoRA to the top four blocks of the existing ViT visual encoder. It reached 0.4749 after two epochs, below the frozen-ViT gated control; therefore it did not replace the frozen visual encoder as the preferred approach.

The current best local validation result is therefore **B3: 0.4902**, compared with **0.4465** for the Stage-A text-only model. This is an absolute gain of **0.0437 F1-Macro**. It is a promising result, but it is not a final Evaluation/Test score and it is not yet a confirmed Codabench Development score for B3. B3-specific image-dependence/decoy evaluation also remains to be completed.

---

## 1. Project selection and scope

### 1.1 The shared-task choice

The course offered two shared-task project options:

- **MMCultureQA**, with two subtasks.
- **ArtEmotion-28**, with three subtasks.

We selected **ArtEmotion-28**. The immediate practical objective was to build and evaluate a working system within the available course time, while making meaningful use of techniques taught in the course.

Although ArtEmotion-28 contains three subtasks, the implementation work in this project concentrated on **ST1**. We did not build full systems for ST2 or ST3.

### 1.2 Why ST1 was selected as the starting point

ST1 is a well-defined eight-class classification problem. It also has a particularly important multimodal requirement: the organisers ask for both a text-only model and a multimodal model, and they explicitly test whether the multimodal model genuinely uses the painting.

This made ST1 suitable for a staged investigation:

1. Reproduce or establish a baseline.
2. Improve the text model efficiently.
3. Improve how text and visual features are combined.
4. Test whether the visual representation genuinely contributes.
5. Examine whether adapting the visual encoder improves upon keeping it frozen.

### 1.3 What the project does—and does not—predict

The prediction unit is an **artwork–caption instance**, not an artwork considered in isolation. A painting may have captions from speakers of multiple languages, and those captions can be associated with different emotion labels.

The model predicts one label from the eight ST1 classes for each input instance. It does not predict a probability distribution over all viewers, a sentiment-divergence score, or an objective emotion inherent in the painting. The label is the emotion associated with the caption–painting instance in the released annotations.

---

## 2. Task definition and evaluation requirements

### 2.1 ST1 input and output

**Input:**
- A painting image.
- A caption written in one of the task's 28 languages.
- The language identity associated with the caption.

**Output:** exactly one of:

1. amusement
2. anger
3. awe
4. contentment
5. disgust
6. excitement
7. fear
8. sadness

The released labels `something else` and `other` are excluded from ST1 training and evaluation.

### 2.2 Required prediction modes

**Text-only run.** The prediction must depend on the caption (and may use the language identity) but must not depend on the image.

**Multimodal run.** The prediction must depend on both caption and painting. Merely attaching an image input while ignoring its representation is not sufficient.

### 2.3 The official decoy mechanism

For each real Development/Evaluation instance, the organisers also provide a decoy example: the same caption is paired with a different painting. The rows are shuffled and identifiers are opaque, so participants cannot infer which row is the real example.

The required behaviour is:

- The text-only model should predict the same label for the real and decoy versions of the same caption. The organisers specify a 99% agreement requirement.
- The multimodal model should get the real-image member correct more often than the wrong-image member. The official check uses a one-sided McNemar test, with a significance threshold of p < 0.05.
- Every input ID must receive a prediction, including decoy IDs. Only real rows count toward the classification score.

This is why a multimodal score alone is not enough. The image must genuinely influence prediction, and that influence must help more often for the correct painting than for the decoy.

### 2.4 Official scoring convention

The ST1 primary metric is **macro-F1 computed separately for each language, then averaged equally across languages**.

For each language:
1. Calculate F1 for each emotion that occurs in that language's gold labels.
2. Average those class F1 values to obtain that language's macro-F1.

Then average the language scores so that each language contributes equally.

Higher F1-Macro is better.

This is not the same as calculating a single pooled macro-F1 over all annotation rows. It also means that common languages and common emotions do not dominate the headline score just because they have more examples.

The notebooks implemented this hierarchical metric and used it for the reported local validation comparisons.

---

## 3. Dataset and splits

### 3.1 Dataset source

The data were obtained from the public ArtEmotion-28 repository:

- Repository: <https://github.com/artemotion-28/artemotion-28>
- Dataset annotations: `annotations/artelingo28_train_val.csv`
- Painting images: `images/`
- Development prediction inputs: `phase_inputs/dev/st1_test.csv`
- ST1 baseline scripts: `baselines/st1/`
- Starter kit: `starter_kit/starter_kit.ipynb`

The repository includes the annotations, images, phase inputs, starter kit and reference baselines. Codabench is used to submit the generated prediction archive; the data itself are cloned from GitHub.

### 3.2 Language coverage

The project used all 28 languages:

Arabic, Burmese, Chinese, Darija, Emakhuwa, English, Hausa, Hindi, Igbo, Indonesian, isiNdebele, isiXhosa, isiZulu, Kazakh, Kinyarwanda, Korean, Kyrgyz, Malay, Setswana, Swahili, Tagalog, Tamil, Thai, Turkish, Urdu, Uzbek and Vietnamese.

The experiment configuration mapped language names to integer IDs. The learned language embedding then gave the classifier an explicit representation of the language associated with each caption.

### 3.3 Dataset sizes used in the final full-data experiments

After excluding `something else` and `other`, the usable labelled ST1 data comprised 160,504 instances:

| Split/input | Rows | Role |
|---|---:|---|
| Training | **152,447** | Used to learn model parameters |
| Local validation | **8,057** | Used to evaluate and select model checkpoints |
| Development input | **16,114** | Prediction file containing real and decoy rows |
| Unique paintings in the image collection | **1,658** | Painting images provided by the repository |

The Development input has twice as many rows as the local labelled validation set because it includes real and decoy examples. The 16,114 rows must all receive predictions in the Development submission.

### 3.4 Important split-level EDA findings

The final EDA notebook recorded:

| Diagnostic | Result |
|---|---:|
| Training annotations | 152,447 |
| Validation annotations | 8,057 |
| Development input rows | 16,114 |
| Unique training captions | 149,629 |
| Unique training paintings | 1,572 |
| Unique validation paintings | 86 |
| Exact duplicate training rows | 5 |
| Rows with repeated language–caption pairs | 3,595 |
| Language–caption pairs repeated across train and validation | 92 |
| Paintings shared between train and validation | **0** |

The zero train–validation painting overlap is important. It means validation examples use paintings not present in the training split.

However, the validation set contains 8,057 annotation rows from only 86 unique paintings. Multiple annotation rows can therefore share the same image. That dependence matters when interpreting statistical tests and confidence intervals: a row-level test may overstate certainty if it treats all 8,057 rows as independent observations.

Repeated language–caption rows are not automatically data errors. They can reflect the dataset's annotation structure. They should be inspected rather than blindly deleted.

### 3.5 Emotion imbalance

The full training split was substantially imbalanced:

| Emotion | Training rows |
|---|---:|
| Amusement | 16,723 |
| Anger | **3,433** |
| Awe | 18,998 |
| Contentment | **49,702** |
| Disgust | 10,074 |
| Excitement | 19,735 |
| Fear | 14,109 |
| Sadness | 19,673 |
| **Total** | **152,447** |

Anger was much less frequent than contentment. This motivated the class-weighting experiment described later.

---

## 4. Data preparation and preprocessing

The preprocessing was intentionally conservative. We wanted to standardise the data while preserving multilingual wording, punctuation and culturally meaningful caption content.

### 4.1 Label and metadata preparation

The notebooks:
- Converted emotion labels to lowercase and stripped surrounding whitespace.
- Normalised language strings and image paths.
- Excluded `something else` and `other`.
- Mapped the eight valid emotions to integer class IDs.
- Mapped each language to an integer language ID.
- Kept the provided train and validation split rather than randomly splitting annotation rows.

**Purpose:** keep labels, language identity and file paths consistent, and ensure that only valid ST1 classes enter training.

### 4.2 Unicode NFC normalisation

Captions were normalised using Unicode NFC.

**Purpose:** canonically equivalent Unicode character sequences are represented consistently. This is useful for multilingual text that may contain accents, diacritics or combining characters.

### 4.3 Whitespace normalisation

Multiple or unnecessary whitespace was collapsed to single spaces.

**Purpose:** reduce superficial text variation without changing the caption's wording or meaning.

### 4.4 XLM-R tokenisation

Captions were tokenised using the XLM-R tokenizer:
- Maximum sequence length: 96 tokens.
- Truncation enabled.
- Dynamic padding inside batches, rounded to a multiple of eight.
- The complete caption set was tokenised once and reused across epochs.

The full-data tokenisation analysis recorded:
- 157,508 unique captions tokenised.
- Median length: 24 tokens.
- 95th percentile: 47 tokens.
- Approximately 0.16% of unique captions reached the 96-token cap.

**Interpretation:** 96 tokens is a reasonable maximum for the current data. Only a very small proportion of captions are truncated at the limit, so reducing the limit aggressively would not be justified by this analysis.

### 4.5 Image preprocessing

The visual model used `google/vit-base-patch16-224` with its Hugging Face `AutoImageProcessor`.

The images were prepared in the model's expected 224 × 224 format and normalised using the processor's configuration. In frozen-feature experiments, the ViT CLS representation was extracted and L2-normalised.

**Purpose:** ensure consistent image dimensions, pixel scaling and representation extraction for the pretrained ViT.

### 4.6 Feature caching

The painting features were extracted once per unique painting and cached in Google Drive. The captions were also deduplicated for feature extraction where possible, then mapped back to their annotation rows.

**Purpose:** avoid running the frozen encoder repeatedly for the same image or caption. This reduced the repeated compute required by the text-only and multimodal classifier experiments.

### 4.7 What we deliberately did not do

We did not:
- Translate captions into English.
- Remove stopwords.
- Stem or lemmatise words.
- Remove punctuation indiscriminately.
- Aggressively clean or rewrite captions.
- Delete repeated annotations without understanding their origin.

Those choices could remove linguistic or cultural information. More advanced deduplication, contamination checks and language-quality analysis remain possible future work, but they were not all performed in this project.

---

## 5. Initial official-baseline reproduction attempt

### 5.1 Intended reproduction

The first goal was to reproduce the official ST1 baseline using the repository's `baselines/st1/` scripts and the starter-kit data approach.

The official reference system uses:
- XLM-R for the text branch.
- ViT for the image branch.
- Full fine-tuning of the pretrained encoders.
- A text-only prediction run and a multimodal prediction run.
- Early stopping and the task-defined metric.

The published reference scores are:
- Text-only: **0.550 F1-Macro**
- Multimodal: **0.535 F1-Macro**
- Multimodal on decoy rows: **0.522**
- The official multimodal baseline beats text-only in 9 of 28 languages, meaning it underperforms text-only in the other 19.

The official task baseline is a useful reference because the challenge explicitly asks participants to make images help.

### 5.2 Runtime problem

The first full-fine-tuning attempt was too slow for the available deadline:
- Text-only training took almost three hours on an A100.
- The multimodal run had been running for close to an hour when it stopped before completing.
- A Colab reconnect reset the runtime's in-memory function definitions. Trying to call `train_st1_mode()` after reconnect produced a `NameError` because the function had not been redefined in the new runtime.

An initial text-only output showed a validation F1-Macro of 0.6231 in that run. It was not used as the headline project result because the paired multimodal reproduction did not finish, and later experiments used the explicitly implemented per-language macro-F1 evaluation convention.

### 5.3 Decision

Rather than continuing an unaffordable full-fine-tuning run, we built a faster frozen-feature experiment. The purpose was to obtain complete text-only and multimodal results, inspect the visual contribution and produce valid Development prediction files.

This was a deliberate speed–adaptation trade-off, not an exact reproduction of the official full-fine-tuning baseline.

---

## 6. Experiment 1 — Fast frozen-feature baseline (20% training data)

### 6.1 Motivation

The original full-fine-tuning runs were too slow. The first fast experiment therefore froze both pretrained encoders and trained only small classifiers on top of their representations.

### 6.2 Model

**Text-only branch**
- XLM-R was frozen.
- Captions were encoded into fixed representations using masked mean pooling.
- A small MLP classifier was trained on the text features.

**Multimodal branch**
- ViT was frozen.
- The painting's CLS feature was extracted.
- Text and image feature vectors were concatenated.
- A separate MLP classifier was trained on the concatenated features.

Training used a deterministic, stratified 20% sample of each language × emotion group. This produced 30,488 training rows. The full 8,057-row validation split was retained.

### 6.3 Results

| Model | Text-only F1-Macro | Multimodal F1-Macro |
|---|---:|---:|
| Frozen XLM-R + frozen ViT features, 20% sample | **0.2719** | **0.2394** |

The multimodal model underperformed the text-only model by 0.0325.

**Interpretation:** simply concatenating fixed image and text features did not make the image useful enough. The visual representation was not necessarily useless, but the small classifier did not learn to combine it effectively.

### 6.4 Outputs

The notebook generated:
- Training-loss curves.
- Validation F1 curves.
- Per-language fusion-gain plot.
- Overall comparison plot.
- Confusion matrix.
- Per-language summary CSV.
- Text-only and multimodal Development predictions in a ZIP.

This established the first complete end-to-end ST1 workflow, including reproducible result storage and submission-file validation.

---

## 7. Experiment 2 — XLM-R LoRA with gated multimodal fusion (20% training data)

### 7.1 Motivation

The frozen-feature model underperformed text-only. We therefore wanted the text representation to adapt to emotion classification without paying the cost of full XLM-R fine-tuning.

This was the direct application of **parameter-efficient fine-tuning (PEFT)** and LoRA from the course.

### 7.2 XLM-R LoRA configuration

The text encoder was `xlm-roberta-base`.

LoRA configuration:
- Rank: **8**
- Alpha: 16
- Dropout: 0.05
- Target projections: query and value
- Adapted Transformer layers: 8, 9, 10 and 11 (the top four layers)
- Original pretrained XLM-R weights remained frozen.

LoRA learns a low-rank update to a frozen weight matrix:

\[
W' = W + \frac{\alpha}{r}BA
\]

Here, \(r=8\) is the rank of the low-rank update. This means the model can adapt selected attention projections using a much smaller number of trainable parameters than full fine-tuning.

The model used the CLS representation as the 768-dimensional text feature, a learned 32-dimensional language embedding, and a trainable MLP text classifier.

### 7.3 Frozen ViT features and gated fusion

The image branch reused frozen ViT features. A trainable projection mapped the image representation into the text feature dimension.

The gate received text features, projected image features and language information. A sigmoid layer produced gate values between zero and one. The fused representation was:

\[
z_{\text{fused}} = z_{\text{text}} + g \odot z_{\text{image}}
\]

where \(g\) is the learned gate and \(\odot\) denotes element-wise multiplication.

The gate acts as a learned control over how much projected visual information is added to the text representation.

A multimodal classifier produced the final eight-class prediction. An auxiliary image-only classifier was also trained to encourage the image branch to retain emotion-relevant information.

### 7.4 Class weighting

Training used inverse-square-root weighting within each language × emotion group. The intent was to make rare classes count more in the loss without duplicating rare examples.

The weights were:
- Computed from training data only.
- Clipped to a moderate range.
- Normalised to mean one.

This was especially relevant because anger had far fewer examples than contentment.

### 7.5 Results

| Model | F1-Macro |
|---|---:|
| LoRA text-only | 0.3056 |
| LoRA + gated multimodal fusion | **0.3680** |
| Multimodal with wrong/shuffled images | 0.3382 |

The multimodal model exceeded text-only by **0.0624**.

The multimodal model also beat the text-only model in 25 of 28 languages in this 20% run.

### 7.6 Image-dependence diagnostics

On the labelled validation set:
- Correct only with the real image: 1,131.
- Correct only with the shuffled/wrong image: 905.
- One-sided paired test p-value: approximately \(2.998 \times 10^{-7}\).

The Development pair audit reported:
- 7,971 repeated-caption/different-image groups.
- Text-only predictions agreed across paired examples 100% of the time.
- Multimodal predictions changed across images in approximately 46.6% of paired groups.

These results were encouraging: the text-only model behaved consistently when only the image changed, and the multimodal predictions were sensitive to the painting.

However, the Development pair audit measured prediction sensitivity, not correctness, because the Development gold labels were not available in the local input file. The labelled validation image-shuffling diagnostic was a separate approximation of the official image-dependence test.

### 7.7 Interpretation

This experiment showed that LoRA adaptation of XLM-R plus learned fusion was more effective than simply freezing both encoders and training an MLP.

The visual branch appeared to contribute useful information, but the overall score remained limited by the 20% training sample and task-specific adaptation capacity.

---

## 8. Experiment 3 — Full-data XLM-R LoRA and gated fusion (100% training data)

### 8.1 Motivation

The 20% LoRA run performed better than the frozen-feature baseline, so the next controlled scale-up was to use all available training examples.

The architecture remained in the same family:
- XLM-R with LoRA.
- Frozen ViT features.
- Language-conditioned gated fusion.
- Training-only class weighting.
- Auxiliary image classification loss.

The 20% run was kept intact. The full-data run used separate caches, checkpoints and output folders.

### 8.2 Full-data preparation

All 152,447 training rows were used. The complete 8,057-row validation split and 16,114-row Development input were retained.

The existing cached ViT feature vectors were reused wherever possible. Only missing image features were extracted. This avoided repeating unnecessary visual encoding.

The training weights were recomputed using the full training split only.

### 8.3 LoRA training

The full-data text encoder was initialised from the pretrained XLM-R model and trained with LoRA for four epochs.

The training setup used an A100, BF16 mixed precision, gradient accumulation and checkpointing. The text encoder remained parameter-efficiently adapted rather than fully fine-tuned.

### 8.4 Results before Stage A continuation

| Model | F1-Macro |
|---|---:|
| Full-data LoRA text-only | 0.4162 |
| Full-data LoRA + gated multimodal fusion | **0.4676** |
| Full-data multimodal with wrong images | 0.4188 |

The multimodal gain over text-only was 0.0514.

The labelled validation wrong-image test reported:
- Correct only with real image: 991.
- Correct only with wrong image: 641.
- One-sided paired p-value: approximately \(2.12 \times 10^{-18}\).

### 8.5 Interpretation

Moving from 20% to 100% training data improved both text-only and multimodal results.

The full-data model became the new baseline for subsequent experiments. Its image branch was still frozen, so this did not yet test whether visual-encoder adaptation would help.

---

## 9. Stage A — Continue full-data XLM-R LoRA through epoch 8

### 9.1 Motivation

The previous full-data text model's validation score was still increasing at epoch 4. The Stage-A experiment tested whether further text adaptation could improve the text-only representation before studying fusion.

### 9.2 Continuation procedure

Stage A:
- Loaded the saved best full-data LoRA model from epoch 4.
- Continued its learned adapter and text-head weights through epochs 5–8.
- Used a fresh, lower-learning-rate optimizer and scheduler.
- LoRA learning rate: \(1 \times 10^{-4}\).
- Text/language head learning rate: \(4 \times 10^{-4}\).
- Kept the full training split, validation split, preprocessing and class weights.

This is a lower-learning-rate continuation from the epoch-4 model weights. It is not an exact resume of the original optimizer state.

### 9.3 Results

| Epoch | Training loss | Validation F1-Macro |
|---|---:|---:|
| 4 — starting checkpoint | 1.4853 | 0.4162 |
| 5 | 1.4817 | 0.4206 |
| 6 | 1.4580 | 0.4366 |
| 7 | 1.4328 | 0.4438 |
| 8 | 1.4157 | **0.4465** |

The text-only validation score improved at every continuation epoch.

The selected Stage-A text model therefore reached **0.4465** at epoch 8.

### 9.4 Why Stage A mattered

Stage A improved the text-only result from 0.4162 to 0.4465. This provided a stronger, fixed text representation for the later Stage-B fusion ablations and Stage-C visual adaptation experiment.

The text representations were extracted for all 152,447 training rows, all 8,057 validation rows and all 16,114 Development rows. The cached text vectors had 768 dimensions.

---

## 10. Stage B — EDA and controlled fusion ablations

Stage B used the selected Stage-A text representations and the frozen ViT image features. The text encoder and visual encoder were held fixed. Only fresh fusion heads were trained.

This design was intentional: it allowed the experiment to isolate the effect of fusion and training-objective choices without changing the encoders at the same time.

### 10.1 Data EDA

The notebook generated:
- Emotion distribution across the full training split.
- Emotion proportions within each language.
- Caption token-length distribution.
- Training-row counts by language.
- Language-level summaries of unique captions, unique paintings and caption length.
- Exact duplicate and repeated-caption diagnostics.
- Train–validation painting-overlap checks.

The most important EDA findings were:
- Anger had 3,433 training rows, while contentment had 49,702.
- There were only five exact duplicate training rows under the tested four-column definition.
- There were 3,595 rows belonging to repeated language–caption groups.
- There were 92 language–caption pairs shared across train and validation.
- No paintings were shared between train and validation.
- The validation set comprised 8,057 rows from 86 paintings.

### 10.2 Class-weighting formula

For each language–emotion group, the weight was proportional to the inverse square root of that emotion's frequency relative to the average present class count in that language:

\[
w_{l,c} = \sqrt{\frac{n_l / K_l}{n_{l,c}}}
\]

where:
- \(n_l\) is the number of rows for language \(l\),
- \(K_l\) is the number of emotion classes present in language \(l\),
- \(n_{l,c}\) is the number of rows for language \(l\) and emotion \(c\).

Weights were clipped to a moderate range and normalised to mean one. They were calculated using training data only.

### 10.3 Ablation definitions

Five independent fusion experiments were run:

| Experiment | Configuration | What it tests |
|---|---|---|
| **B0** | Language-conditioned gated fusion, class weights, auxiliary image loss 0.15 | Main weighted gated-fusion control |
| **B1** | Same gate and auxiliary loss, no class weights | Contribution of class weighting |
| **B2** | Weighted gate, no auxiliary image loss | Contribution of auxiliary image supervision |
| **B3** | Weighted concatenation, auxiliary image loss 0.15 | Whether simple concatenation can replace a learned visual gate |
| **B4** | Weighted gate without language conditioning inside the gate | Whether the gate itself needs language input |

In B4, the language embedding was still supplied to the classifier; it was removed only from the gate's input.

### 10.4 How B3 works

B3 is the current best local validation candidate.

Its three representations are:

1. **Adapted text features:** 768-dimensional XLM-R CLS features from the Stage-A LoRA model.
2. **Projected painting features:** 768-dimensional frozen ViT CLS features passed through a trainable projection.
3. **Language embedding:** a learned 32-dimensional vector for the language ID.

These features are concatenated:

\[
z = [z_{\text{text}}; z_{\text{image}}; z_{\text{language}}]
\]

The combined vector has 1,568 dimensions:

\[
768 + 768 + 32 = 1,568
\]

The combined representation is passed to an MLP classifier that predicts one of the eight emotion labels.

B3 does not use a learned gate. Instead, the MLP learns how to use the joined information through its trainable weights. It still uses the auxiliary image-only classifier loss with coefficient 0.15 and the training-only class weights.

### 10.5 Stage-B results

| Experiment | Best epoch | Validation F1-Macro | Gain over Stage-A text |
|---|---:|---:|---:|
| **B3 — weighted concatenation + auxiliary image loss** | 10 | **0.4902** | **+0.0437** |
| B4 — gate without language conditioning | 7 | 0.4901 | +0.0436 |
| B0 — weighted language-conditioned gate | 7 | 0.4901 | +0.0436 |
| B2 — weighted gate without auxiliary image loss | 7 | 0.4876 | +0.0411 |
| B1 — unweighted gate + auxiliary image loss | 9 | 0.4781 | +0.0316 |

### 10.6 What the ablations tell us

**Class weighting helped.** Removing the language × emotion class weights reduced the score from 0.4901 to 0.4781, a difference of 0.0120.

**Auxiliary image supervision helped modestly.** Removing the auxiliary image loss reduced the score from 0.4901 to 0.4876, a difference of 0.0025.

**Language conditioning inside the gate did not demonstrate an advantage in this run.** B4 and B0 both reached 0.4901 at displayed precision.

**Concatenation and gating were effectively tied.** B3 scored 0.4902 and B0 scored 0.4901. The difference of 0.0001 is negligible in a single-seed experiment. It is not evidence that concatenation is statistically superior.

B3 is the numerically highest candidate, while B0 is an effectively tied, simpler gated reference. The result suggests that a complex gate is not necessary to achieve strong multimodal performance in this setup.

### 10.7 Stage-B limitation

The current exported Stage-B notebook contains the ablation summary, per-language results and model weights, but it does not contain a confirmed B3-specific Development submission ZIP or a B3-specific official decoy evaluation.

Therefore, 0.4902 is a local validation score, not a confirmed Codabench Development score for B3.

---

## 11. Stage C — LoRA adaptation of the existing ViT visual encoder

### 11.1 Motivation

The best Stage-B model used a frozen ViT. Stage C tested whether adapting the existing visual encoder to the painting task could improve performance further.

The visual backbone was **not replaced**. It remained `google/vit-base-patch16-224`.

### 11.2 Experiment design

To isolate visual adaptation:
- Stage-A text features were held fixed.
- ViT was initialised from its original pretrained weights.
- LoRA was inserted into query and value projections of ViT layers 8, 9, 10 and 11.
- A fresh gated-fusion head was trained jointly with the ViT LoRA adapters.
- The image processor's 224 × 224 pixel values were cached once for 1,658 unique paintings.

The ViT implementation in the installed Transformers version used `q_proj` and `v_proj` module names, rather than the XLM-R-style `query` and `value` names. The final code discovered and injected LoRA into the eight intended modules.

### 11.3 Training scale

- ViT LoRA rank: 8.
- Adapted blocks: 8–11.
- Trainable ViT LoRA parameters: 98,304.
- Trainable Stage-C fusion-head parameters: 3,016,080.
- Training epochs: 2.
- A100, BF16.
- Stage-C pixel preprocessing: 21.09 minutes.
- Epoch 1: 5.13 minutes.
- Epoch 2: 5.24 minutes.

### 11.4 Stage-C results

| Epoch | Training loss | Validation F1-Macro |
|---|---:|---:|
| 1 | 1.6604 | 0.4594 |
| 2 | 1.4797 | **0.4749** |

Final evaluation:

| Condition/model | Validation F1-Macro |
|---|---:|
| Stage-A text-only | 0.4465 |
| Stage-B B0 frozen-ViT gated fusion | 0.4901 |
| Stage-C ViT-LoRA multimodal | 0.4749 |
| Stage-C image-only auxiliary classifier | 0.2003 |
| Stage-C multimodal with wrong images | 0.4266 |

Stage C was 0.0284 above text-only but 0.0152 below the frozen-ViT B0 control.

### 11.5 Stage-C image-dependence diagnostic

The Stage-C validation real-image versus wrong-image comparison reported:
- Real-image-only correct cases: 906.
- Wrong-image-only correct cases: 525.
- Wrong-image F1-Macro: 0.4266.
- One-sided paired test p-value: approximately \(2.62 \times 10^{-24}\).

This indicates that the adapted multimodal model responded to image identity and performed better with the correct images in this validation diagnostic. However, the Stage-C model still scored below the frozen-ViT B0 model.

### 11.6 Interpretation

The two-epoch visual-adaptation result is promising but inconclusive about whether ViT-LoRA would improve with more training. It did not outperform the frozen-ViT model in the run completed.

The current evidence therefore supports retaining the frozen ViT as the visual encoder for the best local candidate. It does not establish that all visual fine-tuning is harmful; only that this particular two-epoch ViT-LoRA configuration did not beat the frozen-ViT control.

---

## 12. Consolidated experiment comparison

All figures below are local validation scores unless explicitly labelled as the published task reference.

| Experiment | Training fraction | Text-only F1-Macro | Multimodal F1-Macro | Notes |
|---|---:|---:|---:|---|
| Frozen-feature MLP baseline | 20% | 0.2719 | 0.2394 | Both encoders frozen |
| XLM-R LoRA + gated fusion | 20% | 0.3056 | 0.3680 | ViT frozen; multimodal +0.0624 |
| Full-data XLM-R LoRA + gated fusion | 100% | 0.4162 | 0.4676 | Text LoRA 4 epochs; fusion best epoch 7 |
| Stage A continued XLM-R LoRA | 100% | **0.4465** | — | Text checkpoint selected at epoch 8 |
| Stage B B0 weighted gated fusion | 100% | 0.4465 reference | 0.4901 | Frozen ViT |
| Stage B B3 weighted concatenation | 100% | 0.4465 reference | **0.4902** | Best current candidate |
| Stage C ViT-LoRA + gated fusion | 100% | 0.4465 reference | 0.4749 | ViT adapted for 2 epochs |
| Published official ST1 reference | Official baseline | 0.5500 | 0.5350 | Full-fine-tuning task baseline |

The best local candidate, B3, exceeds its Stage-A text-only counterpart by:

\[
0.4902 - 0.4465 = 0.0437
\]

This is an absolute F1-Macro gain of 0.0437 (4.37 percentage points).

It is important not to mix the real-image versus wrong-image scores from different experiments. For example, Stage C's 0.4749/0.4266 comparison belongs to Stage C only; it is not a decoy result for B3.

---

## 13. Clarifying validation, Development and Evaluation/Test

This distinction matters for the report and any presentation.

### 13.1 Training

The 152,447 labelled training rows are used to update trainable model parameters.

### 13.2 Local validation

The 8,057 labelled validation rows (`split == "val"`) are used locally to calculate per-language macro-F1, select checkpoints and compare experiments.

The validation paintings are 86 distinct artworks. This is a relatively small number of unique images compared with the number of annotation rows.

### 13.3 Codabench Development

The repository's Development input file is `phase_inputs/dev/st1_test.csv`. It contains 16,114 rows: the 8,057 real validation examples plus their decoys. The gold labels are not included in the local prediction input file; Codabench evaluates the submitted predictions.

**Important terminology correction:** the official repository states that the Development phase uses the `val` paintings. Therefore, it is misleading to describe the published 0.535 task baseline as necessarily coming from a completely different underlying data split. The official baseline's Development result and our local validation calculation concern the held-out validation data, although the Codabench Development protocol includes the paired decoy input and its own scoring procedure. The published 0.550/0.535 figures are the organisers' reported Development baseline; 0.4902 is our own locally computed validation result.

The published official baseline's 0.522 is its multimodal F1 on the decoy rows. Decoy rows are diagnostic and do not contribute to the official real-example classification score.

No Codabench Development score for B3 has been confirmed in the project records reviewed for this report.

### 13.4 Evaluation/Test

The final Evaluation test data are separate from the training/validation data and are released during the competition Evaluation period. The project has not yet produced a final Evaluation/Test score. A Development ZIP is not a final test result. The repository schedule available at report time lists the ST1/ST2 test inputs for release on 17 January 2027.

---

## 14. Development submission files

Four Development ZIP archives were found in Google Drive and verified by the user with a validation script. Each archive contained exactly:
- `predictions_text.csv`
- `predictions_multimodal.csv`

Each CSV had:
- 16,114 rows.
- 16,114 unique IDs.
- Columns `id,label`.
- Non-missing labels from the eight permitted lowercase emotion names.

### 14.1 Confirmed ZIP locations

The common project root is:

```text
/content/drive/MyDrive/artemotion-28-st1-reproduction/baselines/st1/
```

**1. Fast frozen-feature baseline**

```text
fast_stage1_results/st1_dev_submission_fast.zip
```

Full path:

```text
/content/drive/MyDrive/artemotion-28-st1-reproduction/
baselines/st1/fast_stage1_results/st1_dev_submission_fast.zip
```

**2. 20% XLM-R LoRA + gated fusion**

```text
lora_stage1_results/st1_dev_submission_lora_gated_fusion.zip
```

Full path:

```text
/content/drive/MyDrive/artemotion-28-st1-reproduction/
baselines/st1/lora_stage1_results/st1_dev_submission_lora_gated_fusion.zip
```

**3. Full-data XLM-R LoRA + gated fusion**

```text
full_data_lora_results/st1_dev_submission_full_data_lora.zip
```

Full path:

```text
/content/drive/MyDrive/artemotion-28-st1-reproduction/
baselines/st1/full_data_lora_results/st1_dev_submission_full_data_lora.zip
```

**4. Stage C ViT-LoRA**

```text
continued_lora_eda_vit_lora_experiments/
stage_C_vit_lora/st1_dev_submission_stageC_vit_lora.zip
```

Full path:

```text
/content/drive/MyDrive/artemotion-28-st1-reproduction/
baselines/st1/continued_lora_eda_vit_lora_experiments/
stage_C_vit_lora/st1_dev_submission_stageC_vit_lora.zip
```

### 14.2 Submission that is still needed

The best local validation candidate is Stage B3, but its own Development ZIP has not been confirmed as generated.

The B3 model should produce a separate archive containing both `predictions_text.csv` and `predictions_multimodal.csv`, covering all 16,114 Development IDs including decoys. It should not be represented by the Stage C ZIP, because Stage C is a different model.

The original official-baseline ZIP was also not among the four archives confirmed by the user's recursive ZIP check.

---

## 15. Troubleshooting and implementation issues resolved

The development process involved several environment and model-configuration problems.

### 15.1 Git clone and Drive metadata

An early Git clone into Google Drive was followed by a `git rev-parse HEAD` failure. The workflow was changed to clone the repository into Colab's local filesystem and then copy the source files into Drive, avoiding reliance on Git metadata in the Drive-mounted folder.

### 15.2 Colab reconnect and lost functions

After Colab reconnected, a call to `train_st1_mode('multimodal')` raised `NameError` because runtime memory and function definitions had been reset.

The solution was to make notebooks reconstruct definitions from their setup cells and save persistent checkpoints/features in Google Drive. After reconnecting, the notebook must be rerun from the top to rebuild Python state, while reusing saved caches and checkpoints.

### 15.3 NumPy object-array cache loading

Loading an `.npz` cache with `allow_pickle=False` raised:

```text
ValueError: Object arrays cannot be loaded when allow_pickle=False
```

The cache contained a string/object array for image paths. For these trusted, locally generated caches, the loading code was changed to `allow_pickle=True`. This should only be used for trusted files, because pickle-enabled loading can execute code from malicious files.

### 15.4 ViT LoRA target-module mismatch

The first Stage-C PEFT configuration used XLM-R-style target names (`query`, `value`) and a `layer` naming pattern. The installed ViT model used:

```text
layers.8.attention.q_proj
layers.8.attention.v_proj
...
layers.11.attention.q_proj
layers.11.attention.v_proj
```

The final implementation discovered these exact eight modules and passed their full names to PEFT. Stage C then initialised successfully.

The Hugging Face load report also showed an unexpected classifier head and missing pooler weights. Those warnings were not the cause of the PEFT error; the model's `last_hidden_state` was used for the CLS representation.

---

## 16. How the course material informed the project

The project applied or drew on several concepts from the AIMS Advanced Language and Multimodal Models course. The course repository is available at <https://github.com/shmuhammadd/aims-nlp-course> and the practical index at <https://github.com/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/README.md>.

### Practical 1 — Full fine-tuning on AfriSenti

Relevant concepts:
- Baselines and frozen-encoder feature extraction.
- Full fine-tuning.
- Classification heads.
- Macro-F1 versus weighted F1 and accuracy.
- Tokenisation and token fertility.
- Error analysis and zero-shot transfer.

How it informed this project:
- The initial frozen-feature experiment was the fast diagnostic baseline.
- The official baseline attempt illustrated the computational cost of full fine-tuning.
- The later experiments used macro-F1 because the emotion classes and language groups are imbalanced.
- Caption token lengths were measured to understand whether the 96-token limit was suitable.

### Practical 2 — Adapters and LoRA

Relevant concepts:
- Parameter-efficient fine-tuning.
- Bottleneck adapters.
- LoRA and low-rank matrix updates.
- Trainable parameter count, time and model size.
- Freezing original pretrained weights while training small adaptation parameters.

How it informed this project:
- XLM-R was adapted with LoRA rather than full fine-tuning.
- Rank 8 was used in query/value projections in the top four XLM-R layers.
- Stage C applied LoRA to query/value projections in the top four ViT blocks.
- The experiments compared a fast frozen-feature approach with parameter-efficient adaptation.

### Practical 3 — Getting and preparing data for continued pretraining

Relevant concepts:
- Dataset inventory and filtering.
- Language identification.
- Exact and near-duplicate removal.
- Decontamination.
- Dataset blending and tokenisation.

How it informed this project:
- We inspected label distributions, unique captions, repeated captions and image overlap.
- We normalised Unicode and whitespace before tokenisation.
- We checked whether paintings crossed the train/validation boundary.
- Not every data-pipeline operation from Practical 3 was implemented. In particular, the current project did not complete a full near-duplicate/decontamination audit.

### Practical 8 — CLIP in English and Swahili

Relevant concepts:
- Separate image and text encoders.
- Image–text representation spaces.
- Contrastive learning.
- Vector normalisation and similarity.
- CLIP versus SigLIP 2.
- Retrieval metrics such as Recall@k.

How it informed this project:
- It provided background for image/text representation extraction and multimodal learning.
- It informed future consideration of alternative image–text backbones.
- The current ST1 system did **not** train CLIP or SigLIP2 and did **not** use a contrastive image–text loss. Its visual encoder was ViT-Base/16, and the two modalities were combined through feature concatenation or a learned gate.

### Practical 12 — Spoken visual QA system and evaluation

Relevant concepts listed in the course practical guide:
- Multimodal pipeline construction.
- Paired bootstrap evaluation.
- Error analysis.
- Hallucination probes and system-card thinking.

How it informs the next step:
- The validation set has many annotations but relatively few unique paintings, so uncertainty should be estimated at the painting level.
- Paired/clustered evaluation is important when comparing real-image and wrong-image predictions.
- We still need to extract concrete misclassified examples and inspect the caption, painting, gold emotion, predicted emotion and language.

### Broader course principles used

The course emphasises using the right metric, measuring model adaptation cost, checking language-related differences, and using paired significance tests when appropriate. The project applied the official hierarchical macro-F1 metric and image-pair diagnostics, but multi-seed and painting-level uncertainty analysis are still outstanding.

---

## 17. What the experiments establish

The evidence to date supports the following conclusions.

1. **More task-specific text adaptation helped.** Full-data XLM-R LoRA improved text-only validation F1 from 0.4162 at epoch 4 to 0.4465 after continuing through epoch 8.

2. **The multimodal model can outperform text-only.** The best local candidate, B3, scored 0.4902 versus 0.4465 for the Stage-A text-only model, a +0.0437 absolute F1-Macro gain.

3. **Image-dependence has supporting evidence in earlier gated experiments and Stage C.** Those experiments produced real-image/wrong-image differences on labelled validation data. However, a B3-specific official Development decoy result is still required.

4. **Class weighting matters.** Removing class weights reduced the weighted-gate ablation from 0.4901 to 0.4781.

5. **The auxiliary image loss had a smaller effect.** Removing it reduced B0 from 0.4901 to 0.4876.

6. **A learned gate was not necessary to reach the best observed score.** B3 concatenation achieved 0.4902, while B0 gating reached 0.4901. These are effectively tied in a single-seed experiment.

7. **The current ViT-LoRA run did not beat frozen ViT.** Stage C reached 0.4749 after two epochs, below B0's 0.4901. It did exceed text-only, and its wrong-image diagnostic showed sensitivity to image identity, but it is not the best model.

---

## 18. Limitations and unresolved questions

### 18.1 Single random seed

The main experiments used seed 42. One run does not establish that a difference of 0.0001 between B3 and B0 is reproducible.

The leading B3 and B0 experiments should be repeated with multiple seeds, and results should be reported as mean and standard deviation.

### 18.2 Painting-level dependence

The local validation set contains 8,057 annotations from only 86 unique paintings. Annotation rows sharing a painting are not independent.

Row-level paired significance tests can therefore overstate certainty. Future image-dependence analyses should use painting-level aggregation or cluster bootstrap/permutation methods.

### 18.3 B3 Development evaluation outstanding

B3 is the best local validation candidate, but its own Development submission ZIP has not been confirmed. The four verified ZIPs belong to earlier systems, including Stage C.

### 18.4 Per-language and per-emotion evidence

The Stage-B notebook saved per-language ablation tables. However, the currently reviewed export does not establish a reliable B3 win count against text-only for all 28 languages, nor does it provide per-emotion F1 comparisons for B3 against the official baseline.

The presentation should not claim a specific number of B3 language wins or that B3 is best for particular emotions without extracting and comparing those results.

### 18.5 Stage C is under-explored

Stage C was trained for only two epochs. Its result is below frozen ViT, but this does not establish that ViT-LoRA would never help. A cautious continuation from the saved best Stage-C checkpoint could be tested, with the frozen-ViT model retained as the control.

### 18.6 Error examples not yet extracted

The project has confusion matrices and classification reports, but two carefully selected concrete error examples have not been extracted and verified for the final presentation. They should include the painting, caption, language, gold label, model prediction and explanation of the likely failure.

### 18.7 Cultural interpretation

A label is an annotation associated with a caption–painting instance. It should not be described as an objective or universal emotional meaning of the artwork. Performance differences across languages should be discussed cautiously and not treated as proof of fixed cultural traits.

### 18.8 Image rights and annotation licence

The ArtEmotion-28 repository states that the annotations are released under CC BY 4.0. The paintings are WikiArt/third-party images and are not automatically relicensed by the dataset release. The project should respect the image sources and their original rights.

---

## 19. Current project status

### Current best model

**Stage B3 — weighted concatenation-based multimodal fusion**

- Text: full-data XLM-R LoRA, selected after Stage A continuation through epoch 8.
- Image: frozen ViT-Base/16 CLS features, projected into the text feature space.
- Language: learned 32-dimensional language embedding.
- Fusion: concatenate 768-D text + 768-D projected image + 32-D language = 1,568-D vector.
- Classifier: MLP.
- Training: full 152,447-row training split, training-only language × emotion weighting and auxiliary image classification loss 0.15.
- Local validation: **0.4902 F1-Macro**.
- Text-only comparison: **0.4465 F1-Macro**.
- Absolute gain: **+0.0437**.

### Current best control

**B0 — weighted language-conditioned gated fusion**, at 0.4901. It is effectively tied with B3 and should remain an important control.

### Current non-best visual adaptation experiment

**Stage C — ViT-LoRA + gated fusion**, at 0.4749 after two epochs. It has not replaced the frozen-ViT model.

### Confirmed Development archives

Four ZIPs have been verified:
1. Fast frozen-feature baseline.
2. 20% LoRA + gated fusion.
3. Full-data LoRA + gated fusion.
4. Stage C ViT-LoRA.

Each contains `predictions_text.csv` and `predictions_multimodal.csv`, each with 16,114 unique IDs.

**Still outstanding:** generate and validate a separate B3 Development ZIP. Do not submit Stage C's ZIP as if it were B3.

---

## 20. Recommended next steps

The next phase should prioritise verification and reliability over adding another backbone immediately.

### Step 1 — Generate B3 Development predictions

Load the saved best B3 concatenation model, the selected Stage-A text model/features and frozen ViT feature cache. Generate:
- `predictions_text.csv`
- `predictions_multimodal.csv`

Check that each file contains all 16,114 Development IDs exactly once and only the eight permitted labels. Package both CSVs at the root of one ZIP.

### Step 2 — Run the B3-specific decoy audit

Use the B3 multimodal model to compare its predictions on real and decoy images. Verify text-only prediction agreement. Do not infer which row is real from its ID; use the official pair/scoring protocol.

### Step 3 — Repeat B3 and B0 across multiple seeds

B3 and B0 are almost tied. Repeat both with at least three seeds using the same data split and evaluation procedure. Report mean and standard deviation, and compare their painting-level uncertainty intervals.

### Step 4 — Add painting-level evaluation

Use a painting-clustered bootstrap or paired permutation procedure for:
- B3 versus text-only.
- B3 versus B0.
- Real-image versus wrong-image performance.

This is important because 8,057 validation rows come from only 86 paintings.

### Step 5 — Extract and inspect errors

Create an error table with:
- Painting.
- Caption.
- Language.
- Gold emotion.
- Predicted emotion.
- Correct/incorrect status.
- Whether the text-only and multimodal predictions differ.

Inspect errors by language and emotion before making stronger claims about cultural or emotion-specific behaviour.

### Step 6 — Only then decide on another visual backbone

The current evidence does not yet justify replacing ViT with CLIP or SigLIP2. First establish that B3 is stable and genuinely passes the Development decoy requirement. Then use the same text features and validation protocol to test another visual backbone as a separate experiment.

---

## 21. Key numbers to retain

| Item | Value |
|---|---:|
| Languages | 28 |
| ST1 emotion classes | 8 |
| Training rows | 152,447 |
| Validation rows | 8,057 |
| Validation paintings | 86 |
| Development input rows, including decoys | 16,114 |
| Training paintings | 1,572 |
| Training anger rows | 3,433 |
| Training contentment rows | 49,702 |
| LoRA rank | 8 |
| LoRA-adapted XLM-R layers | 8–11 |
| XLM-R text feature size | 768 |
| ViT image feature size | 768 |
| Language embedding size | 32 |
| B3 concatenated feature size | 1,568 |
| Previous frozen-feature text / multimodal | 0.2719 / 0.2394 |
| 20% LoRA text / multimodal | 0.3056 / 0.3680 |
| Full-data LoRA text / multimodal | 0.4162 / 0.4676 |
| Stage-A continued text | 0.4465 |
| B0 weighted gate | 0.4901 |
| B1 no class weights | 0.4781 |
| B2 no auxiliary image loss | 0.4876 |
| B3 weighted concatenation | **0.4902** |
| B4 gate without language conditioning | 0.4901 |
| Stage C ViT-LoRA | 0.4749 |
| Official task baseline text / multimodal | 0.550 / 0.535 |

---

## 22. Primary references and project artefacts

### Shared task and dataset

- [ArtEmotion-28 repository and task description](https://github.com/artemotion-28/artemotion-28)
- [ArtEmotion-28 ST1 baseline code](https://github.com/artemotion-28/artemotion-28/tree/main/baselines/st1)
- [ArtEmotion-28 participation and evaluation instructions](https://mmcultureqa-semeval27.github.io/participate/)

### Course materials and practicals

- [Advanced Language and Multimodal Models — course materials](https://sites.google.com/aims.ac.za/advanced-language/class-materials?authuser=0)
- [AIMS NLP course repository](https://github.com/shmuhammadd/aims-nlp-course)
- [Practicals guide](https://github.com/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/README.md)
- [Practical 1 — Full fine-tuning on AfriSenti](https://github.com/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/01_full_finetuning_afrisenti.ipynb)
- [Practical 2 — Adapters and LoRA](https://github.com/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/02_adapters_and_lora.ipynb)
- [Practical 3 — Data preparation pipeline](https://github.com/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/03_cpt_data_pipeline.ipynb)
- [Practical 8 — CLIP in English and Swahili](https://github.com/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/08_clip_retrieval_english_swahili.ipynb)
- [Practical 12 — Spoken visual QA and evaluation](https://github.com/shmuhammadd/aims-nlp-course/blob/main/AIMS2026/practical/12_spoken_visual_qa_system.ipynb)

### Notebooks and reports generated during this project

- `ArtEmotion28_ST1_Fast_Stage1_A100_T4.ipynb` — frozen-feature 20% diagnostic.
- `ArtEmotion28_ST1_LoRA_GatedFusion_A100_T4.ipynb` — 20% XLM-R LoRA + gated fusion.
- Full-data continuation notebook — 100% training rows with XLM-R LoRA + gated fusion.
- `ArtEmotion28_ST1_StageA_StageB_StageC_Experiments.ipynb` — Stage A continued text LoRA, Stage B EDA/ablations, Stage C ViT-LoRA.
- `Samuel Oyeneye ArtEmotion-28 Slide.pptx` — latest oral examination presentation.
- `ArtEmotion28_ST1_Presenter_Notes_and_QA_Guide.docx` — detailed presenter notes and examiner questions.

---

## Final project statement

The project shows that parameter-efficient adaptation of a multilingual text encoder, combined with frozen painting representations and language information, can improve multimodal emotion classification over a text-only system on the ArtEmotion-28 ST1 held-out validation split.

The strongest observed candidate is B3, which concatenates adapted XLM-R text features, projected frozen ViT painting features and a learned language embedding before an MLP classifier. It reaches **0.4902 mean per-language macro-F1**, compared with **0.4465** for its text-only counterpart.

The current evidence also shows that class weighting is useful, while simple concatenation and gated fusion are effectively tied in the present single-seed ablation. The two-epoch ViT-LoRA experiment did not beat the frozen-ViT control.

The next priority is not another architecture change. It is to validate B3 through its own Development submission and decoy test, repeat the leading experiments across seeds, quantify uncertainty at the painting level, and inspect concrete language/emotion errors. Only after those checks should a different visual backbone or further visual adaptation be considered.
