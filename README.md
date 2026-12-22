# TinyLlama 1.1B Fine-Tuning with QLoRA

**Fine-tuning a small language model to generate relevant tags for English quotes.**

**Tech Stack:** Python · PyTorch · Hugging Face Transformers · PEFT · TRL · bitsandbytes · Google Colab

## Overview

I fine-tuned *A potentially unsafe link has been removed* on the *A potentially unsafe link has been removed* to generate short, comma-separated tags from an input quote.

The goal was to build an end-to-end, memory-efficient LLM fine-tuning pipeline and evaluate how task-specific training changes model behavior.

I used **QLoRA**, which combines 4-bit quantization of the frozen base model with small trainable LoRA adapters.

### Example from Validation

**Input Quote:**
> If you don't go after what you want, you'll never have it. If you don't ask, the answer is always no. If you don't step forward, you're always in the same place.

**Expected Tags:** `inspirational`

**Fine-Tuned Prediction:** `inspirational`

## Project Highlights

- **2,508 examples:** 2,006 training, 251 validation, 251 testing.
- **4-bit NF4 QLoRA:** Double quantization and GPU-aware BF16/FP16 computation.
- **0.2777% trainable parameters:** 3,063,808 out of 1,103,112,192 reported parameters.
- **Completion-only SFT:** Verified that prompt tokens were excluded from training loss.
- **Real debugging:** Corrected a model that repeated the prompt instead of generating tags.

## How It Works

1. **Data Preparation:** Split the dataset and convert each quote/tag record into a prompt and expected completion.
2. **Prompt Formatting:** Apply TinyLlama's native chat template for consistent training and inference.
3. **Quantization:** Load supported base-model weights in 4-bit NF4 using bitsandbytes.
4. **LoRA Adapters:** Train adapters on query, key, and value projection layers while keeping base weights frozen.
5. **Fine-Tuning:** Use TRL SFTTrainer with completion-only loss and validation monitoring.
6. **Evaluation:** Generate tags on held-out quotes and compare the original and fine-tuned models using the same prompt and decoding settings.
7. **Model Saving:** Save the LoRA adapter and tokenizer for reuse with the original base model.

### Training Configuration

| Setting | Value |
|---|---|
| Base Model | TinyLlama-1.1B-Chat-v1.0 |
| Dataset | Abirate/english_quotes |
| Quantization | 4-bit NF4 + Double Quantization |
| LoRA Rank / Alpha | 16 / 32 |
| Target Modules | q_proj, k_proj, v_proj |
| LoRA Dropout | 0.05 |
| Trainable Parameters | 3.06M (0.2777%) |
| Epochs | 2 |
| Batch Size / Gradient Accumulation | 1 / 4 |
| Learning Rate | 2e-4 |
| Training Objective | NLL with Completion-Only Loss |

## Engineering Challenge: Prompt Repetition

**Problem:** My first fine-tuned model completed training but repeated the instruction and quote instead of producing tags.

**Investigation:** I inspected formatted examples, chat markers, token IDs, and training labels. The initial setup used non-native chat markers and included prompt tokens in the training loss.

**Solution:**
- Switched to TinyLlama's native chat template.
- Separated prompt and completion fields.
- Enabled completion-only loss.
- Verified the unmasked training labels.
- Retrained fresh LoRA adapters.

**Result:** All five inspected validation outputs were tag-formatted rather than prompt repetitions.

Some matched reference tags, while others were partial or incorrect. Since multiple fixes were applied together, the improvement cannot be attributed to a single change.

## Validation Results

| Quote Context | Expected Tags | Predicted Tags | Result |
|---|---|---|---|
| Motivational | inspirational | inspirational | Exact Match |
| Harry Potter | harry-potter, hagrid, humor (among others) | harry-potter, humor, hagrid, humor (among others) | Partial Match |
| Jane Austen | elizabeth-bennet, jane-austen | humor, life | No Exact Match |
| Prejudice | humor, sinister | prejudice | No Exact Match |
| Relationships | dating, humor, relationships, soulmates | guys, girlfriends, humor, soulmates | Partial Match |

**Key Finding:** The corrected model generated tags instead of repeating the prompt, but exact reference-tag matching remained inconsistent.

These are five qualitative validation examples, not full test-set metrics.

The notebook also includes an original-vs-fine-tuned model comparison workflow. Aggregate test accuracy or F1 improvement is not claimed without verified measurements.

## How to Run

1. Open the notebook in **Google Colab** with a compatible GPU.
2. Install the tested versions of PyTorch, Transformers, Datasets, PEFT, TRL, Accelerate, and bitsandbytes.
3. Execute the notebook cells in order, from dataset preparation through model loading and trainer initialization.
4. Verify completion-only label masking before training.
5. Fine-tune the model and save the LoRA adapter.
6. Run validation and test inference using consistent generation settings.

**Note:** Pin tested dependency versions before publishing. The saved LoRA adapter requires the original TinyLlama base model for inference.

## Limitations and Future Work

- Dataset tags include themes, authors, and fictional characters, making exact matching challenging.
- Random splitting does not completely prevent duplicate-quote leakage.
- Some generated tags are duplicated or missing.
- Future evaluation will include precision, recall, F1-score, exact-match rate, and output-format checks on the full test set.
- Further experiments can compare LoRA vs QLoRA, different ranks, target modules, GPU memory usage, and inference latency.

## References

* https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0 *
* https://huggingface.co/datasets/Abirate/english_quotes *
* https://huggingface.co/docs/peft/index *
* https://huggingface.co/docs/trl/sft_trainer *
* https://huggingface.co/docs/transformers/quantization/bitsandbytes) *
