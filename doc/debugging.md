# Debugging the TinyLlama QLoRA Fine-Tuning Pipeline

## 1. Problem

I fine-tuned **TinyLlama-1.1B-Chat-v1.0** using the **Abirate/english_quotes** dataset to generate comma-separated tags from English quotes.

The initial training completed successfully, and the training loss decreased. However, during validation, the model **repeated the input instruction and quote instead of generating the expected tags**.

This demonstrated that successful training execution and decreasing loss do not necessarily indicate correct model behavior.

## 2. Investigation

I reproduced the issue using held-out validation examples and inspected the training pipeline.

| Check | Finding |
|---|---|
| Model predictions | Repeated instructions and quotes |
| Training format | Used conversation markers inconsistent with TinyLlama's native chat template |
| Training labels | Prompt and quote tokens contributed to the training loss |
| Training objective | Full-sequence prediction was not aligned with the intended quote-to-tag task |

I inspected the processed training dataset, including `input_ids` and `labels`.

The investigation confirmed that the initial training objective included the instruction and quote tokens along with the expected tags.

## 3. Solution Implemented

I corrected the fine-tuning pipeline by:

1. **Using TinyLlama's native chat template** instead of manually constructing conversation markers.
2. **Separating prompts and completions** to distinguish input context from expected responses.
3. **Enabling completion-only loss** to exclude prompt tokens from the training objective.
4. **Verifying token-level labels** before retraining.
5. **Retraining fresh LoRA adapters** using the corrected configuration.

### Verification

After applying the corrections, I inspected the loss-bearing token positions.

**Observed output:**

`infatuation, life, love, self-sacrifice</s>`

This confirmed that the inspected example's training loss was calculated on the expected tags and EOS token, rather than the instruction and quote.

The corrections were applied together, so the improvement cannot be attributed to one individual change.

## 4. Second Issue: Saved Adapter Produced Identical Predictions

During a later evaluation, the original pretrained model and the supposedly fine-tuned model produced nearly identical responses across the test dataset.

To investigate, I performed a controlled comparison with the LoRA adapter enabled and disabled.

### Diagnostic Results

| Diagnostic | Observation |
|---|---|
| LoRA ON vs OFF generation | Identical responses |
| Maximum logit difference | 0.0 |
| Mean logit difference | 0.0 |
| Inspected LoRA B matrices | Mean and maximum absolute values of 0.0 |

In standard LoRA, B matrices are initialized to zero and are expected to receive updates during training.

The zero-valued matrices suggested that the loaded adapter was untrained, ineffective, or not the intended trained checkpoint.

**The exact cause of the zero weights was not conclusively established.**

## 5. Corrective Action and Results

I retrained the model and regenerated the validation and test predictions.

### Validation

- Generated predictions for all **251 validation examples**.
- The inspected examples produced tag-formatted responses rather than repeating the full prompt.
- Some predictions matched reference tags, while others showed partial or no exact overlap.

### Testing

- Generated fine-tuned predictions for all **251 held-out test examples**.
- The first inspected predictions included:
  - `books, humor`
  - `family, friends, love`
  - `inspirational`
  - `music`

These observations demonstrated improved output-format behavior in the inspected examples.

However, aggregate accuracy or F1 improvement over the pretrained model has not been established without a verified final comparison.

## 6. Key Engineering Learnings

**1. Training loss alone is insufficient.**  
Model outputs must be inspected to verify that training achieved the intended behavior.

**2. Training labels must match the task objective.**  
Token-level label inspection helped identify that the model was learning to predict prompt text unnecessarily.

**3. Chat-template consistency matters.**  
Training and inference should use the conversation structure expected by the pretrained model.

**4. Saved adapters require verification.**  
Successful saving and loading do not automatically prove that adapter weights contain meaningful learned updates.

**5. Evaluation must be evidence-based.**  
Generating relevant tags and matching reference labels are different measures of model quality.

## Conclusion

This debugging process strengthened the reliability of the fine-tuning workflow through systematic investigation, training-objective correction, adapter inspection, and validation.

The project demonstrates practical experience in **LLM debugging, parameter-efficient fine-tuning, token-level loss verification, and evidence-based model evaluation**.
