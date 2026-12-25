"""Dynamic MLM training collation and deterministic evaluation collation."""

import torch
from transformers import DataCollatorForLanguageModeling


class TrainEvalMLMCollator:
    """Use dynamic masking for training and precomputed labels for evaluation."""

    def __init__(self, tokenizer, mlm_probability: float = 0.15):
        self.tokenizer = tokenizer
        self.train_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=mlm_probability,
            pad_to_multiple_of=8,
        )

    def __call__(self, features):
        if "labels" in features[0]:
            batch = self.tokenizer.pad(
                [{"input_ids": item["input_ids"]} for item in features],
                padding=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
            labels = torch.full_like(batch["input_ids"], -100)
            for row_index, item in enumerate(features):
                row = torch.as_tensor(item["labels"], dtype=torch.long)
                if self.tokenizer.padding_side == "right":
                    labels[row_index, : len(row)] = row
                else:
                    labels[row_index, -len(row) :] = row
            batch["labels"] = labels
            return batch

        batch = self.train_collator(features)
        labels, input_ids = batch["labels"], batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        special_ids = torch.tensor(
            self.tokenizer.all_special_ids, device=input_ids.device, dtype=input_ids.dtype
        )
        for row_index in range(input_ids.size(0)):
            if torch.any(labels[row_index] != -100):
                continue
            eligible = torch.ones_like(input_ids[row_index], dtype=torch.bool)
            if attention_mask is not None:
                eligible &= attention_mask[row_index].bool()
            for special_id in special_ids:
                eligible &= input_ids[row_index] != special_id
            candidates = torch.where(eligible)[0]
            if candidates.numel():
                position = candidates[
                    torch.randint(candidates.numel(), (1,), device=candidates.device)
                ]
                labels[row_index, position] = input_ids[row_index, position]
                input_ids[row_index, position] = self.tokenizer.mask_token_id
        return batch
