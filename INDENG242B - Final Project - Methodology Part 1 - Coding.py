from transformers import GPT2Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

from datasets import load_dataset
ds = load_dataset("codeparrot/codeparrot-clean-train", split="train[:1%]")
train_test = ds.train_test_split(test_size=0.1, seed=42)
train_val = train_test["train"].train_test_split(test_size=0.05, seed=42)
train_ds = train_val["train"]
val_ds = train_val["test"]
test_ds = train_test["test"]

def tokenize(example):
    return tokenizer(example["content"], truncation=True, max_length=1024, padding="max_length", return_tensors="pt")
train_ds = train_ds.map(tokenize, batched=True)
val_ds = val_ds.map(tokenize, batched=True)
test_ds = test_ds.map(tokenize, batched=True)

from transformers import GPT2Config, GPT2LMHeadModel
config = GPT2Config(vocab_size=50257, n_embd=512, n_layer=4, n_head=8, n_inner=2048, n_positions=1024, activation_function="gelu", resid_pdrop=0.0, attn_pdrop=0.0)
model = GPT2LMHeadModel(config)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

from torch.utils.data import DataLoader
import torch
BATCH_SIZE = 16
NUM_EPOCHS = 3
train_ds.set_format(type="torch", columns=["input_ids", "attention_mask"])
val_ds.set_format(type="torch", columns=["input_ids", "attention_mask"])
test_ds.set_format(type="torch", columns=["input_ids", "attention_mask"])
train_dataloader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dataloader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_dataloader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
total_steps = len(train_dataloader) * NUM_EPOCHS
warmup_steps = int(0.01 * total_steps)
scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

import torch
best_val_loss = float("inf")
patience = 3
patience_counter = 0
for epoch in range(NUM_EPOCHS):
    model.train()
    for batch in train_dataloader:
        optimizer.zero_grad()
        outputs = model(input_ids=batch["input_ids"], labels=batch["input_ids"])
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  
        optimizer.step()
        scheduler.step()
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_dataloader:
            outputs = model(input_ids=batch["input_ids"], labels=batch["input_ids"])
            val_loss += outputs.loss.item()
    val_loss /= len(val_dataloader)
    val_perplexity = torch.exp(torch.tensor(val_loss))
    print(f"Epoch {epoch}: val_loss={val_loss:.4f}, perplexity={val_perplexity:.4f}")
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "best_model.pt")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered")
            break

import math
def evaluate_perplexity(model, dataloader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for batch in dataloader:
            outputs = model(input_ids=batch["input_ids"], labels=batch["input_ids"])
            total_loss += outputs.loss.item()
    avg_loss = total_loss / len(dataloader)
    perplexity = math.exp(avg_loss)
    return perplexity
test_perplexity = evaluate_perplexity(model, test_dataloader)
print(f"Test Perplexity: {test_perplexity:.4f}")