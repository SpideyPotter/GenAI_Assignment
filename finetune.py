import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# ── Config ────────────────────────────────────────────────
MODEL_ID    = "meta-llama/Llama-3.1-8B-Instruct"
DATASET_DIR = "final_dataset"
OUTPUT_DIR  = "agribot_llama3"
MAX_SEQ_LEN = 1024

# ── QLoRA config ──────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit              = True,
    bnb_4bit_quant_type       = "nf4",
    bnb_4bit_compute_dtype    = torch.bfloat16,
    bnb_4bit_use_double_quant = True,
)

# ── Load tokenizer ────────────────────────────────────────
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "right"

# ── Load model in 4-bit ───────────────────────────────────
print("Loading model in 4-bit...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config = bnb_config,
    device_map          = "cuda",
    torch_dtype         = torch.bfloat16,
    attn_implementation="eager",
)
model = prepare_model_for_kbit_training(model)

# ── LoRA config ───────────────────────────────────────────
lora_config = LoraConfig(
    r              = 32,        # rank — good balance for 8B
    lora_alpha     = 64,        # scaling = alpha/r = 2
    target_modules = [          # LLaMA-3 attention + MLP layers
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout   = 0.05,
    bias           = "none",
    task_type      = "CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ── Load dataset ──────────────────────────────────────────
print("Loading dataset...")
train_dataset = load_from_disk(f"{DATASET_DIR}/train")
val_dataset   = load_from_disk(f"{DATASET_DIR}/val")
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

# ── Training arguments ────────────────────────────────────
training_args = TrainingArguments(
    output_dir                  = OUTPUT_DIR,
    num_train_epochs            = 3,
    per_device_train_batch_size = 2,
    per_device_eval_batch_size  = 2,
    gradient_accumulation_steps = 8,       # effective batch = 16
    gradient_checkpointing      = True,
    optim                       = "paged_adamw_8bit",
    learning_rate               = 2e-4,
    lr_scheduler_type           = "cosine",
    warmup_ratio                = 0.05,
    bf16                        = True,
    logging_steps               = 10,
    eval_steps                  = 100,
    save_steps                  = 200,
    eval_strategy         = "steps",
    save_strategy               = "steps",
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    report_to                   = "none",   # set to "wandb" if you want logging
    save_total_limit            = 2,
    dataloader_num_workers      = 2,
)

def formatting_func(example):
    return example["text"]

# ── Trainer ───────────────────────────────────────────────
trainer = SFTTrainer(
    model           = model,
    args            = training_args,
    train_dataset   = train_dataset,
    formatting_func = formatting_func,
    eval_dataset    = val_dataset,
)

# ── Train ─────────────────────────────────────────────────
print("\nStarting training...")
trainer.train()

# ── Save final model ──────────────────────────────────────
print("\nSaving final model...")
trainer.save_model(f"{OUTPUT_DIR}/final")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")
print(f"Model saved to {OUTPUT_DIR}/final")
