# ========================================
# MEDICAL FINE-TUNING WITH QLORA USING UNSLOTH
# For Google Colab with GPU
# ========================================

# ========================================
# STEP 1: Install Required Libraries
# ========================================
print("📦 Installing Unsloth and dependencies...")
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install --no-deps xformers "trl<0.9.0" peft accelerate bitsandbytes

# ========================================
# STEP 2: Import Libraries
# ========================================
from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

print("✅ Libraries imported successfully!")

# ========================================
# STEP 3: Configuration
# ========================================
max_seq_length = 2048  # Choose any! Auto support RoPE Scaling
dtype = None  # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
load_in_4bit = True  # Use 4bit quantization to reduce memory usage

# Model selection
model_name = "unsloth/Meta-Llama-3.1-8B-bnb-4bit"  # 4-bit quantized Llama 3
# Alternative: "unsloth/mistral-7b-bnb-4bit" or "unsloth/deepseek-r1-distill-llama-8b"

print(f"🚀 Using model: {model_name}")

# ========================================
# STEP 4: Load Base Model
# ========================================
print("📥 Loading base model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

print("✅ Model loaded successfully!")

# ========================================
# STEP 5: Configure LoRA Adapters
# ========================================
print("🔧 Configuring LoRA adapters...")
model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # LoRA rank
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,  # Supports any, but = 0 is optimized
    bias="none",  # Supports any, but = "none" is optimized
    use_gradient_checkpointing="unsloth",  # True or "unsloth" for very long context
    random_state=3407,
    use_rslora=False,  # Support rank stabilized LoRA
    loftq_config=None,  # And LoftQ
)

print("✅ LoRA adapters configured!")

# ========================================
# STEP 6: Prepare Medical Dataset
# ========================================
print("📚 Loading medical dataset...")

# Medical Q&A formatting template
alpaca_prompt = """Below is an instruction that describes a medical question. Write a response that appropriately answers the question.

### Instruction:
{}

### Response:
{}"""

# Format dataset function
def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    outputs = examples["output"]
    texts = []
    for instruction, output in zip(instructions, outputs):
        text = alpaca_prompt.format(instruction, output)
        texts.append(text)
    return {"text": texts}

# Load medical dataset
# Using a public medical Q&A dataset from HuggingFace
try:
    dataset = load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split="train[:5000]")
    print(f"✅ Dataset loaded! Total samples: {len(dataset)}")
except:
    print("⚠️ Using alternative medical dataset...")
    # Alternative: Create sample medical dataset
    sample_data = {
        "instruction": [
            "What are the symptoms of diabetes?",
            "How to treat a common cold?",
            "What causes high blood pressure?",
            "Explain the stages of cancer.",
            "What is the difference between Type 1 and Type 2 diabetes?"
        ],
        "output": [
            "Common symptoms of diabetes include increased thirst, frequent urination, extreme hunger, unexplained weight loss, fatigue, blurred vision, and slow-healing sores.",
            "Treatment for common cold includes rest, staying hydrated, using over-the-counter medications for symptom relief, and consuming warm liquids. Most colds resolve within 7-10 days.",
            "High blood pressure can be caused by obesity, excessive salt intake, lack of physical activity, smoking, alcohol consumption, stress, and genetic factors.",
            "Cancer stages range from Stage 0 (carcinoma in situ) to Stage IV (advanced cancer that has spread to distant organs). Staging helps determine treatment options and prognosis.",
            "Type 1 diabetes is an autoimmune condition where the body doesn't produce insulin, typically diagnosed in children. Type 2 diabetes is when the body doesn't use insulin properly, often related to lifestyle factors."
        ]
    }
    from datasets import Dataset
    dataset = Dataset.from_dict(sample_data)
    # Duplicate for training
    dataset = dataset.map(lambda x: x, batched=False).select(range(len(dataset) * 100))

# Format dataset
dataset = dataset.map(formatting_prompts_func, batched=True)

print("✅ Dataset formatted for training!")

# ========================================
# STEP 7: Configure Training Arguments
# ========================================
print("⚙️ Configuring training parameters...")

training_args = TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    warmup_steps=5,
    max_steps=60,  # Use max_steps for quick training
    learning_rate=2e-4,
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    logging_steps=1,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    output_dir="outputs",
    report_to="none",  # Disable wandb logging
)

# ========================================
# STEP 8: Initialize Trainer
# ========================================
print("🏋️ Initializing trainer...")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=2,
    packing=False,  # Can make training 5x faster for short sequences
    args=training_args,
)

print("✅ Trainer initialized!")

# ========================================
# STEP 9: Train the Model
# ========================================
print("🚀 Starting training...")
print("=" * 60)

# Show GPU memory before training
gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
print(f"Starting GPU memory = {start_gpu_memory} GB.")
print("=" * 60)

# Train
trainer_stats = trainer.train()

# Show GPU memory after training
used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
used_memory_for_training = round(used_memory - start_gpu_memory, 3)
used_percentage = round(used_memory / max_memory * 100, 3)
training_time = trainer_stats.metrics['train_runtime']

print("=" * 60)
print(f"✅ Training completed!")
print(f"Peak reserved memory = {used_memory} GB.")
print(f"Memory used for training = {used_memory_for_training} GB.")
print(f"Percentage of max memory used = {used_percentage} %.")
print(f"Training time = {training_time:.2f} seconds.")
print("=" * 60)

# ========================================
# STEP 10: Test the Fine-tuned Model
# ========================================
print("\n🧪 Testing the fine-tuned model...")

# Enable inference mode
FastLanguageModel.for_inference(model)

# Test queries
test_questions = [
    "What are the early signs of heart disease?",
    "How can I lower my cholesterol naturally?",
    "What is hypertension and how is it treated?",
]

print("\n" + "=" * 60)
print("MODEL RESPONSES TO MEDICAL QUERIES:")
print("=" * 60)

for question in test_questions:
    print(f"\n❓ Question: {question}")
    print("-" * 60)
    
    # Format input
    inputs = tokenizer(
        [alpaca_prompt.format(question, "")],
        return_tensors="pt"
    ).to("cuda")
    
    # Generate response
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        use_cache=True,
        temperature=0.7,
        top_p=0.9
    )
    
    # Decode and display
    response = tokenizer.batch_decode(outputs)[0]
    # Extract only the response part
    if "### Response:" in response:
        response = response.split("### Response:")[1].split("</s>")[0].strip()
    
    print(f"💡 Response: {response}\n")

print("=" * 60)

# ========================================
# STEP 11: Save the Fine-tuned Model
# ========================================
print("\n💾 Saving the fine-tuned model...")

# Save LoRA adapters
model.save_pretrained("medical_lora_model")
tokenizer.save_pretrained("medical_lora_model")

print("✅ Model saved to 'medical_lora_model' directory!")

# Optional: Save to HuggingFace Hub (commented out)
# model.push_to_hub("your_username/medical-llama-3-lora", token="your_token")
# tokenizer.push_to_hub("your_username/medical-llama-3-lora", token="your_token")

print("\n🎉 Fine-tuning complete! You can now download the model from the files panel.")

# ========================================
# STEP 12: Download Model (Optional)
# ========================================
print("\n📦 To download your model:")
print("1. Click on the folder icon in the left sidebar")
print("2. Navigate to 'medical_lora_model' folder")
print("3. Right-click and select 'Download'")
print("\nYou can also zip it using:")
print("!zip -r medical_lora_model.zip medical_lora_model/")

# ========================================
# PERFORMANCE METRICS
# ========================================
print("\n" + "=" * 60)
print("📊 TRAINING SUMMARY")
print("=" * 60)
print(f"Model: {model_name}")
print(f"Training samples: {len(dataset)}")
print(f"Training steps: {training_args.max_steps}")
print(f"Learning rate: {training_args.learning_rate}")
print(f"LoRA rank: 16")
print(f"Quantization: 4-bit")
print(f"Training time: {training_time:.2f} seconds")
print(f"GPU memory used: {used_memory_for_training} GB")
print("=" * 60)