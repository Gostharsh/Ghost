from transformers import BertForQuestionAnswering, BertTokenizer, Trainer, TrainingArguments, DataCollatorWithPadding
from datasets import load_dataset

# Load pre-trained BERT tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-large-uncased')

# Load pre-trained BERT model
model = BertForQuestionAnswering.from_pretrained('bert-large-uncased')

# Initialize the data collator after the tokenizer is defined
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Load your dataset in SQuAD format or use an existing one
dataset = load_dataset('squad')

# Tokenize the dataset
def preprocess_data(examples):
    questions = examples['question']
    contexts = examples['context']
    inputs = tokenizer(questions, contexts, truncation=True, padding='max_length', return_tensors='pt')
    return inputs

# Tokenize the dataset
tokenized_dataset = dataset.map(preprocess_data, batched=True)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',          # Output directory
    evaluation_strategy="epoch",     # Evaluate every epoch
    per_device_train_batch_size=12,  # Batch size
    num_train_epochs=3,              # Number of epochs
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['validation'],
    data_collator=data_collator,  # Include the data collator
)

# Train the model
trainer.train()

# Save the fine-tuned model and tokenizer
model.save_pretrained('./fine-tuned-model')
tokenizer.save_pretrained('./fine-tuned-tokenizer')

# Example of tokenizing new texts (if needed)
texts = ["What is the capital of France?", "Who wrote Hamlet?"]  # Replace with your actual texts
tokenized_data = tokenizer(
    texts,
    padding='max_length',  # Ensure padding is set to max_length
    truncation=True,       # Ensure longer sequences are truncated
    max_length=512,       # Set max length to 512
    return_tensors='pt'   # Return PyTorch tensors
)

# Print input lengths for training dataset
for i in range(len(tokenized_dataset['train'])):
    input_ids = tokenized_dataset['train'][i]['input_ids']  # Adjust this to your dataset structure
    print(len(input_ids))  # Print the length of input_ids

training_args = TrainingArguments(
    output_dir='./results',
    eval_strategy="epoch",   # Change this from evaluation_strategy to eval_strategy
    per_device_train_batch_size=12,
    num_train_epochs=3,
)
# Save the fine-tuned model
model.save_pretrained('./fine-tuned-model')
# Save the tokenizer
tokenizer.save_pretrained('./fine-tuned-tokenizer')
