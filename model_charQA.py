import os
import json
import torch
import requests
import string
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk
import pandas as pd
from IPython.display import display
from PIL import Image
from datasets import Dataset, load_dataset
from transformers import (
    Qwen2VLForConditionalGeneration, 
    AutoProcessor, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
import torch
import numpy as np
from transformers import (
    AutoProcessor, 
    Trainer, 
    TrainingArguments,
    Qwen2VLForConditionalGeneration
)
import matplotlib.pyplot as plt
from datasets import Dataset
import logging
from qwen_vl_utils import process_vision_info
import gc
from typing import List, Dict, Any, Optional
from qwen_vl_utils import process_vision_info
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import logging
from typing import Dict, List, Any
import zipfile
import urllib.request
import io
import logging
from PIL import Image
from datasets import load_dataset, DownloadMode

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"
class Flickr8kDataset:
    """Custom dataset class for Flickr8k - image captioning dataset"""
    
    def __init__(self, data_dir="./flickr8k", split="train", max_samples=None, train_ratio=0.8, val_ratio=0.1):
        self.data_dir = data_dir
        self.split = split
        self.max_samples = max_samples
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = 1.0 - train_ratio - val_ratio
        
        self.data = self._load_data()
        self._validate_dataset_structure()
        
    def _validate_dataset_structure(self):
        """Validate that the dataset structure exists"""
        self.image_dir = os.path.join(self.data_dir, "images")  # Changed from "Images" to "images"
        self.json_file = os.path.join(self.data_dir, "generated_answers.json")  # Changed from captions.txt
        
        if not os.path.exists(self.data_dir):
            logger.error(f"Data directory not found: {self.data_dir}")
            
        if not os.path.exists(self.image_dir):
            logger.error(f"Image directory not found: {self.image_dir}")
        else:
            logger.info(f"Using image directory: {self.image_dir}")
            
        if not os.path.exists(self.json_file):
            logger.error(f"JSON file not found: {self.json_file}")
        else:
            logger.info(f"Using JSON file: {self.json_file}")
            
    def _load_data(self):
        """Load data from generated_answers.json file"""
        
        json_file = os.path.join(self.data_dir, "generated_answers.json")
        
        if not os.path.exists(json_file):
            raise FileNotFoundError(f"JSON file not found: {json_file}")
        
        logger.info(f"Loading data from: {json_file}")
        
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            logger.info(f"Loaded {len(data)} entries")

            # Convert to the format expected by the rest of the code
            processed_data = []
            for item in data:
                processed_data.append({
                    'image_name': item['imgname'],
                    'question': item['query'],
                    'answer': item['label'],  # or item['generated_answer'] if you prefer
                    'generated_answer': item['generated_answer']
                })
            
            total_samples = len(processed_data)
            train_end = int(total_samples * self.train_ratio)
            val_end = int(total_samples * (self.train_ratio + self.val_ratio))
            
            if self.split == "train":
                processed_data = processed_data[:train_end]
            elif self.split == "val":
                processed_data = processed_data[train_end:val_end]
            elif self.split == "test":
                processed_data = processed_data[val_end:]
            else:
                raise ValueError(f"Invalid split: {self.split}. Must be 'train', 'val', or 'test'")
            
            if self.max_samples:
                processed_data = processed_data[:self.max_samples]
            
            logger.info(f"Loaded {len(processed_data)} samples for {self.split} split")
            return processed_data
            
        except Exception as e:
            logger.error(f"Error loading JSON file {json_file}: {e}")
            raise
    
    def __len__(self):
        return len(self.data)
    
    def _find_image_path(self, image_name):
        """Find the correct path for an image file"""
        image_path = os.path.join(self.image_dir, image_name)
        
        if os.path.exists(image_path):
            return image_path
        
        base_name = os.path.splitext(image_name)[0]
        extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        
        for ext in extensions:
            test_path = os.path.join(self.image_dir, f"{base_name}{ext}")
            if os.path.exists(test_path):
                return test_path
    
        return image_path
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        image_name = item['image_name']
        question = item['question']
        answer = item['generated_answer']  # This is the label from your JSON
        
        image_path = self._find_image_path(image_name)
        
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            image = Image.new('RGB', (224, 224), color='white')
        
        return {
            'image': image,
            'question': question,
            'answer': answer,
            'image_path': image_path,
            'metadata': {
                'image_name': image_name,
                'split': self.split,
                'generated_answer': item.get('generated_answer', ''),
                'item_id': idx
            }
        }
    
class QwenFlickrTrainer:
    """Trainer class for fine-tuning Qwen2.5-VL on Flickr8k with LoRA"""
    
    def __init__(self, model_name="Qwen/Qwen2.5-VL-7B-Instruct", device="auto", use_lora=True):
        self.model_name = model_name
        self.device = device
        self.use_lora = use_lora
        
        from transformers import Qwen2VLForConditionalGeneration
        from peft import LoraConfig, get_peft_model, TaskType
        
        try:
            from transformers import AutoModelForVision2Seq
            self.base_model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                torch_dtype="auto",
                device_map=device,
                trust_remote_code=True
            )
        except Exception as e:
            print(f"AutoModelForVision2Seq failed: {e}")
            self.base_model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype="auto",
                device_map=device,
                trust_remote_code=True
            )
        
        # CRITICAL FIX 1: Enable training mode BEFORE applying LoRA
        self.base_model.train()
        
        if self.use_lora:
            # CRITICAL FIX 2: Updated LoRA config for vision-language models
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM, 
                inference_mode=False,
                r=8,
                lora_alpha=16,  
                lora_dropout=0.1,  # Reduced dropout
                # CRITICAL FIX 3: Target language model components specifically
                target_modules=[
                    "q_proj", "v_proj"  # Attention layers
                    # "gate_proj", "up_proj", "down_proj"      # MLP layers
                ],
                bias="none",
                modules_to_save=[],
                use_dora=True
            )
            
            self.model = get_peft_model(self.base_model, lora_config)
            
            # CRITICAL FIX 4: Ensure model is in training mode after LoRA
            self.model.train()
            
            # CRITICAL FIX 5: Enable gradients for LoRA parameters
            for name, param in self.model.named_parameters():
                if any(lora_key in name for lora_key in ['lora_A', 'lora_B']):
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            
            self.model.print_trainable_parameters()
            print("✅ LoRA applied to model")
        else:
            self.model = self.base_model

        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        # CRITICAL FIX 6: Don't enable gradient checkpointing in __init__
        # We'll handle this in training args instead
        
        logger.info(f"Model loaded: {model_name} with LoRA: {self.use_lora}")

    def prepare_dataset(self, dataset):
        """Prepare dataset for training"""
        def process_example(example):
            image = example['image']

            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            elif not isinstance(image, Image.Image):
                image = Image.open(image)
            fixed_size = (480, 480)
            image = image.resize(fixed_size)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": example['question']}
                    ]
                },
                {
                    "role": "assistant", 
                    "content": example['answer'][8:]
                }
            ]

            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs = process_vision_info(messages)
          
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            )
            
            # CRITICAL FIX 7: Better label masking
            labels = inputs["input_ids"].clone()
            
            # Find assistant response start more reliably
            tokenized_text = self.processor.tokenizer(text, return_tensors="pt")
            assistant_token = self.processor.tokenizer.encode("assistant", add_special_tokens=False)
            
            if len(assistant_token) > 0:
                # Find where assistant response starts
                input_ids = tokenized_text["input_ids"][0]
                for i in range(len(input_ids) - len(assistant_token) + 1):
                    if input_ids[i:].tolist()[:len(assistant_token)] == assistant_token:
                        # Mask everything before the assistant response
                        labels[:, :i+len(assistant_token)] = -100
                        break
            
            result = {
                "input_ids": inputs["input_ids"].squeeze(0),
                "attention_mask": inputs["attention_mask"].squeeze(0),
                "labels": labels.squeeze(0),
            }

            if "pixel_values" in inputs and inputs["pixel_values"] is not None:
                result["pixel_values"] = inputs["pixel_values"].squeeze(0)

            if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
                result["image_grid_thw"] = inputs["image_grid_thw"].squeeze(0)

            return result
        
        processed_examples = []
        print(f"Processing {len(dataset)} examples...")
        for i, example in enumerate(dataset):
            try:
                processed = process_example(example)
                processed_examples.append(processed)
                
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(dataset)} examples")
                    
            except Exception as e:
                print(f"Error processing example {i}: {e}")
                continue
        
        try:
            from datasets import Dataset
            processed_dataset = Dataset.from_list(processed_examples)
            print("✅ Dataset created successfully")
        except Exception as e:
            print(f"Failed to create dataset: {e}")
            
            chunk_size = 10
            all_chunks = []
            for i in range(0, len(processed_examples), chunk_size):
                chunk = processed_examples[i:i+chunk_size]
                try:
                    chunk_dataset = Dataset.from_list(chunk)
                    all_chunks.append(chunk_dataset)
                except Exception as chunk_e:
                    print(f"Failed to process chunk {i//chunk_size}: {chunk_e}")
                    continue
            
            if all_chunks:
                from datasets import concatenate_datasets
                processed_dataset = concatenate_datasets(all_chunks)
                print(f"✅ Dataset created from {len(all_chunks)} chunks")
            else:
                raise Exception("Failed to create dataset from any chunks")
        
        return processed_dataset

    def train(self, train_dataset, val_dataset=None, output_dir="./qwen_flickr8k_finetune_LoRA",
              num_epochs=3, batch_size=1, learning_rate=5e-4, warmup_steps=100):
        """Fine-tune the model with LoRA"""
        
        # CRITICAL FIX 8: Ensure model is in training mode before processing data
        self.model.train()
        
        print("Preparing training dataset...")
        train_processed = self.prepare_dataset(train_dataset)
        
        val_processed = None
        if val_dataset:
            print("Preparing validation dataset...")
            val_processed = self.prepare_dataset(val_dataset)
        
        from transformers import TrainingArguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=8,
            warmup_steps=warmup_steps,
            learning_rate=learning_rate,
            logging_steps=10,
            lr_scheduler_type="cosine",
            save_steps=500,
            eval_steps=500 if val_processed else None,
            eval_strategy="steps" if val_processed else "no",
            save_total_limit=2,
            load_best_model_at_end=True if val_processed else False,
            metric_for_best_model="eval_loss" if val_processed else None,
            greater_is_better=False,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
            gradient_checkpointing=False,  # CRITICAL FIX 9: Disable for now
            logging_dir=f"{output_dir}/logs",
            max_grad_norm=1.0,
            weight_decay=0.01,
            adam_epsilon=1e-8,
            save_safetensors=True,
            report_to="none",
            label_names=["labels"], 
            optim="adamw_torch",
            # CRITICAL FIX 10: Add these important settings
            ddp_find_unused_parameters=False,
            dataloader_num_workers=0,  # Avoid multiprocessing issues
        )

        import torch
        from torch.nn.utils.rnn import pad_sequence
        import numpy as np

        def data_collator(features):
            """Custom data collator for multimodal datasets."""
            batch = {}

            # Handle text inputs
            for key in ['input_ids', 'attention_mask', 'labels']:
                if key in features[0]:
                    tensors = []
                    for f in features:
                        item = f[key]
                        if isinstance(item, np.ndarray):
                            item = torch.from_numpy(item)
                        elif isinstance(item, list):
                            item = torch.tensor(item)
                        elif not isinstance(item, torch.Tensor):
                            item = torch.tensor(item)
                        tensors.append(item)

                    # CRITICAL FIX 11: Better padding handling
                    if len(tensors) > 0:
                        try:
                            batch[key] = pad_sequence(
                                tensors,
                                batch_first=True,
                                padding_value=-100 if key == "labels" else 0
                            )
                        except:
                            # Fallback to manual padding
                            max_len = max(t.size(0) for t in tensors)
                            padded_tensors = []
                            for t in tensors:
                                pad_size = max_len - t.size(0)
                                if pad_size > 0:
                                    padding_value = -100 if key == "labels" else 0
                                    padded = torch.cat([t, torch.full((pad_size,), padding_value, dtype=t.dtype)])
                                else:
                                    padded = t
                                padded_tensors.append(padded)
                            batch[key] = torch.stack(padded_tensors)

            # Handle image inputs
            if "pixel_values" in features[0] and features[0]["pixel_values"] is not None:
                pixel_values = []
                for f in features:
                    pv = f["pixel_values"]
                    if isinstance(pv, np.ndarray):
                        pv = torch.from_numpy(pv).float()
                    elif isinstance(pv, list):
                        pv = torch.tensor(pv, dtype=torch.float32)
                    elif not isinstance(pv, torch.Tensor):
                        pv = torch.tensor(pv, dtype=torch.float32)
                    pixel_values.append(pv)

                if len(pixel_values) > 0:
                    try:
                        batch["pixel_values"] = torch.stack(pixel_values)
                    except:
                        # Handle different sizes
                        max_patches = max(pv.size(0) for pv in pixel_values)
                        padded_pixel_values = []
                        for pv in pixel_values:
                            if pv.dim() > 1:
                                pad_size = (0, 0, 0, 0, 0, max_patches - pv.size(0))
                                padded = torch.nn.functional.pad(pv, pad_size, value=0.0)
                            else:
                                padded = pv
                            padded_pixel_values.append(padded)
                        batch["pixel_values"] = torch.stack(padded_pixel_values)

            # Handle image grid info
            if "image_grid_thw" in features[0] and features[0]["image_grid_thw"] is not None:
                image_grid_thw = []
                for f in features:
                    gi = f["image_grid_thw"]
                    if isinstance(gi, np.ndarray):
                        gi = torch.from_numpy(gi)
                    elif isinstance(gi, list):
                        gi = torch.tensor(gi)
                    elif not isinstance(gi, torch.Tensor):
                        gi = torch.tensor(gi)
                    image_grid_thw.append(gi)

                if len(image_grid_thw) > 0:
                    batch["image_grid_thw"] = torch.stack(image_grid_thw)

            return batch

        # CRITICAL FIX 12: Verify LoRA parameters are trainable
        def verify_trainable_parameters(model):
            """Verify that LoRA parameters are properly set up for training"""
            trainable_params = 0
            lora_params = 0
            
            for name, param in model.named_parameters():
                if param.requires_grad:
                    trainable_params += param.numel()
                    if any(lora_key in name for lora_key in ['lora_A', 'lora_B']):
                        lora_params += param.numel()
                        print(f"✅ LoRA trainable: {name} | {param.numel():,} params")
            
            print(f"Total trainable params: {trainable_params:,}")
            print(f"LoRA params: {lora_params:,}")
            
            if trainable_params == 0:
                raise ValueError("No trainable parameters found! Check LoRA configuration.")
            if lora_params == 0 and self.use_lora:
                raise ValueError("No LoRA parameters found! Check target_modules configuration.")
            
            return trainable_params > 0

        # Verify before training
        verify_trainable_parameters(self.model)

        from transformers import Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_processed,
            eval_dataset=val_processed,
            data_collator=data_collator,
            processing_class=self.processor,
        )
        
        # CRITICAL FIX 13: Final check before training
        self.model.train()
        
        trainer.train()
        
        if self.use_lora:
            self.model.save_pretrained(output_dir)
            print(f"✅ LoRA adapter saved to {output_dir}")
        else:
            trainer.save_model()
        
        self.processor.save_pretrained(output_dir)
        
        logger.info(f"Training completed! Model saved to {output_dir}")
        
        return trainer

def load_lora_finetuned_model(base_model_name, lora_path, device="auto"):
    """Load base model with LoRA adapter for inference"""
    try:
        from transformers import AutoModelForVision2Seq
        base_model = AutoModelForVision2Seq.from_pretrained(
            base_model_name,
            torch_dtype="auto",
            device_map=device,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"AutoModelForVision2Seq failed: {e}")
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            base_model_name,
            torch_dtype="auto",
            device_map=device,
            trust_remote_code=True
        )
    
    model = PeftModel.from_pretrained(base_model, lora_path)
    
    processor = AutoProcessor.from_pretrained(
        lora_path,
        trust_remote_code=True
    )
    
    return model, processor

def load_finetuned_model(model_path, device="auto"):
    """Load fine-tuned model for inference"""
    try:
        from transformers import AutoModelForVision2Seq
        model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map=device,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"AutoModelForVision2Seq failed: {e}")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map=device,
            trust_remote_code=True
        )
    
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    return model, processor

def check_dataset_structure(data_dir):
    """Helper function to check and display dataset structure"""
    print(f"\n=== Dataset Structure Check ===")
    print(f"Data directory: {data_dir}")
    
    if not os.path.exists(data_dir):
        print(f"❌ Directory {data_dir} does not exist!")
        return False
    
    print(f"\nContents of {data_dir}:")
    
    for item in os.listdir(data_dir):
        item_path = os.path.join(data_dir, item)
        if os.path.isdir(item_path):
            if item.lower() == "images":
                count = len([f for f in os.listdir(item_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                print(f"  📁 {item}/ ({count} images)")
            else:
                print(f"  📁 {item}/")
        else:
            print(f"  📄 {item}")
    
    print(f"\n=== Validation ===")
    valid = True
    
    images_dir = os.path.join(data_dir, "images")  # Changed from "Images"
    if os.path.exists(images_dir):
        image_count = len([f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"✅ Images directory found with {image_count} images")
    else:
        print(f"❌ Missing images directory")
        valid = False
    
    json_file = os.path.join(data_dir, "generated_answers.json")  # Changed from captions.txt
    if os.path.exists(json_file):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            entry_count = len(data)
            unique_images = len(set(item['imgname'] for item in data))
            print(f"✅ generated_answers.json found with {entry_count} entries for {unique_images} unique images")
        except Exception as e:
            print(f"⚠️  generated_answers.json found but error reading: {e}")
    else:
        print(f"❌ Missing generated_answers.json file")
        valid = False
    
    return valid

def test_dataset_loading(data_dir, max_samples=3):
    """Test loading a few samples from each split"""
    print(f"\n=== Testing Flickr8k Dataset Loading ===")
    
    for split in ['train', 'val', 'test']:
        try:
            print(f"\nTesting {split} split...")
            dataset = Flickr8kDataset(
                data_dir=data_dir,
                split=split,
                max_samples=max_samples
            )
            
            print(f"✅ {split} dataset loaded: {len(dataset)} samples")
            
            for i in range(min(max_samples, len(dataset))):
                try:
                    sample = dataset[i]
                    print(f"  Sample {i+1}: Image {sample['image'].size}, Caption: '{sample['answer'][:50]}...'")
                except Exception as e:
                    print(f"  ❌ Sample {i+1} failed: {e}")
                    
        except Exception as e:
            print(f"❌ Failed to load {split} dataset: {e}")

def test_finetuned_model(model_path, test_dataset, num_examples=5, base_model_name="Qwen/Qwen2.5-VL-7B-Instruct"):
    """Test the LoRA fine-tuned model"""
    print(f"\n=== Testing LoRA Fine-tuned Model ===")
    print(f"Loading LoRA adapter from {model_path}")
    
    try:
        model, processor = load_lora_finetuned_model(base_model_name, model_path)
        # model, processor = load_finetuned_model(model_path)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval()
        
        print(f"Model loaded successfully on {device}")
        
        for i in range(min(num_examples, len(test_dataset))):
            try:
                example = test_dataset[i]
                
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": example['image']},
                            {"type": "text", "text": example['question']}
                        ]
                    }
                ]
                
             
                text = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                

                from qwen_vl_utils import process_vision_info
                image_inputs, video_inputs = process_vision_info(messages)
                

                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt"
                ).to(device)
                
    
                with torch.no_grad():
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=256,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        pad_token_id=processor.tokenizer.eos_token_id
                    )
                    
    
                    generated_ids_trimmed = [
                        out_ids[len(in_ids):] 
                        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                    ]
                    
                    output_text = processor.batch_decode(
                        generated_ids_trimmed,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False
                    )[0]
                
                print(f"\n--- Example {i+1} ---")
                print(f"Question: {example['question']}")
                print(f"Ground Truth: {example['answer']}")
                print(f"Model Output: {output_text.strip()}")
                print("-" * 50)
                
            except Exception as e:
                print(f"❌ Error processing example {i+1}: {e}")
                
    except Exception as e:
        print(f"❌ Error loading or testing model: {e}")


import nltk
from nltk import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# 1️⃣ Ensure the punkt tokenizer is available
nltk.download('punkt_tab', quiet=True)

def normalize_text(text):
    """Normalize text for robust comparison."""
    text = str(text).lower().strip()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return ' '.join(text.split())

def compute_metrics(finetuned_outputs: list, pretrained_outputs: list, ground_truths: list):
    """
    Compute mean BLEU scores (BLEU-1 to BLEU-4) across all prediction-reference pairs.
    """
    smooth_fn = SmoothingFunction().method3
    weights_map = {
        "BLEU-1": (1.0, 0, 0, 0),
        "BLEU-2": (0.5, 0.5, 0, 0),
        "BLEU-3": (1/3, 1/3, 1/3, 0),
        "BLEU-4": (0.25, 0.25, 0.25, 0.25),
    }

    score_lists1 = {name: [] for name in weights_map.keys()}
    score_lists2 = {name: [] for name in weights_map.keys()}

    for fio, pro, grt in zip(finetuned_outputs, pretrained_outputs, ground_truths):
        fio_tokens = word_tokenize(fio)
        pro_tokens = word_tokenize(pro)
        grt_tokens = word_tokenize(grt)

        for name, weights in weights_map.items():
            try:
                score1 = sentence_bleu([grt_tokens], fio_tokens, weights=weights, smoothing_function=smooth_fn)
                score2 = sentence_bleu([pro_tokens], fio_tokens, weights=weights, smoothing_function=smooth_fn)
                score_lists1[name].append(score1)
                score_lists2[name].append(score2)

            except Exception as e:
                print(f"{name} error: {e}")
        print(f"\nGround Truth : {grt}")
        print(f"\nPretraind Output : {pro}")
        print(f"\nFinetuned Output : {fio}")
        print(f"\nScore1 : {score_lists1}")
        print(f"\nScore2 : {score_lists2}")
        
    mean_scores1 = {name: np.mean(scores) if scores else 0.0 for name, scores in score_lists1.items()}
    mean_scores2 = {name: np.mean(scores) if scores else 0.0 for name, scores in score_lists2.items()}

    for name, mean_score in mean_scores1.items():
        print(f"Mean {name} score1: {mean_score:.4f}")

    for name, mean_score in mean_scores2.items():
        print(f"Mean {name} score2: {mean_score:.4f}")
    
def evaluate_bleu_scores(pretrained_model_name, finetuned_model_path, test_dataset, num_examples=None):
    """
    Step 7: Evaluate BLEU scores between pretrained model and fine-tuned model outputs
    """
    print(f"\n=== Step 7: BLEU Score Evaluation ===")
    
    if num_examples is None:
        num_examples = len(test_dataset)
    else:
        num_examples = min(num_examples, len(test_dataset))
    
    print(f"Evaluating on {num_examples} test samples...")
    
    print("Loading pretrained model...")
    try:
        from transformers import AutoModelForVision2Seq, AutoProcessor
        pretrained_model = AutoModelForVision2Seq.from_pretrained(
            pretrained_model_name,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True
        )
    except Exception as e:
        print(f"AutoModelForVision2Seq failed: {e}")
        from transformers import Qwen2VLForConditionalGeneration
        pretrained_model = Qwen2VLForConditionalGeneration.from_pretrained(
            pretrained_model_name,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True
        )
    
    pretrained_processor = AutoProcessor.from_pretrained(
        pretrained_model_name,
        trust_remote_code=True
    )
    
    print("Loading fine-tuned model...")
    finetuned_model, finetuned_processor = load_finetuned_model(finetuned_model_path)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pretrained_model.eval()
    finetuned_model.eval()
    
    ground_truths = []
    pretrained_outputs = []
    finetuned_outputs = []
    
    print("Generating captions...")

    results = []
    total = 0
    
    for i in range(num_examples):
        try:
            example = test_dataset[i]
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": example['image']},
                        {"type": "text", "text": example['question']}
                    ]
                }
            ]

            
            ground_truth = example['answer'][8:]
            
            ground_truths.append(ground_truth)
            text = pretrained_processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = pretrained_processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to(device)
            
            with torch.no_grad():
                generated_ids = pretrained_model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=pretrained_processor.tokenizer.eos_token_id
                )
                
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] 
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                
                pretrained_output = pretrained_processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )[0].strip()
                
                pretrained_outputs.append(pretrained_output)

            
            text_ft = finetuned_processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            inputs_ft = finetuned_processor(
                text=[text_ft],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to(device)
            
            with torch.no_grad():
                generated_ids_ft = finetuned_model.generate(
                    **inputs_ft,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=finetuned_processor.tokenizer.eos_token_id
                )
                
                generated_ids_ft_trimmed = [
                    out_ids[len(in_ids):] 
                    for in_ids, out_ids in zip(inputs_ft.input_ids, generated_ids_ft)
                ]
                
                finetuned_output = finetuned_processor.batch_decode(
                    generated_ids_ft_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )[0].strip()
                finetuned_outputs.append(finetuned_output)


            # print(metrics)
            # results.append(metrics)
            # total += 1
                
        except Exception as e:
            print(f"❌ Error processing sample {i+1}: {e}")
            continue
    compute_metrics(finetuned_outputs, pretrained_outputs, ground_truths)

def main():
    """Main function to run the LoRA fine-tuning pipeline for Flickr8k"""

    config = {
        "model_name": "Qwen/Qwen2.5-VL-7B-Instruct",
        "data_dir": "./ChartQA_generated",
        "output_dir": "./qwen_charQA_finetuned(6)",
        "max_train_samples": 300, 
        "max_val_samples": 100,
        "max_test_samples": 100,
        "num_epochs": 10,
        "batch_size": 2,
        "learning_rate": 5e-5,
        "warmup_steps": 500,
        "use_lora": True,
        "train_ratio": 0.7,
        "val_ratio": 0.1,    
    }
    
 
    possible_paths = [
       "./ChartQA_generated"
    ]
    
    data_dir_found = False
    for path in possible_paths:
        if os.path.exists(path):
            config["data_dir"] = path
            data_dir_found = True
            print(f"Found dataset at: {path}")
            break
    
    if not data_dir_found:
        print("❌ Dataset directory not found. Please update the data_dir in config.")
        print("Looking for flickr8k directory containing Images/ folder and captions.txt file.")
        return
    
    print("Step 1: Checking dataset structure...")
    if not check_dataset_structure(config["data_dir"]):
        print("⚠️  Dataset structure validation failed, but continuing...")
    
    print("Step 2: Testing dataset loading...")
    test_dataset_loading(config["data_dir"])
    
    print("Step 3: Preparing datasets for training...")
    try:
        train_dataset = Flickr8kDataset(
            data_dir=config["data_dir"],
            split="train",
            max_samples=config["max_train_samples"],
            train_ratio=config["train_ratio"],
            val_ratio=config["val_ratio"]
        )
        
        val_dataset = Flickr8kDataset
        val_dataset = Flickr8kDataset(
            data_dir=config["data_dir"],
            split="val",
            max_samples=config["max_val_samples"],
            train_ratio=config["train_ratio"],
            val_ratio=config["val_ratio"]
        )
        
        test_dataset = Flickr8kDataset(
            data_dir=config["data_dir"],
            split="test",
            max_samples=config["max_test_samples"],
            train_ratio=config["train_ratio"],
            val_ratio=config["val_ratio"]
        )
        
        print(f"✅ Train dataset: {len(train_dataset)} samples")
        print(f"✅ Val dataset: {len(val_dataset)} samples")
        print(f"✅ Test dataset: {len(test_dataset)} samples")
        
    except Exception as e:
        print(f"❌ Error loading datasets: {e}")
        return
    
    print("Step 4: Initializing trainer...")
    try:
        trainer = QwenFlickrTrainer(
            model_name=config["model_name"],
            device="auto",
            use_lora=config["use_lora"]
        )
        print("✅ Trainer initialized successfully")
        
    except Exception as e:
        print(f"❌ Error initializing trainer: {e}")
        return
    
    print("Step 5: Starting LoRA fine-tuning...")
    try:
        trained_model = trainer.train(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            output_dir=config["output_dir"],
            num_epochs=config["num_epochs"],
            batch_size=config["batch_size"],
            learning_rate=config["learning_rate"],
            warmup_steps=config["warmup_steps"]
        )
        
        print("✅ Training completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return
    
    print("Step 6: Testing the fine-tuned model...")
    try:
        test_finetuned_model(
            model_path=config["output_dir"],
            test_dataset=test_dataset,
            num_examples=5,
            base_model_name=config["model_name"]
        )
        
        print("✅ Model testing completed!")
        
    except Exception as e:
        print(f"❌ Error during model testing: {e}")
    

    print("Step 7: Evaluating BLEU scores...")
    try:
        bleu_results = evaluate_bleu_scores(
            pretrained_model_name=config["model_name"],
            finetuned_model_path=config["output_dir"],
            test_dataset=test_dataset,
            num_examples=5
        )
        
    except Exception as e:
        print(f"❌ Error during BLEU evaluation: {e}")

if __name__ == "__main__":
    main()