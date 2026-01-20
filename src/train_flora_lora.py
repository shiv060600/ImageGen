"""
FLUX.1-dev LoRA Training Script for Realistic Portrait Generation
Author: AI Assistant
Date: January 18, 2026

This script trains a LoRA adapter on personal selfies to generate realistic
dating profile photos while maintaining the person's true appearance.
Optimized for 8GB VRAM laptops.
"""

import os
import sys
import torch
import json
import logging
from pathlib import Path
from PIL import Image
from tqdm import tqdm   
from typing import List, Dict
import numpy as np
import csv

# HuggingFace and Diffusers imports
from diffusers import FluxPipeline, AutoencoderKL
from diffusers.optimization import get_scheduler
from transformers import CLIPTokenizer, CLIPTextModel, CLIPVisionModelWithProjection, AutoProcessor
import bitsandbytes as bnb

# For LoRA training
from peft import LoraConfig, get_peft_model
from accelerate import Accelerator
from accelerate.utils import set_seed

# Import helpers
from helpers import download_model, setup_directory

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(Path(__file__).parent.parent / 'logs' / 'training.log')
    ]
)
logger = logging.getLogger(__name__)
  

class TrainingConfig:
    """Training configuration optimized for 8GB VRAM"""
    
    #Directories
    SCRIPT_DIR = Path(__file__).parent
    BASE_DIR = SCRIPT_DIR.parent
    MODEL_DIR = BASE_DIR / "models"
    TRAINING_DATA_DIR = BASE_DIR / "training_data"
    OUTPUT_DIR = BASE_DIR / "lora_out"
    LOGS_DIR = BASE_DIR / "logs"
    
    # Model settings
    MODEL_ID = "black-forest-labs/FLUX.1-dev"
    LORA_NAME = "flora"
    
    # Training hyperparameters (optimized for 8GB VRAM)
    RESOLUTION = 512
    TRAIN_BATCH_SIZE = 1
    GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 4
    NUM_TRAIN_EPOCHS = 10
    LEARNING_RATE = 1e-4
    LR_SCHEDULER = "cosine"
    LR_WARMUP_STEPS = 100
    MAX_TRAIN_STEPS = 2000
    
    # LoRA settings
    LORA_RANK = 16  # Lower rank for memory efficiency
    LORA_ALPHA = 16
    LORA_DROPOUT = 0.1
    
    # Memory optimization
    USE_FP16 = True
    GRADIENT_CHECKPOINTING = True
    ENABLE_XFORMERS = True  # If available
    
    # Trigger token
    INSTANCE_TOKEN = "flora"
    
    # Seed for reproducibility
    SEED = 42


# ============================================================================
# STEP 1: DOWNLOAD AND SETUP FLUX MODEL
# ============================================================================

def download_flux_model(config: TrainingConfig):
    """
    Downloads FLUX.1-dev model from HuggingFace Hub using helper function.
    Requires HF token with access to FLUX.1-dev (gated model).
    """
    logger.info("=" * 60)
    logger.info("STEP 1: Downloading FLUX.1-dev Model")
    logger.info("=" * 60)
    
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check if model already exists locally
    local_model_path = config.MODEL_DIR / "flux_base"
    
    if local_model_path.exists():
        logger.info(f"Model already exists at {local_model_path}")
        return str(local_model_path)
    
    
    
    try:
        logger.info(f"Downloading model from HuggingFace: {config.MODEL_ID}")
        logger.info(f"you need hugging face auth and uv package manager to tun this code")
        logger.info(f"uvx hf auth login ")
        
        model_path = download_model(
            model_id=config.MODEL_ID,
            save_dir=config.MODEL_DIR
        )
        
        logger.info(f"Model downloaded successfully to {model_path}")
        return str(model_path)
        
    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        logger.error("Please ensure you have:")
        logger.error("  1. Accepted the FLUX.1-dev license on HuggingFace")
        logger.error("  2. Run: huggingface-cli login through uvx hf auth login")
        raise


# ============================================================================
# STEP 2: AUTO-GENERATE REALISTIC TRAINING CAPTIONS
# ============================================================================

def generate_realistic_captions(config: TrainingConfig) -> Dict[str, str]:
    """
    Generates training captions that emphasize realism and natural appearance.
    Each caption focuses on realistic human features, lighting, and identity consistency.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2: Generating Realistic Training Captions")
    logger.info("=" * 60)
    
    image_files = list(config.TRAINING_DATA_DIR.glob("*.jpg")) + \
                  list(config.TRAINING_DATA_DIR.glob("*.png")) + \
                  list(config.TRAINING_DATA_DIR.glob("*.jpeg"))
    
    if not image_files:
        raise ValueError(f"No images found in {config.TRAINING_DATA_DIR}")
    
    logger.info(f"Found {len(image_files)} training images")
    
    # Caption templates focused on realism
    # todo, if using 20 images with different angles, we can make these captions represent different trianing  photos
    realistic_caption_templates = [
        "a photo of {token}, natural lighting, realistic facial features, authentic human appearance, candid portrait",
        "realistic photo of {token}, natural skin texture, accurate facial structure, real person, professional photography",
        "{token} in natural daylight, realistic human features, true-to-life appearance, high quality photo",
        "authentic portrait of {token}, realistic lighting, natural expression, photorealistic, real photograph",
        "photo of {token}, realistic skin tones, accurate proportions, natural human features, genuine photograph",
        "{token} portrait, natural indoor lighting, realistic facial details, authentic appearance, real photo",
        "candid photo of {token}, realistic features, natural lighting conditions, true representation, unfiltered",
        "realistic photograph of {token}, natural shadows, accurate facial geometry, real human subject",
        "{token} in soft natural light, photorealistic skin texture, authentic human portrait, no stylization",
        "professional photo of {token}, realistic rendering, natural appearance, accurate likeness, real person",
        "{token} with natural expression, realistic portrait photography, authentic features, true-to-life",
        "real photograph of {token}, natural colors, realistic human proportions, genuine appearance",
        "photo of {token} outdoors, natural sunlight, realistic facial features, authentic portrait",
        "{token} close-up portrait, realistic skin details, natural lighting, photographic accuracy",
        "realistic photo of {token}, consistent facial features, natural human appearance, no filters",
    ]
    
    captions = {}
    
    for i, img_path in enumerate(image_files):
        template = realistic_caption_templates[i % len(realistic_caption_templates)]
        caption = template.format(token=config.INSTANCE_TOKEN)
        
        captions[img_path.name] = caption
        logger.debug(f"{img_path.name}: {caption}")
    
    # Save captions to JSON file
    captions_file = config.TRAINING_DATA_DIR / "captions.json"
    with open(captions_file, 'w') as f:
        json.dump(captions, f, indent=2)
    
    logger.info(f"Captions saved to {captions_file}")
    return captions


# ============================================================================
# STEP 3: PREPARE DATASET
# ============================================================================

class FloraDataset(torch.utils.data.Dataset):
    """
    Custom dataset for loading training images and captions.
    Applies preprocessing suitable for FLUX model.
    """
    
    def __init__(self, config: TrainingConfig, captions: Dict[str, str]):
        self.config = config
        self.image_paths = list(config.TRAINING_DATA_DIR.glob("*.jpg")) + \
                          list(config.TRAINING_DATA_DIR.glob("*.png")) + \
                          list(config.TRAINING_DATA_DIR.glob("*.jpeg"))
        self.captions = captions
        
        if not self.image_paths:
            raise ValueError(f"No images found in {config.TRAINING_DATA_DIR}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        
        # Resize to training resolution
        image = image.resize(
            (self.config.RESOLUTION, self.config.RESOLUTION),
            Image.Resampling.LANCZOS
        )
        
        # Convert to tensor and normalize to [-1, 1]
        image = np.array(image).astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        image = torch.from_numpy(image).permute(2, 0, 1)
        
        # Get caption
        caption = self.captions.get(img_path.name, f"a photo of {self.config.INSTANCE_TOKEN}")
        
        return {
            "pixel_values": image,
            "caption": caption
        }


# ============================================================================
# STEP 4: SETUP LORA TRAINING
# ============================================================================

def setup_lora_model(pipeline, config: TrainingConfig):
    """
    Wraps the FLUX UNet with LoRA adapters for efficient fine-tuning.
    Only trains the LoRA weights, keeping base model frozen.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 3: Setting up LoRA Training Pipeline")
    logger.info("=" * 60)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],  # Attention layers
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",  # Using causal LM as proxy for diffusion
    )
    
    # Get the transformer/unet from pipeline
    unet = pipeline.transformer
    
    # Apply LoRA
    unet = get_peft_model(unet, lora_config)
    
    logger.info(f"LoRA configuration:")
    logger.info(f"  Rank: {config.LORA_RANK}")
    logger.info(f"  Alpha: {config.LORA_ALPHA}")
    logger.info(f"  Dropout: {config.LORA_DROPOUT}")
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in unet.parameters())
    logger.info(f"  Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    
    return unet


# ============================================================================
# STEP 5: TRAIN LORA
# ============================================================================

def train_lora(config: TrainingConfig):
    """
    Main training loop for LoRA fine-tuning on FLUX.1-dev.
    Optimized for 8GB VRAM with gradient accumulation and mixed precision.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 4: Training Flora LoRA")
    logger.info("=" * 60)
    
    # Setup accelerator for distributed training and mixed precision
    accelerator = Accelerator(
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        mixed_precision="fp16" if config.USE_FP16 else "no",
        log_with="tensorboard",
        project_dir=str(config.LOGS_DIR),
    )
    
    set_seed(config.SEED)
    
    # Load FLUX pipeline
    logger.info("Loading FLUX.1-dev pipeline...")
    model_path = config.MODEL_DIR / "flux_base"
    
    if not model_path.exists():
        logger.info("Model not found locally, downloading...")
        download_flux_model(config)
    
    pipeline = FluxPipeline.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16 if config.USE_FP16 else torch.float32,
        use_safetensors=True,
    )
    
    # Memory optimizations
    logger.info("Applying memory optimizations...")
    pipeline.enable_attention_slicing(1)
    pipeline.enable_vae_slicing()
    
    if config.ENABLE_XFORMERS:
        try:
            pipeline.enable_xformers_memory_efficient_attention()
            logger.info("xFormers enabled")
        except:
            logger.warning("xFormers not available, skipping")
    
    # Setup LoRA
    unet = setup_lora_model(pipeline, config)
    
    # Move VAE and text encoder to CPU to save VRAM (only UNet on GPU)
    pipeline.vae.to("cpu")
    pipeline.text_encoder.to("cpu")
    
    # Prepare dataset
    captions = generate_realistic_captions(config)
    dataset = FloraDataset(config, captions)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # 0 for Windows compatibility
    )
    
    # Setup optimizer (use 8-bit Adam for memory efficiency)
    optimizer = bnb.optim.AdamW8bit(
        unet.parameters(),
        lr=config.LEARNING_RATE,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )
    
    # Setup learning rate scheduler
    lr_scheduler = get_scheduler(
        config.LR_SCHEDULER,
        optimizer=optimizer,
        num_warmup_steps=config.LR_WARMUP_STEPS * config.GRADIENT_ACCUMULATION_STEPS,
        num_training_steps=config.MAX_TRAIN_STEPS * config.GRADIENT_ACCUMULATION_STEPS,
    )
    
    # Prepare with accelerator
    unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, dataloader, lr_scheduler
    )
    
    # Training loop
    logger.info("=" * 60)
    logger.info("Starting training...")
    logger.info(f"  Total steps: {config.MAX_TRAIN_STEPS}")
    logger.info(f"  Batch size: {config.TRAIN_BATCH_SIZE}")
    logger.info(f"  Gradient accumulation steps: {config.GRADIENT_ACCUMULATION_STEPS}")
    logger.info(f"  Effective batch size: {config.TRAIN_BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS}")
    logger.info(f"  Learning rate: {config.LEARNING_RATE}")
    logger.info("=" * 60)
    
    global_step = 0
    progress_bar = tqdm(total=config.MAX_TRAIN_STEPS, desc="Training")
    
    for epoch in range(config.NUM_TRAIN_EPOCHS):
        unet.train()
        
        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(unet):
                # Get latents (encode images with VAE)
                # Move images to CPU, encode, then move latents to GPU
                pixel_values = batch["pixel_values"]
                
                with torch.no_grad():
                    pixel_values_cpu = pixel_values.to("cpu", dtype=torch.float16)
                    latents = pipeline.vae.encode(pixel_values_cpu).latent_dist.sample()
                    latents = latents * pipeline.vae.config.scaling_factor
                    latents = latents.to(accelerator.device)
                
                # Sample noise
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                
                # Sample random timesteps
                timesteps = torch.randint(
                    0, pipeline.scheduler.config.num_train_timesteps,
                    (bsz,), device=latents.device
                ).long()
                
                # Add noise to latents (forward diffusion)
                noisy_latents = pipeline.scheduler.add_noise(latents, noise, timesteps)
                
                # Get text embeddings
                with torch.no_grad():
                    text_inputs = pipeline.tokenizer(
                        batch["caption"],
                        padding="max_length",
                        max_length=pipeline.tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    )
                    text_input_ids = text_inputs.input_ids.to("cpu")
                    encoder_hidden_states = pipeline.text_encoder(text_input_ids)[0]
                    encoder_hidden_states = encoder_hidden_states.to(accelerator.device)
                
                # Predict noise
                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                ).sample
                
                # Calculate loss
                loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                
                # Backpropagation
                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), 1.0)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            
            # Update progress
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                
                # Log metrics
                logs = {
                    "loss": loss.detach().item(),
                    "lr": lr_scheduler.get_last_lr()[0],
                    "step": global_step,
                    "epoch": epoch,
                }
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)
                
                # Save checkpoint every 500 steps
                if global_step % 500 == 0:
                    save_path = config.OUTPUT_DIR / f"checkpoint-{global_step}"
                    save_lora_weights(unet, save_path, accelerator)
                    logger.info(f"Checkpoint saved at step {global_step}")
            
            if global_step >= config.MAX_TRAIN_STEPS:
                break
        
        if global_step >= config.MAX_TRAIN_STEPS:
            break
    
    progress_bar.close()
    
    # Save final model
    logger.info("")
    logger.info("=" * 60)
    logger.info("Training complete! Saving final model...")
    final_path = config.OUTPUT_DIR / "flora_lora.safetensors"
    save_lora_weights(unet, final_path, accelerator)
    logger.info(f"Final LoRA saved to {final_path}")
    logger.info("=" * 60)
    
    return final_path


def save_lora_weights(model, save_path: Path, accelerator):
    """Save LoRA weights in safetensors format"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(str(save_path))
    
    logger.debug(f"Saved LoRA weights to {save_path}")


# ============================================================================
# STEP 6: INFERENCE - GENERATE REALISTIC PROFILE PHOTOS
# ============================================================================

def generate_realistic_photos(config: TrainingConfig, lora_path: Path, realistic_prompts: list[str]):
    """
    Example code for loading FLUX + trained LoRA and generating
    realistic dating profile photos.
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 5: Inference Example - Generating Realistic Photos")
    logger.info("=" * 60)
    
    logger.info("Loading FLUX.1-dev with Flora LoRA...")
    
    # Load base model
    model_path = config.MODEL_DIR / "flux_base"
    pipeline = FluxPipeline.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    
    # Load LoRA weights
    pipeline.load_lora_weights(str(lora_path))
    
    # Memory optimizations
    pipeline.enable_attention_slicing(1)
    pipeline.enable_vae_slicing()
    
    try:
        pipeline.enable_xformers_memory_efficient_attention()
    except:
        pass
    
    # Move to GPU
    pipeline = pipeline.to("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info("Pipeline loaded successfully")
    
    
    # Generate images
    output_dir = config.BASE_DIR / "generated_photos"
    output_dir.mkdir(exist_ok=True)
    
    logger.info("Generating realistic profile photos...")
    
    for i, prompt in enumerate(realistic_prompts, 1):
        logger.info(f"[{i}/{len(realistic_prompts)}] Generating image...")
        logger.debug(f"Prompt: {prompt}")
        
        with torch.autocast("cuda" if torch.cuda.is_available() else "cpu"):
            image = pipeline(
                prompt,
                num_inference_steps=30,
                guidance_scale=7.5,
                height=config.RESOLUTION,
                width=config.RESOLUTION,
                generator=torch.manual_seed(config.SEED + i),
            ).images[0]
        
        # Save image
        output_path = output_dir / f"profile_photo_{i}.png"
        image.save(output_path)
        logger.info(f"Saved to {output_path}")
    
    logger.info("=" * 60)
    logger.info(f"All photos generated! Check {output_dir}")
    logger.info("=" * 60)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main training pipeline"""
    config = TrainingConfig()
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("FLUX.1-dev LoRA Training Pipeline")
    logger.info(f"Project: {config.LORA_NAME}")
    logger.info("Objective: Generate realistic dating profile photos")
    logger.info("=" * 60)
    
    # Ensure all directories exist
    setup_directory()
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check for training data
    if not config.TRAINING_DATA_DIR.exists() or not any(config.TRAINING_DATA_DIR.iterdir()):
        logger.error(f"No training data found in {config.TRAINING_DATA_DIR}")
        logger.error("Please add your selfie images to the training_data folder before running this script.")
        return
    
    if len(config.TRAINING_DATA_DIR.iterdir()) - 1 < 10:
        logger.info("Are you sure you want to train with less than 10 images? We reccomend 20")
        ans = input("press x to exit the program, press any other key to continue")

        if ans == "x":
            return
    
    if not Path.joinpath(config.TRAINING_DATA_DIR,"promps.csv").exists():
        logger.error("No Prompts detected you must add your prompts in prompts.csv with instance token flora, comma seperated")
        return

    prompts : list[str] = []

    with open(Path.joinpath(config.TRAINING_DATA_DIR,"prompts.csv"),mode='r') as prompts_csv:
        reader = csv.reader(prompts_csv,delimiter=',')

        for line in reader:
            if not "flora" in line:
                logger.error("each prompt for an image must inlcude the tokenizer flora")
                logger.info("for example: a natural image of flora with a city view in the back")
            prompts.append(line)
    try:
        # Step 1: Download model
        download_flux_model(config)
        
        # Step 2-4: Train LoRA
        lora_path = train_lora(config)
        
        # Step 5: Generate example photos
        generate_realistic_photos(config, lora_path, realistic_prompts = prompts)
        
        logger.info("")
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE!")
        logger.info(f"LoRA saved to: {lora_path}")
        logger.info(f"Generated photos in: {config.BASE_DIR / 'generated_photos'}")
        logger.info("=" * 60)
        
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
    except Exception as e:
        logger.exception(f"Error during training: {e}")


if __name__ == "__main__":
    main()
