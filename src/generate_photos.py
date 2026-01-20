"""
Quick inference script for generating photos with trained Flora LoRA.
Use this after training is complete.
"""

import sys
import torch
import logging
from diffusers import FluxPipeline
from pathlib import Path
import argparse

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def generate_photos(
    lora_path: str,
    output_dir: str = "generated_photos",
    num_images: int = 5,
    custom_prompt: str = None
):
    """
    Generate realistic dating profile photos using trained LoRA.
    
    Args:
        lora_path: Path to trained LoRA file (.safetensors)
        output_dir: Directory to save generated images
        num_images: Number of images to generate
        custom_prompt: Optional custom prompt (will add 'flora' token)
    """
    logger.info("Loading FLUX.1-dev with Flora LoRA...")
    
    # Paths (relative to script location)
    script_dir = Path(__file__).parent
    base_dir = script_dir.parent
    base_model = base_dir / "models" / "flux_base"
    output_path = base_dir / output_dir
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Resolve lora_path if relative
    lora_path_resolved = Path(lora_path)
    if not lora_path_resolved.is_absolute():
        lora_path_resolved = base_dir / lora_path
    
    logger.info(f"Model path: {base_model}")
    logger.info(f"LoRA path: {lora_path_resolved}")
    logger.info(f"Output path: {output_path}")
    
    # Load pipeline
    pipeline = FluxPipeline.from_pretrained(
        str(base_model),
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    
    # Load LoRA
    pipeline.load_lora_weights(str(lora_path_resolved))
    
    # Memory optimizations
    pipeline.enable_attention_slicing(1)
    pipeline.enable_vae_slicing()
    
    try:
        pipeline.enable_xformers_memory_efficient_attention()
        logger.info("Using xFormers for memory efficiency")
    except:
        logger.warning("xFormers not available")
    
    # Move to GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = pipeline.to(device)
    logger.info(f"Using device: {device}")
    
    # Default prompts if none provided
    if custom_prompt:
        prompts = [custom_prompt] * num_images
    else:
        prompts = [
            "professional dating profile photo of flora, natural smile, soft lighting, realistic features, genuine expression, high quality photograph",
            "casual outdoor photo of flora, golden hour lighting, authentic appearance, photorealistic portrait, natural colors, real person",
            "close-up portrait of flora, natural indoor lighting, realistic skin texture, confident expression, no filters",
            "flora in business casual attire, natural daylight, realistic features, approachable expression, real photograph",
            "candid photo of flora, natural environment, soft shadows, photorealistic, genuine smile, true-to-life",
        ][:num_images]
    
    # Generate images
    logger.info(f"Generating {len(prompts)} realistic profile photos...")
    
    for i, prompt in enumerate(prompts, 1):
        logger.info(f"[{i}/{len(prompts)}] Generating image...")
        logger.debug(f"Prompt: {prompt}")
        
        with torch.autocast(device):
            image = pipeline(
                prompt,
                num_inference_steps=30,
                guidance_scale=7.5,
                height=512,
                width=512,
                generator=torch.manual_seed(42 + i),
            ).images[0]
        
        output_file = output_path / f"profile_{i}.png"
        image.save(output_file)
        logger.info(f"Saved: {output_file}")
    
    logger.info("=" * 60)
    logger.info(f"Complete! {len(prompts)} photos saved to {output_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate realistic photos with Flora LoRA")
    parser.add_argument(
        "--lora",
        type=str,
        default="lora_out/flora_lora.safetensors",
        help="Path to trained LoRA file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="generated_photos",
        help="Output directory for generated images"
    )
    parser.add_argument(
        "--num",
        type=int,
        default=5,
        help="Number of images to generate"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom prompt (flora token will be included)"
    )
    
    args = parser.parse_args()
    
    generate_photos(
        lora_path=args.lora,
        output_dir=args.output,
        num_images=args.num,
        custom_prompt=args.prompt
    )
