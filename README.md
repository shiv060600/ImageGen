# Flora LoRA Training - Realistic Dating Profile Generator

Train a personalized LoRA on FLUX.1-dev to generate realistic dating profile photos that accurately reflect your appearance.

## 🎯 Features

- **Maximum Realism**: Focused on generating photos that look like real professional photographs
- **8GB VRAM Optimized**: Runs on consumer laptops with smart memory management
- **Auto-Caption Generation**: Automatically creates training captions emphasizing realistic features
- **Full Pipeline**: From model download to image generation in one script

## 📋 Prerequisites

1. **HuggingFace Account** with access to FLUX.1-dev:
   - Create account at https://huggingface.co
   - Accept the license at https://huggingface.co/black-forest-labs/FLUX.1-dev
   - Generate an access token at https://huggingface.co/settings/tokens

2. **Hardware Requirements**:
   - GPU with 8GB+ VRAM (NVIDIA recommended)
   - ~30GB disk space for model and training
   - Windows/Linux/Mac with Python 3.9+

3. **CUDA Toolkit** (for NVIDIA GPUs):
   - Install CUDA 11.8+ from https://developer.nvidia.com/cuda-downloads

## 🚀 Installation

### Step 1: Setup Python Environment

```powershell
# Create virtual environment
python -m venv .venv

# Activate it
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Upgrade pip
python -m pip install --upgrade pip
```

### Step 2: Install Dependencies

```powershell
# Install PyTorch with CUDA support (for NVIDIA GPUs)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other requirements
pip install -r requirements.txt

# Optional: Install xformers for better memory efficiency
pip install xformers
```

### Step 3: Login to HuggingFace

```powershell
huggingface-cli login
# Enter your access token when prompted
```

## 📸 Preparing Training Data

1. **Collect selfies** (10-20 images recommended):
   - Multiple angles (front, side, 3/4 view)
   - Different lighting conditions
   - Various expressions (neutral, smiling, etc.)
   - Clear, high-quality photos
   - Different outfits/settings

2. **Add to training folder**:
   ```
   training_data/
   ├── selfie_01.jpg
   ├── selfie_02.jpg
   ├── selfie_03.jpg
   └── ...
   ```

3. **Image guidelines**:
   - Format: JPG or PNG
   - Resolution: 512x512+ (will be resized)
   - Face clearly visible
   - No heavy filters or edits

## 🏃 Running Training

```powershell
# Make sure virtual environment is activated
.venv\Scripts\activate

# Run the training script
python src/train_flora_lora.py
```

### What Happens During Training:

1. ✓ Downloads FLUX.1-dev model (~20GB)
2. ✓ Generates realistic captions for your images
3. ✓ Sets up LoRA training pipeline
4. ✓ Trains for ~2000 steps (~2-4 hours on 8GB VRAM)
5. ✓ Saves trained LoRA to `lora_out/flora_lora.safetensors`
6. ✓ Generates example dating profile photos

### Training Progress

Monitor training in real-time:
```powershell
# In another terminal, start TensorBoard
tensorboard --logdir=logs
# Open http://localhost:6006 in your browser
```

## 🎨 Generating New Photos

After training, the script automatically generates example photos. To create more:

```python
from diffusers import FluxPipeline
import torch

# Load model with your LoRA
pipeline = FluxPipeline.from_pretrained(
    "c:/Shiv/Projects/ImageGen/models/flux-1-dev",
    torch_dtype=torch.float16,
)
pipeline.load_lora_weights("lora_out/flora_lora.safetensors")
pipeline = pipeline.to("cuda")

# Generate realistic photo
prompt = "professional dating profile photo of flora, natural smile, soft lighting, realistic features, genuine expression"
image = pipeline(prompt, num_inference_steps=30, guidance_scale=7.5).images[0]
image.save("my_profile_photo.png")
```

## 📝 Example Prompts for Realistic Photos

Use these prompts with your LoRA for best results:

```
"professional dating profile photo of flora, natural smile, soft natural lighting, realistic facial features, genuine expression, high quality photograph"

"casual outdoor photo of flora, golden hour lighting, authentic appearance, photorealistic portrait, natural colors, real person"

"close-up portrait of flora, natural indoor lighting, realistic skin texture, confident expression, professional photography, no filters"

"flora in business casual attire, natural daylight, realistic features, authentic human portrait, approachable expression"

"candid photo of flora, natural environment, soft shadows, photorealistic rendering, genuine smile, true-to-life appearance"
```

## ⚙️ Configuration

Edit settings in `src/train_flora_lora.py` class `TrainingConfig`:

```python
# Training duration
MAX_TRAIN_STEPS = 2000  # Increase for better quality (longer training)

# Image resolution
RESOLUTION = 512  # Can try 768 if you have more VRAM

# LoRA strength
LORA_RANK = 16  # Higher = more expressive but needs more VRAM
LORA_ALPHA = 16

# Learning rate
LEARNING_RATE = 1e-4  # Lower = more stable, higher = faster learning
```

## 🐛 Troubleshooting

### Out of Memory (OOM) Errors

```python
# In train_flora_lora.py, reduce:
RESOLUTION = 384  # Lower resolution
LORA_RANK = 8  # Smaller LoRA
GRADIENT_ACCUMULATION_STEPS = 8  # More accumulation
```

### CUDA Not Available

```powershell
# Install PyTorch with CUDA
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Slow Training

```powershell
# Install xformers for faster attention
pip install xformers
```

### HuggingFace Access Denied

1. Accept FLUX.1-dev license: https://huggingface.co/black-forest-labs/FLUX.1-dev
2. Re-run `huggingface-cli login` with valid token

## 📂 Project Structure

```
ImageGen/
├── src/
│   ├── train_flora_lora.py  # Main training script
│   ├── main.py              # Original generation script
│   └── helpers.py           # Utility functions
├── training_data/           # Your selfies go here
│   ├── selfie_*.jpg
│   └── captions.json        # Auto-generated
├── models/
│   └── flux-1-dev/          # Downloaded FLUX model
├── lora_out/
│   ├── flora_lora.safetensors  # Trained LoRA (final)
│   └── checkpoint-*/           # Training checkpoints
├── generated_photos/        # Output images
├── logs/                    # TensorBoard logs
└── requirements.txt
```

## 🎯 Best Practices for Realistic Results

1. **Training Data Quality**:
   - Use recent, clear photos
   - Consistent person across all images
   - Variety in angles and lighting
   - No heavy makeup or filters

2. **Prompt Engineering**:
   - Always use "flora" token in prompts
   - Emphasize "realistic", "natural", "photorealistic"
   - Avoid artistic/stylized terms
   - Specify lighting (natural, soft, golden hour)

3. **Training Duration**:
   - 1500-2500 steps is usually optimal
   - Watch TensorBoard - stop if loss plateaus
   - Can always resume from checkpoints

## 📊 Expected Results

- **Training Time**: 2-4 hours on 8GB VRAM GPU
- **Quality**: Realistic photos that preserve your actual appearance
- **Variety**: Can generate different poses, lighting, settings
- **Consistency**: Maintains your facial features across generations

## 🔧 Advanced Usage

### Resume from Checkpoint

```python
# In train_flora_lora.py, modify:
lora_path = config.OUTPUT_DIR / "checkpoint-1000"
pipeline.load_lora_weights(str(lora_path))
# Continue training or use for inference
```

### Adjust LoRA Strength During Inference

```python
# Stronger effect (1.0 = default)
pipeline.set_adapters(["flora"], adapter_weights=[1.5])

# Weaker effect
pipeline.set_adapters(["flora"], adapter_weights=[0.5])
```

## 📜 License

- FLUX.1-dev: Subject to HuggingFace license
- This code: MIT License

## 🤝 Contributing

Issues and improvements welcome! This is designed as a complete, ready-to-run solution.

---

**Ready to create your realistic dating profile photos? Add your selfies to `training_data/` and run the script!**
