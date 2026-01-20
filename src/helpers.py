import pathlib
from PIL import Image
import torch
from torchvision import transforms
from diffusers import FluxPipeline
import logging 

logger = logging.getLogger(__name__)


def load_images_to_tensor_array(folder=pathlib.Path("../training_data"), size=512) -> torch.Tensor:
    """Load images from folder and convert to tensor array"""
    images = []
    for item in folder.iterdir():
        if item.is_file() and item.suffix.lower() in (".jpg", ".png", ".jpeg"):
            logger.info(f"Transforming image {item.name} to tensor")
            
            full_path = pathlib.Path.joinpath(folder, item)
            image = Image.open(full_path).convert("RGB")
            
            transformation = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])
            
            tensor = transformation(image)
            images.append(tensor)
    
    if not images:
        raise ValueError(f"No images found in {folder}")
    
    return torch.stack(images)


def download_model(model_id="black-forest-labs/FLUX.1-dev", save_dir=pathlib.Path('../models')) -> pathlib.Path:
    """
    Download FLUX model from HuggingFace if not already present.
    
    Args:
        model_id: HuggingFace model ID
        save_dir: Directory to save the model
        
    Returns:
        Path to the downloaded model
    """
    save_dir = pathlib.Path(save_dir)
    models_path = save_dir / "flux_base"
    
    if models_path.exists():
        logger.info("flux_base model already exists, skipping download")
        return models_path
    
    logger.info(f"Downloading {model_id}...")
    models_path.mkdir(parents=True, exist_ok=True)
    
    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        use_safetensors=True
    )
    
    pipe.save_pretrained(str(models_path))
    logger.info(f"Model saved to {models_path}")
    
    return models_path


def setup_directory():
    """Setup required directories for the project"""
    logging_path = pathlib.Path("../logs")
    models_path = pathlib.Path("../models")
    training_data_path = pathlib.Path("../training_data")
    lora_out_path = pathlib.Path("../lora_out")
    
    for path in [logging_path, models_path, training_data_path, lora_out_path]:
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {path}")











