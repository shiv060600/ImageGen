import pathlib
from PIL import Image
import torch
from torchvision import transforms
from diffusers import FluxPipeline
import logging 

logger = logging.getLogger(__name__)


def load_images_to_tensor_array(folder = pathlib.Path("../training_data"), size=512) -> torch:

    images = []
    for item in folder.iterdir():
        logger.info(f"transforming image {item.name} to tensor")
        transformation = transforms.Compose([
            transforms.Resize((size,size)),
            transforms.ToTensor,
            transforms.Normalize([0.5],[0.5])
        ])
        if item.is_file() and item.suffix in (".jpg",".png"):
            full_path = pathlib.Path.joinpath(folder,item)
            image = Image.open(full_path).convert("RGB")

            tensor = transformation(image)
            images.append(tensor)
    
    return torch.stack(images)


def download_model(model_id = "black-forest-labs/FLUX.1-dev", save_dir = pathlib.Path('../models')) -> None:
    if pathlib.Path.exists(pathlib.Path.joinpath(save_dir,"flux_base")):
        logger.info("flux_base model already exists avoiding download")
        pass










