import os
import time
import torch
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
from nunchaku import NunchakuZImageTransformer2DModel
from nunchaku.utils import get_precision, is_turing
from fastapi.staticfiles import StaticFiles



# --------------------
# FastAPI setup
# --------------------
app = FastAPI(title="Z-Image API")
app.mount("/zimage", StaticFiles(directory=os.path.abspath("wwwroot/zimage")), name="zimage")

# Simple API key for security
API_KEY = "supersecretkey"

class PromptRequest(BaseModel):
    prompt: str

# --------------------
# Load model once
# --------------------
precision = get_precision()
dtype = torch.float16 if is_turing() else torch.bfloat16

transformer = NunchakuZImageTransformer2DModel.from_pretrained(
    r"C:\zimageturbo\nunchaku\svdq-fp4_r32-z-image-turbo.safetensors", torch_dtype=dtype
)

pipe = ZImagePipeline.from_pretrained(
    r"C:\zimageturbo\nunchaku\Z-Image-Turbo",
    transformer=transformer,
    torch_dtype=dtype,
    low_cpu_mem_usage=False
)
pipe.enable_sequential_cpu_offload()

output_dir = r"wwwroot/zimage"
os.makedirs(output_dir, exist_ok=True)

# --------------------
# API endpoint
# --------------------
@app.post("/generate")
def generate(prompt_request: PromptRequest, x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API Key")

    prompt = prompt_request.prompt
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    try:
        timestamp = int(time.time() * 1000)
        output_path = os.path.join(output_dir, f"zimage_{timestamp}.png")

        # Generate image
        image = pipe(
            prompt=prompt,
            height=928,
            width=1664,
            num_inference_steps=8,
            guidance_scale=0.0,
            generator=torch.Generator().manual_seed(timestamp % 100000),
        ).images[0]

        image.save(output_path)

        # Return relative path for C#
        relative_path = "/" + output_path.replace("\\", "/").split("wwwroot/")[-1]
        return {"path": relative_path}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))