import sys
import os
import time
import torch
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline
from nunchaku import NunchakuZImageTransformer2DModel
from nunchaku.utils import get_precision, is_turing

# Get prompt from command line or default
prompt = sys.argv[1] if len(sys.argv) > 1 else "a young military male cooking in the kitchen for therapy"

# Output directory
output_dir = r"wwwroot/zimage"
os.makedirs(output_dir, exist_ok=True)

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

# Generate the image
image = pipe(
    prompt=prompt,
    height=928,
    width=1664,
    num_inference_steps=8,
    guidance_scale=0.0,
    generator=torch.Generator().manual_seed(int(time.time()) % 100000),  # unique-ish seed
).images[0]

#old 
#height=1024,
#width=1536,

# Save with a unique filename
timestamp = int(time.time() * 1000)
output_path = os.path.join(output_dir, f"zimage_{timestamp}.png")
image.save(output_path)

print(output_path)  # return the path to C# code
