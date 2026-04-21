import torch
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline

from nunchaku import NunchakuZImageTransformer2DModel

if __name__ == "__main__":
    # CPU only
    dtype = torch.float32

    # Load the transformer model on CPU
    transformer = NunchakuZImageTransformer2DModel.from_pretrained(
        r"C:\BitVidPremium\BitVid2003\BitVid11\zimageturbo\nunchaku\svdq-fp4_r32-z-image-turbo.safetensors",
        torch_dtype=dtype,
        device_map="cpu"  # ensure model loads to CPU
    )

    # Load the ZImage pipeline on CPU
    pipe = ZImagePipeline.from_pretrained(
        r"C:\BitVidPremium\BitVid2003\BitVid11\zimageturbo\nunchaku\Z-Image-Turbo",
        transformer=transformer,
        torch_dtype=dtype,
        device_map="cpu",  # force CPU
        low_cpu_mem_usage=False
    )

    prompt = "a young military male cooking in the kitchen for therapy"

    image = pipe(
        prompt=prompt,
        height=1024,
        width=1024,
        num_inference_steps=8,
        guidance_scale=0.0,
        generator=torch.Generator(device="cpu").manual_seed(12345),
    ).images[0]

    image.save("z-image-turbo4.png")
