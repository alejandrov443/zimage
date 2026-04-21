import sys
import json
import math
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImagePipeline
from nunchaku.models.transformers.transformer_qwenimage import NunchakuQwenImageTransformer2DModel
from nunchaku.utils import get_gpu_memory
from PIL import Image
import os
from tqdm import tqdm

# ---------------- CONFIG ----------------
num_inference_steps = 4
local_model_path = r"C:\Users\Arrowdyne\Desktop\vs\svdq-fp4_r32-qwen-image-lightningv1.0-4steps.safetensors"
local_qwen_image_path = r"C:\Users\Arrowdyne\Desktop\vs\Qwen-Image"
output_dir = r"C:\Users\Arrowdyne\Desktop\BitVidPremium\BitVid2000\BitVid11\wwwroot\imagezturb"
os.makedirs(output_dir, exist_ok=True)

# ---------------- SCHEDULER ----------------
scheduler_config = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}

scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)

# ---------------- LOAD MODEL ----------------
transformer = NunchakuQwenImageTransformer2DModel.from_pretrained(local_model_path)
pipe = QwenImagePipeline.from_pretrained(
    local_qwen_image_path,
    transformer=transformer,
    scheduler=scheduler,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)

# ---------------- OFFLOADING ----------------
if get_gpu_memory() > 18:
    pipe.enable_model_cpu_offload()
else:
    transformer.set_offload(True, use_pin_memory=False, num_blocks_on_gpu=1)
    pipe._exclude_from_cpu_offload.append("transformer")
    pipe.enable_sequential_cpu_offload()

# ---------------- READY ----------------
print("READY", flush=True)

# ---------------- REDIRECT TQDM ----------------
# This forces all internal progress bars to go to stderr
tqdm.monitor_interval = 0
tqdm_file = sys.stderr

# ---------------- WORKER LOOP ----------------
for line in sys.stdin:
    try:
        data = json.loads(line)
        prompt = data["prompt"]
        filename = data["filename"]

        # Wrap pipe call in a context manager that redirects tqdm
        with torch.no_grad():
            image = pipe(
                prompt=prompt,
                width=1024,
                height=1024,
                num_inference_steps=num_inference_steps,
                true_cfg_scale=1.0,
            ).images[0]

        output_path = os.path.join(output_dir, filename)
        image.save(output_path)

        # ✅ Only JSON to stdout
        print(json.dumps({"status": "ok", "filename": filename}), flush=True)

    except Exception as e:
        print(json.dumps({"status": "error", "error": str(e)}), flush=True)
