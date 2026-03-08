import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["ATTN_BACKEND"] = "sdpa"  # Dense attention: sdpa works on RTX 2060
os.environ["SPARSE_ATTN_BACKEND"] = "xformers"  # Sparse attention: only xformers/flash_attn supported

import cv2
import imageio
from PIL import Image
import torch
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.utils import render_utils
from trellis2.renderers import EnvMap
import o_voxel

# 1. Setup Environment Map
envmap = EnvMap(torch.tensor(
    cv2.cvtColor(cv2.imread('assets/hdri/forest.exr', cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
    dtype=torch.float32, device='cuda'
))

# 2. Load Pipeline (low_vram=True is the default)
pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")

# Convert bfloat16 -> float16 for RTX 2060 (no bf16 support).
# convert_module_to_f16 only converts Linear/Conv weights, preserving float32 norms
# (the model's mixed-precision architecture requires float32 norms for manual_cast).
from trellis2.modules.utils import convert_module_to_f16
for model in pipeline.models.values():
    model.apply(convert_module_to_f16)
    if hasattr(model, 'dtype') and model.dtype == torch.bfloat16:
        model.dtype = torch.float16
# image_cond_model stays float32 — it overflows in float16 and is only briefly on GPU

pipeline.cuda()

# 3. Load Image & Run at 512 resolution (fits in 6GB VRAM)
image = Image.open("assets/example_image/T.png")
mesh = pipeline.run(
    image,
    pipeline_type='512',       # 512³ resolution to fit in 6GB VRAM
    max_num_tokens=32768,      # reduced token budget for memory savings
)[0]
mesh.simplify(16777216)  # nvdiffrast limit

# Convert mesh data to float32 for nvdiffrast rendering (requires float32)
mesh.vertices = mesh.vertices.float()
mesh.attrs = mesh.attrs.float()

# Free GPU memory before rendering
torch.cuda.empty_cache()

# 4. Render Video (512 resolution to fit in 6GB VRAM)
video = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap, resolution=512))
imageio.mimsave("sample_6gb.mp4", video, fps=15)

# 5. Export to GLB
glb = o_voxel.postprocess.to_glb(
    vertices            =   mesh.vertices,
    faces               =   mesh.faces,
    attr_volume         =   mesh.attrs,
    coords              =   mesh.coords,
    attr_layout         =   mesh.layout,
    voxel_size          =   mesh.voxel_size,
    aabb                =   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target   =   1000000,
    texture_size        =   4096,
    remesh              =   True,
    remesh_band         =   1,
    remesh_project      =   0,
    verbose             =   True
)
glb.export("sample_6gb.glb")

print("Done! Output: sample_6gb.mp4, sample_6gb.glb")
