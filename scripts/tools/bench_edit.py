"""Benchmark FLUX 3 Klein image edit across models, step counts and sizes (same seed + prompt).

    uv run --extra data-generation scripts/tools/bench_edit.py data/viewports/arm.png --steps 4 8 16 --sizes 1.0:1.0

Each model gets one untimed warm-up run (model loading). Needs a running ComfyUI server
(started automatically if none is running).
"""

import argparse
import asyncio
import time
from pathlib import Path

import aiohttp

from vdki import dataset
from vdki.data_generation.image_generation.comfy import ComfyClient, comfy_server, output_size
from vdki.data_generation.image_generation.comfy.photo import GenerationConfig, edit_workflow

DEFAULT_PROMPT = (
    "Turn <ref_image_0> into a real full-color photograph taken in a modern robotics research lab. "
    "Keep the robot arm exactly as in <ref_image_0>: identical pose, joint angles, link shapes, proportions, "
    "camera angle, framing and position in the frame. Replace the grey 3D viewport floor, grid lines and axis "
    "lines with the real lab. Soft overhead light, natural shadows under the robot base, realistic sensor noise."
)


async def run(args: argparse.Namespace, address: str) -> None:
    image, out_dir = Path(args.image), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = [tuple(map(float, sz.split(":"))) for sz in args.sizes]  # "OUTPUT_MP:REFERENCE_MP"
    results = []
    async with aiohttp.ClientSession() as s:
        client = ComfyClient(s, address, verbose=False)
        ref = await client.upload_image(image)
        for unet in args.unets:
            tag = unet.removeprefix("flux3-image-klein-").removesuffix(".safetensors")
            runs = [(None, sizes[0])] + [(st, sz) for st in args.steps for sz in sizes]  # None = warm-up
            for steps, (out_mp, ref_mp) in runs:
                w, h = output_size(image, out_mp)
                # the warm-up uses another seed, otherwise ComfyUI's cache would serve the first timed run
                wf = edit_workflow(
                    ref,
                    args.prompt,
                    args.seed if steps else args.seed + 1,
                    (w, h),
                    GenerationConfig(steps=steps or 4, ref_megapixels=ref_mp, unet=unet, prefix="bench"),
                )
                t0 = time.time()
                png = (await client.run(wf))[0]
                if steps is None:
                    continue
                f = out_dir / f"{tag}_{steps}steps_{w}x{h}_ref{ref_mp}.png"
                f.write_bytes(png)
                results.append(
                    {
                        "model": tag,
                        "steps": steps,
                        "size": f"{w}x{h}",
                        "ref_mp": ref_mp,
                        "seconds": round(time.time() - t0, 2),
                        "file": str(f.resolve()),
                    }
                )
                print(
                    f"{tag:14} {steps:3} steps  {w}x{h}  ref {ref_mp}  {results[-1]['seconds']:6.2f}s",
                    flush=True,
                )
    dataset.write_json(out_dir / "bench_results.json", results)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--unets", nargs="+", default=["flux3-image-klein-int8-convrot.safetensors"])
    p.add_argument("--steps", nargs="+", type=int, default=[4, 8, 16])
    p.add_argument("--sizes", nargs="+", default=["1.0:1.0"], help="OUTPUT_MP:REFERENCE_MP pairs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--comfy-dir", default="~/ComfyUI")
    p.add_argument("--out", default="data/bench")
    args = p.parse_args()
    with comfy_server(args.comfy_dir) as address:
        asyncio.run(run(args, address))


if __name__ == "__main__":
    main()
