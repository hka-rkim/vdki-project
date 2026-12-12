"""Minimal async ComfyUI API client."""

import json
import time
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import TypedDict

import aiohttp


class Node(TypedDict):
    class_type: str
    inputs: dict[str, object]


type Workflow = dict[str, Node]


class ComfyClient:
    def __init__(self, session: aiohttp.ClientSession, address: str = "127.0.0.1:8188", verbose: bool = True) -> None:
        self.s = session
        self.address = address
        self.verbose = verbose

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    async def upload_image(self, path: Path) -> str:
        """Upload into ComfyUI's input folder; returns the name to use in a LoadImage node."""
        form = aiohttp.FormData()
        form.add_field("image", path.read_bytes(), filename=path.name)
        form.add_field("overwrite", "true")
        r = await self.s.post(f"http://{self.address}/upload/image", data=form)
        r.raise_for_status()
        return (await r.json())["name"]

    async def run(self, workflow: Workflow) -> list[bytes]:
        """Queue an API-format workflow, wait for it, return the PNG bytes of all output images."""
        client_id = str(uuid.uuid4())
        t0 = time.time()
        async with self.s.ws_connect(f"ws://{self.address}/ws?clientId={client_id}") as ws:
            r = await self.s.post(f"http://{self.address}/prompt", json={"prompt": workflow, "client_id": client_id})
            if r.status != HTTPStatus.OK:
                raise RuntimeError(f"ComfyUI rejected the workflow: {await r.text()}")
            prompt_id = (await r.json())["prompt_id"]
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue  # binary frames = live previews
                m = json.loads(msg.data)
                d = m.get("data", {})
                if d.get("prompt_id") not in (None, prompt_id):
                    continue
                if m["type"] == "progress":
                    self._log(f"  [{time.time() - t0:5.1f}s] step {d['value']}/{d['max']}")
                elif m["type"] == "execution_error":
                    raise RuntimeError(f"ComfyUI error in node {d.get('node_type')}: {d.get('exception_message')}")
                elif m["type"] == "execution_success" or (m["type"] == "executing" and d.get("node") is None):
                    break
        hist = await (await self.s.get(f"http://{self.address}/history/{prompt_id}")).json()
        images = []
        for node_out in hist[prompt_id]["outputs"].values():
            for img in node_out.get("images", []):
                params = {k: img[k] for k in ("filename", "subfolder", "type")}
                images.append(await (await self.s.get(f"http://{self.address}/view", params=params)).read())
        return images
