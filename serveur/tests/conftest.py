from __future__ import annotations

import asyncio
import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def make_jpeg(seed: int = 0, size=(160, 120)) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray((rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


def make_wav(seconds: float = 1.0, rate: int = 16000, channels: int = 1, width: int = 2, freq: float = 440.0) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    sig = 0.5 * np.sin(2 * np.pi * freq * t)
    if width == 1:
        raw = (sig * 127 + 128).astype(np.uint8)
    elif width == 2:
        raw = (sig * 32767).astype("<i2")
    elif width == 3:
        ints = (sig * 8388607).astype(np.int32)
        raw = np.stack([(ints >> s) & 0xFF for s in (0, 8, 16)], axis=1).astype(np.uint8)
    else:
        raw = (sig * 2147483647).astype("<i4")
    raw = np.repeat(raw, channels, axis=0)  # canaux entrelacés identiques
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(raw.tobytes())
    return buf.getvalue()


class FakeCentral:
    """Faux serveur de centralisation TCP : enregistre les lignes reçues et répond OK."""

    def __init__(self, answer: str = "OK"):
        self.lines: list[str] = []
        self.answer = answer
        self.server: asyncio.base_events.Server | None = None
        self.connections = 0

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        try:
            while line := await reader.readline():
                text = line.decode().rstrip("\n")
                if not text:
                    break
                self.lines.append(text)
                writer.write((self.answer + "\n").encode())
                await writer.drain()
        finally:
            writer.close()

    async def start(self, port: int = 0) -> int:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", port)
        return self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None

    async def wait_lines(self, n: int, timeout: float = 5.0) -> list[str]:
        async def _wait():
            while len(self.lines) < n:
                await asyncio.sleep(0.02)
        await asyncio.wait_for(_wait(), timeout)
        return self.lines


@pytest.fixture
async def fake_central():
    central = FakeCentral()
    yield central
    await central.stop()


def write_tiny_onnx(folder: Path, task: str, kind: str, labels: list[str], weights: np.ndarray,
                    preprocess: dict | None = None) -> None:
    """Modèle ONNX minuscule : moyenne globale par canal puis produit matriciel -> logits."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    channels = weights.shape[0]
    shape = ["batch", channels, "h", "w"]
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"]),
            helper.make_node("MatMul", ["flat", "W"], ["logits"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", weights.shape[1]])],
        [numpy_helper.from_array(weights.astype(np.float32), "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    folder.mkdir(parents=True, exist_ok=True)
    onnx.save(model, folder / "model.onnx")
    meta = {"task": task, "kind": kind, "labels": labels, "version": "test", "preprocess": preprocess or {}}
    (folder / "meta.json").write_text(json.dumps(meta))
