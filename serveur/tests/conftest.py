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


def write_tiny_detector(path: Path, box: tuple[float, float, float, float], n_classes: int) -> None:
    """Faux détecteur YOLO : une seule ancre, la boîte `box` (cx, cy, w, h en pixels de
    l'image redimensionnée) ; la confiance de la classe 0 vaut
    sigmoid(10 × (luminosité moyenne - 0,2)) : une image noire est vide, une
    image rouge ou bleue contient l'objet (≈ 0,79)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rows = 4 + n_classes
    base = np.zeros((1, rows, 1), dtype=np.float32)
    base[0, :4, 0] = box
    mask = np.zeros((1, rows, 1), dtype=np.float32)
    mask[0, 4, 0] = 1.0
    consts = {"base": base, "mask": mask, "offset": np.array(0.2, np.float32), "scale": np.array(10.0, np.float32)}
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0),
            helper.make_node("Sub", ["mean", "offset"], ["centered"]),
            helper.make_node("Mul", ["centered", "scale"], ["scaled"]),
            helper.make_node("Sigmoid", ["scaled"], ["animal"]),
            helper.make_node("Mul", ["mask", "animal"], ["score"]),
            helper.make_node("Add", ["base", "score"], ["output0"]),
        ],
        "tiny_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, rows, 1])],
        [numpy_helper.from_array(v, k) for k, v in consts.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


def write_tiny_smoke_detector(folder: Path, box: tuple[float, float, float, float],
                              detector: dict | None = None) -> None:
    """Faux Pyronear : detector.onnx à une classe + meta.json (pipeline "detect")."""
    folder.mkdir(parents=True, exist_ok=True)
    write_tiny_detector(folder / "detector.onnx", box, n_classes=1)
    meta = {
        "task": "smoke", "kind": "image", "pipeline": "detect", "labels": ["background", "smoke"],
        "output": "probabilities", "version": "test-smoke",
        "detector": {"size": 64, "stride": 32, "auto": False, "min_conf": 0.05, "max_box_width": 0.4,
                     **(detector or {})},
    }
    (folder / "meta.json").write_text(json.dumps(meta))


def write_tiny_pipeline(folder: Path, labels: list[str], box: tuple[float, float, float, float],
                        classifier_weights: np.ndarray, detector: dict | None = None,
                        verify_labels: list[str] | None = None) -> None:
    """Faux DeepFaune : detector.onnx (voir write_tiny_detector) + classifier.onnx + meta.json.

    Classifieur : moyenne par canal puis produit matriciel, comme write_tiny_onnx.
    """
    write_tiny_onnx(folder, "fauna", "image", labels[1:], classifier_weights)
    (folder / "model.onnx").replace(folder / "classifier.onnx")
    write_tiny_detector(folder / "detector.onnx", box, n_classes=3)
    meta = {
        "task": "fauna", "kind": "image", "pipeline": "detect_classify", "labels": labels,
        "output": "probabilities", "version": "test-pipeline",
        "detector": {"size": 64, "stride": 32, "threshold": 0.6, **(detector or {})},
        "classifier": {"output": "logits", "preprocess": {"size": 16, "resample": "bicubic"}},
        "verify_labels": verify_labels or [],
    }
    (folder / "meta.json").write_text(json.dumps(meta))


# Faux SpeciesNet : 7 classes, taxonomie minuscule, « pays » où le tigre et le chevreuil sont absents
SPECIESNET_CLASSES = ["blank", "human", "vehicle", "jaguar", "tiger", "ocelot", "roe_deer"]
SPECIESNET_TAXA = ["panthera_species", "leopardus_species", "capreolus_species",  # genres
                   "cat_family", "deer_family",                                   # familles
                   "carnivorous_mammals", "even_toed_ungulates",                  # ordres
                   "mammal",                                                      # classe
                   "animal"]                                                      # règne


def tiny_speciesnet_tables() -> dict:
    return {
        "country": "GUF",
        "class_names": SPECIESNET_CLASSES,
        "taxon_names": SPECIESNET_TAXA,
        "levels": {"genus": [0, 3], "family": [3, 5], "order": [5, 7], "class": [7, 8], "kingdom": [8, 9]},
        "class_taxa": [[], [7, 8], [], [0, 3, 5, 7, 8], [0, 3, 5, 7, 8], [1, 3, 5, 7, 8], [2, 4, 6, 7, 8]],
        "blocked_classes": [4, 6],
        "blocked_taxa": [2],
        "special": {"blank": 0, "human": 1, "vehicle": 2},
        "animal_name": "animal",
        "unknown_name": "unknown",
    }


def write_tiny_yolov5_detector(path: Path, box: tuple[float, float, float, float]) -> None:
    """Faux MegaDetector v5 : sortie (1, 1, 8) = x, y, l, h, objet, animal, personne, véhicule.

    objet = sigmoid(10 × (luminosité moyenne - 0,25)) : image noire ≈ 0,08
    (sous le seuil de classement 0,1), image rouge, verte ou bleue ≈ 0,70.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    base = np.zeros((1, 1, 8), dtype=np.float32)
    base[0, 0, :4] = box
    base[0, 0, 5] = 1.0
    mask = np.zeros((1, 1, 8), dtype=np.float32)
    mask[0, 0, 4] = 1.0
    consts = {"base": base, "mask": mask, "offset": np.array(0.25, np.float32), "scale": np.array(10.0, np.float32)}
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0),
            helper.make_node("Sub", ["mean", "offset"], ["centered"]),
            helper.make_node("Mul", ["centered", "scale"], ["scaled"]),
            helper.make_node("Sigmoid", ["scaled"], ["obj"]),
            helper.make_node("Mul", ["mask", "obj"], ["score"]),
            helper.make_node("Add", ["base", "score"], ["output"]),
        ],
        "tiny_megadetector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 8])],
        [numpy_helper.from_array(v, k) for k, v in consts.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


def write_tiny_speciesnet(folder: Path, box: tuple[float, float, float, float], weights: np.ndarray,
                          region: dict | None = None) -> None:
    """Faux SpeciesNet complet : detector.onnx + classifier.onnx (entrée NHWC) + speciesnet.json + meta.json."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from mediaserver.speciesnet import Tables

    folder.mkdir(parents=True, exist_ok=True)
    write_tiny_yolov5_detector(folder / "detector.onnx", box)
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["input"], ["pooled"], axes=[1, 2], keepdims=0),
            helper.make_node("MatMul", ["pooled", "W"], ["logits"]),
        ],
        "tiny_speciesnet",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 480, 480, 3])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", weights.shape[1]])],
        [numpy_helper.from_array(weights.astype(np.float32), "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, folder / "classifier.onnx")
    tables = tiny_speciesnet_tables()
    (folder / "speciesnet.json").write_text(json.dumps(tables))
    meta = {
        "task": "fauna", "kind": "image", "pipeline": "speciesnet",
        "region": region or {"name": "guyane", "country": "GUF", "lat": [2.1, 5.8], "lon": [-54.65, -51.5]},
        "labels": ["background", *Tables(tables).outputs()], "version": "test-speciesnet",
        "detector": {"format": "yolov5", "size": 64, "stride": 64, "auto": False, "min_conf": 0.01,
                     "classify_threshold": 0.1, "animal_class": 0},
        "classifier": {"tables": "speciesnet.json"},
        "verify_labels": ["animal"],
    }
    (folder / "meta.json").write_text(json.dumps(meta))
