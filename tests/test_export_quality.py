import inspect
import os
import sys
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class ExportQualityTests(unittest.TestCase):
    def test_loader_keeps_pretrained_residency_and_operations(self):
        from runpod.server import Trellis2Engine

        pipeline = SimpleNamespace(low_vram=False, cuda=Mock())
        factory = SimpleNamespace(from_pretrained=Mock(return_value=pipeline))
        torch = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda device: SimpleNamespace(
                name="96 GB test GPU", total_memory=96 * 1024**3,
            ),
        ))
        modules = {
            "torch": torch,
            "o_voxel": SimpleNamespace(),
            "trellis2": SimpleNamespace(),
            "trellis2.pipelines": SimpleNamespace(Trellis2ImageTo3DPipeline=factory),
        }
        engine = Trellis2Engine()
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {
            "TRELLIS2_LEGACY_PROCESSING": "1", "TRELLIS2_LOW_VRAM": "1",
        }):
            engine._load_worker()
        self.assertEqual(engine.status, "ready")
        self.assertIs(engine._pipeline, pipeline)
        self.assertFalse(engine.low_vram)
        self.assertFalse(pipeline.low_vram)
        pipeline.cuda.assert_called_once_with()
        factory.from_pretrained.assert_called_once_with(engine.model_id)

    def test_inference_failure_keeps_the_requested_pipeline(self):
        from runpod.server import GenerationParams, Trellis2Engine

        engine = Trellis2Engine()
        engine.status = "ready"
        engine.vram_gb = 95.5
        engine._pipeline = SimpleNamespace(run=Mock(side_effect=RuntimeError("CUDA out of memory")))
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "mesh.glb"
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                engine.generate_glb(None, GenerationParams(pipeline_type="1536_cascade"), destination)
            self.assertFalse(destination.exists())
        self.assertEqual(engine._pipeline.run.call_count, 1)
        self.assertEqual(engine._pipeline.run.call_args.kwargs["pipeline_type"], "1536_cascade")

    def test_default_worker_runs_upstream_generation_and_export(self):
        from runpod.server import GenerationParams, Trellis2Engine

        mesh = SimpleNamespace(faces=[(0, 1, 2)], vertices=[], coords=[], attrs=[],
                               layout={}, voxel_size=1 / 1536, simplify=Mock())
        engine = Trellis2Engine()
        engine.low_vram = True
        engine.status = "ready"
        engine._pipeline = Mock()
        engine._pipeline.models = {}
        engine._pipeline.run.return_value = [mesh]
        engine._pipeline.run.__signature__ = inspect.signature(
            lambda image, *, seed, preprocess_image, pipeline_type, max_num_tokens: None
        )
        engine._o_voxel = SimpleNamespace(postprocess=SimpleNamespace(to_glb=Mock()))
        exporter = engine._o_voxel.postprocess.to_glb
        exporter.return_value.export.side_effect = lambda path, **kw: Path(path).write_bytes(b"glb")
        stages = []
        with patch.dict(os.environ, {"TRELLIS2_TEXTURE_STEPS": "25", "TRELLIS2_MAX_NUM_TOKENS": "81920"}), tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mesh.glb"
            engine.generate_glb(None, GenerationParams(pipeline_type="1536_cascade"),
                                path, on_stage=stages.append)
            self.assertEqual(path.read_bytes(), b"glb")
        engine._pipeline.run.assert_called_once_with(
            None, seed=42, preprocess_image=True, pipeline_type="1536_cascade", max_num_tokens=81920
        )
        engine._pipeline.decode_shape_slat.assert_not_called()
        mesh.simplify.assert_called_once_with(16_777_216)
        self.assertIs(exporter.call_args.kwargs["faces"], mesh.faces)
        self.assertEqual(stages, ["diffusion_inference", "simplifying_mesh",
                                  "baking_textures", "exporting_glb"])
