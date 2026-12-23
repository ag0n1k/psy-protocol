import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from psy_protocol.diarization import SpeakerSegment
from psy_protocol.io_utils import load_json, save_json
from psy_protocol.models import DiarizationResult
from psy_protocol.pipeline import ProcessingOptions
from psy_protocol.stages import alignment_stage, asr, diarization_stage


def _ignore_progress(*args) -> None:
    pass


class AsrCacheTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.cache_dir = Path(temp_dir.name)

    def _run(self, model: str) -> str:
        def fake_transcribe(audio_path, model_path, **kwargs):
            segment = {'start': 0.0, 'end': 1.0, 'text': f'text by {model_path}', 'words': []}
            return {'text': segment['text'], 'segments': [segment]}

        with mock.patch.object(asr, 'transcribe_audio', side_effect=fake_transcribe) as engine:
            result = asr.run_asr(
                Path('audio.wav'),
                ProcessingOptions(whisper_model=model),
                self.cache_dir,
                _ignore_progress,
            )
        self.engine_calls = engine.call_count
        return result.segments[0].text

    def test_same_model_reuses_cache(self):
        self._run('model-a')
        self._run('model-a')
        self.assertEqual(self.engine_calls, 0)

    def test_changed_model_replaces_cached_segments(self):
        self._run('model-a')
        self.assertEqual(self._run('model-b'), 'text by model-b')

    def test_cache_written_before_decoding_fix_is_not_reused(self):
        self._run('model-a')
        save_json(self.cache_dir / 'transcript_meta.json', {'transcription_method': 'whisper'})
        self._run('model-a')
        self.assertEqual(self.engine_calls, 1)

    def _run_qwen(self) -> None:
        replica = {'speaker': 'SPEAKER_00', 'text': 'text by qwen', 'start': 0.0, 'end': 1.0}
        diarization = DiarizationResult(segments=[], method='test', params={})
        with (
            mock.patch.object(alignment_stage, 'run_diarization', return_value=diarization),
            mock.patch(
                'psy_protocol.qwen_transcribe.transcribe_per_diarization', return_value=[replica],
            ),
        ):
            alignment_stage.run_qwen_combined(
                Path('audio.wav'), ProcessingOptions(), self.cache_dir, _ignore_progress,
            )

    def test_raw_text_follows_the_last_run(self):
        raw_text_path = self.cache_dir / 'transcript.txt'
        self._run('model-a')
        self._run_qwen()
        self.assertEqual(raw_text_path.read_text(encoding='utf-8').strip(), 'text by qwen')
        self._run('model-a')
        self.assertEqual(raw_text_path.read_text(encoding='utf-8').strip(), 'text by model-a')


class DiarizationCacheTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.cache_dir = Path(temp_dir.name)
        self.fresh = [SpeakerSegment(start=0.0, end=5.0, speaker='SPEAKER_00')]

    def _run(self) -> int:
        with (
            mock.patch.object(
                diarization_stage, 'diarize_audio_mlx', return_value=list(self.fresh),
            ) as segmentation,
            mock.patch.object(
                diarization_stage, 'load_audio', return_value=(np.zeros((1, 16000)), 16000),
            ),
            mock.patch.object(
                diarization_stage, 'cluster_segments_by_embeddings', return_value=list(self.fresh),
            ),
        ):
            diarization_stage.run_diarization(
                Path('audio.wav'), ProcessingOptions(), self.cache_dir, _ignore_progress,
            )
        return segmentation.call_count

    def test_current_cache_is_reused(self):
        self._run()
        self.assertEqual(self._run(), 0)

    def test_caches_from_broken_segmentation_are_recomputed(self):
        self._run()
        post_path = self.cache_dir / 'diarization_post.json'
        save_json(post_path, {**load_json(post_path), 'method': 'embedding_clustering_v4'})
        raw_path = self.cache_dir / 'diarization.json'
        raw_payload = load_json(raw_path)
        raw_payload.pop('method', None)
        save_json(raw_path, raw_payload)

        self.assertEqual(self._run(), 1)


if __name__ == '__main__':
    unittest.main()
