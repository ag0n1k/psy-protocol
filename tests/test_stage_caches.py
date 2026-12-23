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
                ProcessingOptions(transcription_method='whisper', whisper_model=model),
                self.cache_dir,
                _ignore_progress,
                speech_regions=[],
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

    def test_changed_decoding_options_invalidate_cache(self):
        self._run('model-a')
        with mock.patch.object(asr, 'WHISPER_DECODING_OPTIONS', {'language': 'en'}):
            self._run('model-a')
        self.assertEqual(self.engine_calls, 1)

    def test_cache_of_the_previous_version_is_not_reused(self):
        save_json(self.cache_dir / 'transcript.json', {'text': 'old', 'segments': []})
        save_json(self.cache_dir / 'transcript_meta.json', {'transcription_method': 'whisper'})
        self.assertEqual(self._run('model-a'), 'text by model-a')

    def test_gigaam_cache_depends_on_speech_regions(self):
        transcript = {'text': '', 'segments': []}
        with mock.patch.object(asr, 'transcribe_regions', return_value=transcript) as engine:
            for regions in ([(0.0, 2.0)], [(0.0, 2.0)], [(0.0, 3.0)]):
                asr.run_asr(
                    Path('audio.wav'), ProcessingOptions(), self.cache_dir, _ignore_progress,
                    speech_regions=regions,
                )
        self.assertEqual(engine.call_count, 2)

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
                diarization_stage, 'diarize_audio_mlx',
                return_value=(list(self.fresh), [(0.0, 5.2)]),
            ) as segmentation,
            mock.patch.object(
                diarization_stage, 'load_audio', return_value=(np.zeros((1, 16000)), 16000),
            ),
            mock.patch.object(
                diarization_stage, 'cluster_segments_by_embeddings', return_value=list(self.fresh),
            ),
        ):
            self.result = diarization_stage.run_diarization(
                Path('audio.wav'), ProcessingOptions(), self.cache_dir, _ignore_progress,
            )
        return segmentation.call_count

    def test_current_cache_is_reused(self):
        self._run()
        self.assertEqual(self._run(), 0)
        self.assertEqual(self.result.speech_regions, [(0.0, 5.2)])

    def test_changed_clustering_settings_keep_speech_regions(self):
        self._run()
        (self.cache_dir / 'diarization_post.json').unlink()
        self.assertEqual(self._run(), 0)
        self.assertEqual([tuple(region) for region in self.result.speech_regions], [(0.0, 5.2)])

    def test_caches_of_previous_versions_are_recomputed(self):
        for method in (None, 'embedding_clustering_v4', 'embedding_clustering_v5'):
            with self.subTest(method=method):
                self._run()
                for name in ('diarization_post.json', 'diarization.json'):
                    path = self.cache_dir / name
                    payload = load_json(path)
                    payload.pop('speech_regions')
                    save_json(path, {**payload, 'method': method})
                self.assertEqual(self._run(), 1)


if __name__ == '__main__':
    unittest.main()
