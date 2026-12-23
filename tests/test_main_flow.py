import contextlib
import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from psy_protocol import pipeline
from psy_protocol.diarization import SpeakerSegment
from psy_protocol.models import AsrResult, AsrWord, DiarizationResult
from psy_protocol.pipeline import ProcessingOptions, process_audio_file
from psy_protocol.stages import asr, diarization_stage
from psy_protocol.stages.alignment_stage import run_alignment

QUESTION = 'Что вы сейчас чувствуете?'
STORY = 'Вчера я долго не мог уснуть, всё вспоминал наш разговор с отцом и думал о нём.'
GIGAAM, WHISPER = 'gigaam', 'whisper'
TURNS = [
    SpeakerSegment(start=0.0, end=5.0, speaker='SPEAKER_00'),
    SpeakerSegment(start=5.0, end=25.0, speaker='SPEAKER_01'),
]


def _words(text: str, start: float) -> list:
    return [
        {'word': f' {word}', 'start': start + i, 'end': start + i + 0.5}
        for i, word in enumerate(text.split())
    ]


class Engines:
    """Подменяет только модели; весь код пайплайна вокруг них настоящий."""

    def __init__(self, speech_regions: list):
        self.speech_regions = speech_regions
        self.calls = []

    def diarize(self, *args, **kwargs):
        self.calls.append('diarization')
        return (list(TURNS) if self.speech_regions else []), list(self.speech_regions)

    def gigaam(self, audio_path, regions, model_name, progress_callback):
        self.calls.append(GIGAAM)
        progress_callback(100.0)
        if not regions:
            return {'text': '', 'segments': []}
        words = _words(QUESTION, 0.5) + _words(STORY, 5.5)
        text = f'{QUESTION} {STORY}'
        return {'text': text, 'segments': [{'start': 0, 'end': 25, 'text': text, 'words': words}]}

    def whisper(self, audio_path, model_path, word_timestamps, progress_callback):
        self.calls.append(WHISPER)
        progress_callback(0.0)
        progress_callback(100.0)
        segments = [
            {'start': 0.0, 'end': 5.0, 'text': QUESTION.lower(), 'words': []},
            {'start': 5.0, 'end': 25.0, 'text': STORY.lower(), 'words': []},
        ]
        return {'text': f'{QUESTION} {STORY}'.lower(), 'segments': segments}

    @contextlib.contextmanager
    def installed(self):
        audio = np.zeros((1, 16000), dtype=np.float32)
        with (
            mock.patch.object(pipeline, 'preprocess_audio', lambda src, dst: Path(dst).touch()),
            mock.patch.object(diarization_stage, 'diarize_audio_mlx', self.diarize),
            mock.patch.object(diarization_stage, 'load_audio', return_value=(audio, 16000)),
            mock.patch.object(
                diarization_stage, 'cluster_segments_by_embeddings',
                lambda waveform, sample_rate, segments, **kwargs: segments,
            ),
            mock.patch.object(asr, 'transcribe_regions', self.gigaam),
            mock.patch.object(asr, 'transcribe_audio', self.whisper),
        ):
            yield


class MainFlowTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)
        self.audio_path = root / 'input.ogg'
        self.audio_path.touch()
        self.cache_dir = root / 'cache' / 'input'
        self.main = ProcessingOptions(
            output_docx=root / 'result.docx', transcript_dir=root / 'cache',
        )
        self.retry = dataclasses.replace(self.main, transcription_method=WHISPER)
        self.engines = Engines(speech_regions=[(0.0, 25.0)])

    def _process(self, options: ProcessingOptions) -> str:
        """Полный прогон; возвращает текст, который получит пользователь."""
        self.engines.calls.clear()
        self.percents = []
        with self.engines.installed():
            docx_path, txt_path = process_audio_file(
                self.audio_path, options, lambda stage, percent, text: self.percents.append(percent),
            )
        self.assertGreater(docx_path.stat().st_size, 0)
        return txt_path.read_text(encoding='utf-8')

    def test_recording_becomes_document_with_words_split_between_speakers(self):
        self.assertEqual(self._process(self.main), f'Т: {QUESTION}\nК: {STORY}\n')
        self.assertEqual(self.engines.calls, ['diarization', GIGAAM])

    def test_retry_gives_another_text_and_reuses_diarization(self):
        self._process(self.main)
        self.assertEqual(self._process(self.retry), f'Т: {QUESTION}\nК: {STORY}\n'.lower().replace(
            'т: ', 'Т: ', 1).replace('\nк: ', '\nК: '))
        self.assertEqual(self.engines.calls, [WHISPER])

    def test_returning_to_the_first_result_runs_no_models(self):
        first = self._process(self.main)
        self._process(self.retry)
        self.assertEqual(self._process(self.main), first)
        self.assertEqual(self.engines.calls, [])

    def test_swapped_roles_run_no_models(self):
        self._process(self.main)
        swapped = self._process(dataclasses.replace(self.main, swap_roles=True))
        self.assertEqual(swapped, f'К: {QUESTION}\nТ: {STORY}\n')
        self.assertEqual(self.engines.calls, [])

    def test_extra_files_describe_the_last_result(self):
        for options, story in (
            (self.main, STORY), (self.retry, STORY.lower()), (self.main, STORY),
        ):
            self._process(options)
            for name in ('transcript.txt', 'timed_dialogue.txt'):
                with self.subTest(name=name, method=options.transcription_method):
                    self.assertIn(story, (self.cache_dir / name).read_text(encoding='utf-8'))

    def test_progress_never_moves_back(self):
        for options in (self.main, self.retry, self.main):
            self._process(options)
            self.assertEqual(self.percents, sorted(self.percents))
            self.assertEqual(self.percents[-1], 100.0)

    def test_one_word_answer_inside_a_story_is_kept(self):
        words = [*_words('Я тогда просто ушёл', 0), *_words('Угу.', 4), *_words('И не вернулся', 5)]
        asr_result = AsrResult(
            text='', segments=[], method=GIGAAM, model='model',
            words=[AsrWord(start=w['start'], end=w['end'], word=w['word']) for w in words],
        )
        diarization = DiarizationResult(method='test', params={}, segments=[
            SpeakerSegment(start=0, end=4, speaker='SPEAKER_00'),
            SpeakerSegment(start=4, end=5, speaker='SPEAKER_01'),
            SpeakerSegment(start=5, end=8, speaker='SPEAKER_00'),
        ])
        replicas = run_alignment(asr_result, diarization, self.main).segments
        self.assertEqual(
            [(replica.role, replica.text) for replica in replicas],
            [('К', 'Я тогда просто ушёл'), ('Т', 'Угу.'), ('К', 'И не вернулся')],
        )

    def test_recording_without_speech_does_not_crash(self):
        self.engines = Engines(speech_regions=[])
        self.assertEqual(self._process(self.main), '')


if __name__ == '__main__':
    unittest.main()
