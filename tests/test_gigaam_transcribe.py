import types
import unittest
from unittest import mock

import numpy as np

from psy_protocol import gigaam_transcribe

SAMPLE_RATE = 16000


class FakeModel:
    def __init__(self):
        self.lengths = []

    def recognize(self, waveform, sample_rate):
        self.lengths.append(len(waveform) / sample_rate)
        return types.SimpleNamespace(
            text='Да, конечно.',
            tokens=[' Да', ',', ' кон', 'ечно', '.'],
            timestamps=[0.2, 0.28, 0.6, 0.72, 0.8],
            end_timestamps=[0.24, 0.32, 0.64, 0.76, 0.84],
        )


class TranscribeRegionsTest(unittest.TestCase):
    def _run(self, regions: list) -> dict:
        self.model = FakeModel()
        self.progress = []
        audio = np.zeros((1, 20 * SAMPLE_RATE), dtype=np.float32)
        with (
            mock.patch.object(gigaam_transcribe, 'load_model', return_value=self.model),
            mock.patch.object(
                gigaam_transcribe, 'load_audio', return_value=(audio, SAMPLE_RATE),
            ),
        ):
            return gigaam_transcribe.transcribe_regions(
                'audio.wav', regions, 'model', progress_callback=self.progress.append,
            )

    def test_words_keep_punctuation_and_position_in_the_recording(self):
        result = self._run([(1.0, 3.0), (10.0, 14.0)])

        self.assertEqual(self.model.lengths, [2.0, 4.0])
        self.assertEqual(result['text'], 'Да, конечно. Да, конечно.')
        words = result['segments'][1]['words']
        self.assertEqual([word['word'] for word in words], [' Да,', ' конечно.'])
        self.assertAlmostEqual(words[1]['start'], 10.6)
        self.assertAlmostEqual(words[1]['end'], 10.84)

    def test_progress_follows_recognised_duration(self):
        self._run([(1.0, 3.0), (10.0, 14.0)])
        self.assertEqual([round(value) for value in self.progress], [33, 100])

    def test_recording_without_speech(self):
        self.assertEqual(self._run([]), {'text': '', 'segments': []})
        self.assertEqual(self.model.lengths, [])


if __name__ == '__main__':
    unittest.main()
