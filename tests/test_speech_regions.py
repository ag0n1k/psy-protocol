import unittest

import mlx.core as mx
import numpy as np

from psy_protocol.diarization import logits_to_speech_regions, process_audio_chunks

FRAME = 0.02
NON_SPEECH, FIRST_SPEAKER = 0, 1


def _regions(*parts: tuple, duration: float = None) -> list:
    """parts — пары (длительность в секундах, вероятность речи)."""
    speech = np.concatenate([np.full(round(length / FRAME), value) for length, value in parts])
    probs = np.full((len(speech), 7), 1e-9)
    probs[:, NON_SPEECH] = 1 - speech
    probs[:, FIRST_SPEAKER] = speech
    frame_times = np.arange(len(speech)) * FRAME
    duration = len(speech) * FRAME if duration is None else duration
    return logits_to_speech_regions(mx.array(np.log(probs + 1e-9)), frame_times, duration)


class SpeechRegionsTest(unittest.TestCase):
    def assert_regions(self, actual: list, expected: list) -> None:
        self.assertEqual(len(actual), len(expected), actual)
        np.testing.assert_allclose(actual, expected, atol=2 * FRAME)

    def test_short_reply_is_kept(self):
        regions = _regions((3, 0.0), (0.3, 1.0), (3, 0.0))
        self.assert_regions(regions, [(2.8, 3.5)])

    def test_short_pause_is_joined_and_long_pause_splits(self):
        regions = _regions(
            (1, 0.0), (2, 1.0), (0.5, 0.0), (2, 1.0), (1.5, 0.0), (2, 1.0), (1, 0.0),
        )
        self.assert_regions(regions, [(0.8, 5.7), (6.8, 9.2)])

    def test_padding_stays_inside_the_recording(self):
        self.assert_regions(_regions((2, 1.0), duration=2.0), [(0.0, 2.0)])

    def test_long_speech_is_cut_at_the_quietest_point_without_overlap(self):
        regions = _regions((18, 1.0), (0.4, 0.4), (17, 1.0))
        cut = regions[0][1]
        self.assertTrue(18.0 <= cut <= 18.4, cut)
        self.assert_regions(regions, [(0.0, cut), (cut, 35.4)])

    def test_every_region_fits_the_model(self):
        regions = _regions((200, 0.9))
        self.assertLessEqual(max(end - start for start, end in regions), 28.5)
        self.assertAlmostEqual(sum(end - start for start, end in regions), 200, delta=0.5)

    def test_position_does_not_drift_in_a_long_recording(self):
        sample_rate, duration, speech_start = 16000, 600, 580
        audio = np.zeros((1, duration * sample_rate), dtype=np.float32)
        audio[0, speech_start * sample_rate:] = 1.0

        def model(chunk):
            samples = np.array(chunk)[0]
            centers = ((np.arange(589) + 0.5) * len(samples) / 589).astype(int)
            logits = np.zeros((1, 589, 7), dtype=np.float32)
            logits[0, np.arange(589), (samples[centers] > 0).astype(int)] = 20.0
            return mx.array(logits)

        logits, frame_times = process_audio_chunks(audio, model)
        self.assert_regions(
            logits_to_speech_regions(logits, frame_times, duration), [(579.8, 600.0)],
        )

    def test_silence_gives_no_regions(self):
        self.assertEqual(_regions((5, 0.0)), [])


if __name__ == '__main__':
    unittest.main()
