import unittest

import mlx.core as mx
import numpy as np

from psy_protocol.diarization import (
    PyannoteSegmentationModel,
    logits_to_segments,
    process_audio_chunks,
)

SAMPLE_RATE = 16000
CHUNK_FRAMES = 589
NON_SPEECH, FIRST_SPEAKER = 0, 1


def _clock_model(chunk: mx.array) -> mx.array:
    """Возвращает для каждого кадра значение сигнала в его центре."""
    samples = np.array(chunk)[0]
    centers = ((np.arange(CHUNK_FRAMES) + 0.5) * len(samples) / CHUNK_FRAMES).astype(int)
    return mx.array(np.repeat(samples[centers][None, :, None], 7, axis=-1))


def _logits(classes: list, confidence_logit: float = 10.0) -> mx.array:
    logits = np.zeros((len(classes), 7), dtype=np.float32)
    logits[np.arange(len(classes)), classes] = confidence_logit
    return mx.array(logits)


class SegmentationModelTest(unittest.TestCase):
    def test_negative_activations_reach_classifier(self):
        model = PyannoteSegmentationModel()
        model.linear1.weight = mx.zeros((128, 256))
        model.linear1.bias = mx.full((128,), -100.0)
        model.linear2.weight = mx.eye(128)
        model.linear2.bias = mx.zeros((128,))
        only_first_class = np.zeros((7, 128), dtype=np.float32)
        only_first_class[0] = 1.0
        model.classifier.weight = mx.array(only_first_class)
        model.classifier.bias = mx.zeros((7,))

        scores = np.array(model(mx.zeros((1, SAMPLE_RATE))))[0, 0]

        # leaky ReLU дважды: -100 -> -1 -> -0.01, сумма по 128 нейронам
        self.assertAlmostEqual(float(scores[0] - scores[1]), -1.28, places=3)


class FrameTimesTest(unittest.TestCase):
    def test_frame_times_match_audio_position_in_every_chunk(self):
        duration = 35
        # Сигнал равен времени в секундах, поэтому «ответ модели» — истинное время кадра.
        audio = (np.arange(SAMPLE_RATE * duration) / SAMPLE_RATE).astype(np.float32)[None]

        logits, frame_times = process_audio_chunks(audio, _clock_model)

        true_times = np.array(logits)[:, 0]
        inside_audio = true_times > 0
        errors = np.abs(frame_times[inside_audio] - true_times[inside_audio])
        self.assertLess(errors.max(), 0.05)


class LogitsToSegmentsTest(unittest.TestCase):
    def setUp(self):
        self.frame_times = np.arange(300) * 0.017

    def test_non_speech_class_is_not_a_speaker(self):
        classes = [FIRST_SPEAKER] * 100 + [NON_SPEECH] * 100 + [FIRST_SPEAKER] * 100

        segments = logits_to_segments(_logits(classes), self.frame_times, min_duration=0.5)

        self.assertEqual([s.speaker for s in segments], ['RAW_01', 'RAW_01'])

    def test_low_confidence_frames_are_silence(self):
        logits = _logits([FIRST_SPEAKER] * 300, confidence_logit=0.1)

        segments = logits_to_segments(
            logits, self.frame_times, min_duration=0.5, silence_threshold=0.35,
        )

        self.assertEqual(segments, [])


if __name__ == '__main__':
    unittest.main()
