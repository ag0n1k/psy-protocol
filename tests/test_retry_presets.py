import unittest

from psy_protocol.models import AsrResult, AsrSegment, DiarizationResult
from psy_protocol.diarization import SpeakerSegment
from psy_protocol.pipeline import ProcessingOptions
from psy_protocol.stages.alignment_stage import run_alignment

try:
    from bot import PRESET_LABELS, apply_preset
except ModuleNotFoundError as exc:
    if exc.name != 'aiogram':
        raise
    apply_preset = None

QUESTION = 'Что вы сейчас чувствуете?'
STORY = (
    'Вчера я долго не мог уснуть, всё вспоминал наш разговор с отцом и думал, '
    'почему мне до сих пор так трудно сказать ему о том, что меня задевает.'
)


def _roles(options: ProcessingOptions, turns: list) -> list:
    """Роли реплик; turns — пары (спикер, текст) по секунде каждая."""
    asr = AsrResult(
        text='',
        segments=[AsrSegment(i, i + 1, text) for i, (_, text) in enumerate(turns)],
        words=[],
        method='whisper',
        model='model',
    )
    diarization = DiarizationResult(
        segments=[SpeakerSegment(i, i + 1, speaker) for i, (speaker, _) in enumerate(turns)],
        method='test',
        params={},
    )
    return [replica.role for replica in run_alignment(asr, diarization, options).segments]


@unittest.skipIf(apply_preset is None, 'aiogram is not installed')
class RetryPresetsTest(unittest.TestCase):
    def setUp(self):
        self.base = ProcessingOptions(word_timestamps=False)

    def test_swap_inverts_roles_whoever_speaks_first(self):
        therapist_first = [('SPEAKER_00', QUESTION), ('SPEAKER_01', STORY)]
        client_first = [('SPEAKER_00', STORY), ('SPEAKER_01', QUESTION)]
        opposite = {'К': 'Т', 'Т': 'К'}
        for turns in (therapist_first, client_first):
            with self.subTest(first_speaker_text=turns[0][1][:10]):
                before = _roles(self.base, turns)
                after = _roles(apply_preset(self.base, 'swap'), turns)
                self.assertEqual(after, [opposite[role] for role in before])

    def test_other_approach_uses_another_recognition_method_and_returns_back(self):
        retried = apply_preset(self.base, 'other_approach')
        self.assertEqual(retried.transcription_method, 'whisper')
        returned = apply_preset(retried, 'other_approach')
        self.assertEqual(returned.transcription_method, self.base.transcription_method)

    def test_second_swap_restores_roles(self):
        swapped = apply_preset(self.base, 'swap')
        self.assertTrue(swapped.swap_roles)
        self.assertFalse(apply_preset(swapped, 'swap').swap_roles)

    def test_swapped_roles_survive_another_recognition(self):
        retried = apply_preset(apply_preset(self.base, 'swap'), 'other_approach')
        self.assertTrue(retried.swap_roles)

    def test_shown_result_settings_are_not_changed_in_place(self):
        apply_preset(self.base, 'swap')
        self.assertFalse(self.base.swap_roles)

    def test_buttons_do_not_name_recognition_engines(self):
        labels = ' '.join(PRESET_LABELS.values()).lower()
        for name in ('gigaam', 'whisper', 'qwen'):
            self.assertNotIn(name, labels)


if __name__ == '__main__':
    unittest.main()
