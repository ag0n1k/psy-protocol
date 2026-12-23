import unittest

from psy_protocol.cli import _options_from_args, build_parser


class SwapFlagTest(unittest.TestCase):
    def _options(self, *extra_args: str):
        return _options_from_args(
            build_parser().parse_args(['align', '--cache-dir', 'transcripts/stem', *extra_args]),
        )

    def test_swap_inverts_automatic_roles(self):
        options = self._options('--swap')
        self.assertTrue(options.swap_roles)
        self.assertIsNone(options.speaker_map)

    def test_explicit_speaker_map_wins_over_swap(self):
        options = self._options('--swap', '--speaker-map', 'SPEAKER_00=К,SPEAKER_01=Т')
        self.assertFalse(options.swap_roles)
        self.assertEqual(options.speaker_map, 'SPEAKER_00=К,SPEAKER_01=Т')


class TranscriptionMethodTest(unittest.TestCase):
    def test_full_pipeline_uses_gigaam_by_default(self):
        for command in (['full', '--audio', 'a.wav'], ['asr', '--audio', 'a.wav']):
            with self.subTest(command=command[0]):
                options = _options_from_args(build_parser().parse_args(command))
                self.assertEqual(options.transcription_method, 'gigaam')

    def test_method_can_be_chosen(self):
        for method in ('gigaam', 'whisper', 'qwen_asr'):
            command = ['full', '--audio', 'a.wav', '--transcription-method', method]
            options = _options_from_args(build_parser().parse_args(command))
            self.assertEqual(options.transcription_method, method)


if __name__ == '__main__':
    unittest.main()
