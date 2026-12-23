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


if __name__ == '__main__':
    unittest.main()
