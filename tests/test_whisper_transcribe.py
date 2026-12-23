import unittest
from unittest import mock

from psy_protocol import whisper_transcribe


class TranscribeAudioTest(unittest.TestCase):
    def _decoding_options(self, progress_callback) -> dict:
        # transcribe подменяем: проверяем параметры на границе с mlx_whisper, а не модель
        with mock.patch.object(whisper_transcribe, 'mlx_whisper') as library:
            library.transcribe.__module__ = 'mlx_whisper.transcribe'
            whisper_transcribe.transcribe_audio(
                'audio.wav', 'model', word_timestamps=True, progress_callback=progress_callback,
            )
        return library.transcribe.call_args.kwargs

    def test_context_is_not_carried_between_windows(self):
        for progress_callback in (None, lambda percent: None):
            with self.subTest(progress_callback=progress_callback):
                options = self._decoding_options(progress_callback)
                self.assertIs(options.get('condition_on_previous_text'), False)

    def test_language_is_fixed_to_russian(self):
        for progress_callback in (None, lambda percent: None):
            with self.subTest(progress_callback=progress_callback):
                self.assertEqual(self._decoding_options(progress_callback).get('language'), 'ru')


if __name__ == '__main__':
    unittest.main()
