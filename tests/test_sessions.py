import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.test_main_flow import QUESTION, STORY, Engines

try:
    import bot
except ModuleNotFoundError as exc:
    if exc.name != 'aiogram':
        raise
    bot = None

CHAT_ID = 1


@unittest.skipIf(bot is None, 'aiogram is not installed')
class ShownResultTest(unittest.IsolatedAsyncioTestCase):
    """Кнопки работают с результатом, который пользователь видел последним."""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.work_dir = Path(temp_dir.name) / 'work'
        self.work_dir.mkdir()
        self.audio_path = self.work_dir / 'input.ogg'
        self.audio_path.touch()
        self.sessions_file = Path(temp_dir.name) / 'sessions.json'
        self.settings = mock.Mock(whisper_model=None, diarization_model=None, max_speakers=None)
        for target, value in (
            ('SESSIONS_FILE', self.sessions_file), ('job_sessions', {}),
            ('processing_chats', set()), ('active_work_dirs', set()),
        ):
            patcher = mock.patch.object(bot, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        bot.job_sessions[CHAT_ID] = bot.JobSession(
            work_dir=self.work_dir,
            audio_path=self.audio_path,
            options=bot.build_processing_options(
                self.settings, self.work_dir / 'result.docx', self.work_dir / 'cache',
            ),
            created_at=time.time(),
        )

    async def _press(self, preset: str, success: bool = True):
        """Нажать кнопку; возвращает настройки, с которыми запустился пайплайн."""
        callback = mock.AsyncMock(data=f'retry:{preset}')
        callback.message.chat.id = CHAT_ID
        with mock.patch.object(
            bot, 'run_pipeline_and_send', mock.AsyncMock(return_value=success),
        ) as run:
            await bot.handle_retry_callback(callback, bot=mock.Mock(), settings=self.settings)
        return run.await_args.kwargs['opts']

    def _restart(self) -> None:
        bot.job_sessions.clear()
        bot.load_sessions(self.settings)

    async def test_swap_applies_to_the_other_recognition(self):
        await self._press('other_approach')
        options = await self._press('swap')
        self.assertEqual((options.transcription_method, options.swap_roles), ('whisper', True))

    async def test_failed_retry_keeps_the_shown_result(self):
        await self._press('other_approach', success=False)
        options = await self._press('swap')
        self.assertEqual(options.transcription_method, 'gigaam')

    async def test_shown_result_survives_restart(self):
        await self._press('other_approach')
        await self._press('swap')
        self._restart()
        options = await self._press('swap')
        self.assertEqual((options.transcription_method, options.swap_roles), ('whisper', False))
        self.assertEqual(options.output_docx, self.work_dir / 'result.docx')

    async def test_sessions_of_the_previous_version_are_loaded(self):
        self.sessions_file.write_text(json.dumps([{
            'chat_id': CHAT_ID,
            'work_dir': str(self.work_dir),
            'audio_path': str(self.audio_path),
            'created_at': time.time(),
        }]), encoding='utf-8')
        self._restart()
        options = bot.job_sessions[CHAT_ID].options
        self.assertEqual((options.transcription_method, options.swap_roles), ('gigaam', False))


@unittest.skipIf(bot is None, 'aiogram is not installed')
class RecordingToDocumentTest(unittest.IsolatedAsyncioTestCase):
    """Путь пользователя целиком; подменены только модели и Telegram."""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.work_dir = Path(temp_dir.name) / 'work'
        self.work_dir.mkdir()
        self.audio_path = self.work_dir / 'input.ogg'
        self.audio_path.touch()
        self.settings = mock.Mock(whisper_model=None, diarization_model=None, max_speakers=None)
        self.sent = []
        self.engines = Engines(speech_regions=[(0.0, 25.0)])
        downloaded = (
            self.work_dir, self.audio_path, self.work_dir / 'result.docx', self.work_dir / 'cache',
        )
        for target, value in (
            ('SESSIONS_FILE', Path(temp_dir.name) / 'sessions.json'),
            ('job_sessions', {}), ('processing_chats', set()), ('active_work_dirs', set()),
            ('pipeline_queue', []), ('consented_users', {CHAT_ID}),
            ('PIPELINE_SEMAPHORE', asyncio.Semaphore(1)), ('record_event', mock.Mock()),
            ('download_audio', mock.AsyncMock(return_value=downloaded)),
        ):
            patcher = mock.patch.object(bot, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.message = mock.AsyncMock(voice=mock.Mock(duration=25, file_size=1000))
        self.message.chat.id = CHAT_ID
        # Файл результата перезаписывается, поэтому запоминаем содержимое в момент отправки.
        self.message.answer_document.side_effect = lambda file: self.sent.append(
            (Path(file.path).name, Path(file.path).read_bytes()),
        )

    async def _press(self, preset: str) -> list:
        self.sent.clear()
        callback = mock.AsyncMock(data=f'retry:{preset}', message=self.message)
        with self.engines.installed():
            await bot.handle_retry_callback(callback, bot=mock.Mock(), settings=self.settings)
        return [name for name, _ in self.sent]

    def _text(self) -> str:
        return self.sent[0][1].decode('utf-8')

    async def test_recording_gives_documents_and_buttons_change_them(self):
        with self.engines.installed():
            await bot.process_and_reply(self.message, bot=mock.Mock(), settings=self.settings)
        self.assertEqual([name for name, _ in self.sent], ['result.txt', 'result.docx'])
        first_text = self._text()
        self.assertEqual(first_text, f'Т: {QUESTION}\nК: {STORY}\n')

        self.assertEqual(await self._press('other_approach'), ['result.txt', 'result.docx'])
        self.assertIn(STORY.lower(), self._text())

        self.assertEqual(await self._press('swap'), ['result.txt', 'result.docx'])
        self.assertTrue(self._text().startswith(f'К: {QUESTION.lower()}'))

        self.assertEqual(await self._press('timed'), ['timed_dialogue.txt'])
        self.assertTrue(self._text().startswith(f'К [00:00]: {QUESTION.lower()}'))

        self.assertEqual(await self._press('raw_text'), ['transcript.txt'])
        self.assertIn(STORY.lower(), self._text())

        await self._press('swap')
        await self._press('other_approach')
        self.assertEqual(self._text(), first_text)


if __name__ == '__main__':
    unittest.main()
