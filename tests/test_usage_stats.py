import datetime
import unittest

from psy_protocol.usage_stats import describe_error, format_report

NOW = datetime.datetime(2026, 12, 22, 12, 0, tzinfo=datetime.timezone.utc)


def _event(days_ago: float, ok: bool) -> dict:
    moment = NOW - datetime.timedelta(days=days_ago)
    return {
        'ts': moment.isoformat(timespec='seconds'),
        'event': 'processed',
        'user': 'u1',
        'ok': ok,
        'duration_sec': 60.0,
    }


def _block(report: str, title: str) -> str:
    for block in report.split('\n\n'):
        if block.startswith(f'<b>{title}</b>'):
            return block
    raise AssertionError(f'No block {title!r} in report')


class DescribeErrorTest(unittest.TestCase):
    def test_describe_error_type_and_first_line(self):
        exc = RuntimeError('Could not load libtorchcodec. Likely causes:\n1. ...')
        self.assertEqual(
            describe_error(exc), 'RuntimeError: Could not load libtorchcodec. Likely causes:',
        )

    def test_describe_error_truncates_to_120(self):
        self.assertEqual(len(describe_error(ValueError('x' * 500))), 120)

    def test_describe_error_redacts_paths_and_ids(self):
        exc = FileNotFoundError(
            "No such file: 'transcripts/telegram_temp/123456789_42/audio.ogg' for 123456789",
        )
        text = describe_error(exc)
        self.assertNotIn('123456789', text)
        self.assertEqual(text, "FileNotFoundError: No such file: '<path>' for <id>")

    def test_describe_error_empty_message(self):
        self.assertEqual(describe_error(KeyError()), 'KeyError')


class FormatReportTest(unittest.TestCase):
    def test_all_time_block_hides_errors(self):
        report = format_report([_event(40, ok=True), _event(40, ok=False)], now=NOW)
        block = _block(report, 'Всё время')
        self.assertIn('обработок: 1', block)
        self.assertNotIn('ошибок', block)

    def test_recent_windows_still_show_errors(self):
        report = format_report([_event(1, ok=True), _event(1, ok=False)], now=NOW)
        self.assertIn('(ошибок: 1)', _block(report, '7 дней'))


if __name__ == '__main__':
    unittest.main()
