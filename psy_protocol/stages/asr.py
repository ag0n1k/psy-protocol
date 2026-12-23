import logging
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from ..config import WHISPER_DECODING_OPTIONS
from ..gigaam_transcribe import transcribe_regions
from ..io_utils import load_json, save_json, save_text
from ..models import AsrResult, AsrSegment, AsrWord
from ..text_outputs import save_sentences_txt
from ..whisper_transcribe import extract_words, transcribe_audio


def _describe_settings(opts, speech_regions: List[Tuple[float, float]]) -> Dict:
    """Всё, от чего зависит распознанный текст: при любом отличии кэш недействителен."""
    if opts.transcription_method == 'gigaam':
        return {
            'model': opts.gigaam_model,
            'speech_regions': [list(region) for region in speech_regions],
        }
    return {
        'model': opts.whisper_model,
        'word_timestamps': opts.word_timestamps,
        'decoding_options': WHISPER_DECODING_OPTIONS,
    }


def _transcribe(
    audio_path: Path,
    opts,
    speech_regions: List[Tuple[float, float]],
    progress_callback: Callable[[float], None],
) -> Dict:
    if opts.transcription_method == 'gigaam':
        return transcribe_regions(
            str(audio_path),
            speech_regions,
            opts.gigaam_model,
            progress_callback=progress_callback,
        )
    return transcribe_audio(
        str(audio_path),
        opts.whisper_model,
        word_timestamps=opts.word_timestamps,
        progress_callback=progress_callback,
    )


def run_asr(
    audio_path: Path,
    opts,
    cache_dir: Path,
    emit: Callable,
    speech_regions: List[Tuple[float, float]],
) -> AsrResult:
    """
    Stage 2: ASR transcription with caching. Returns AsrResult.

    У каждого движка свой кэш, поэтому переключение между результатами мгновенное.
    transcript.txt, sentences.txt и asr_result.json описывают последний прогон.
    """
    method = opts.transcription_method
    transcript_path = cache_dir / f'transcript_{method}.json'
    settings_path = cache_dir / f'transcript_{method}_meta.json'
    settings = _describe_settings(opts, speech_regions)

    cache_valid = (
        not opts.force_whisper
        and transcript_path.exists()
        and settings_path.exists()
        and load_json(settings_path) == settings
    )
    if cache_valid:
        logging.info('Transcription: loading from cache %s', transcript_path)
        transcript = load_json(transcript_path)
    else:
        logging.info('Transcription: starting, method=%s', method)
        transcript = _transcribe(
            audio_path,
            opts,
            speech_regions,
            progress_callback=lambda percent: emit(
                'whisper', 55.0 + 0.4 * percent, f'Transcription {int(percent)}%',
            ),
        )
        save_json(transcript_path, transcript)
        save_json(settings_path, settings)
        logging.info('Transcription: cache saved %s', transcript_path)
    emit('whisper', 95.0, 'Transcription ready')

    result = AsrResult(
        text=transcript.get('text', ''),
        segments=[
            AsrSegment(
                start=float(segment.get('start', 0.0)),
                end=float(segment.get('end', 0.0)),
                text=segment.get('text', '').strip(),
            )
            for segment in transcript.get('segments', [])
        ],
        words=[
            AsrWord(start=word['start'], end=word['end'], word=word['word'])
            for word in extract_words(transcript, prob_threshold=opts.word_prob_threshold)
        ],
        method=method,
        model=settings['model'],
    )
    save_text(cache_dir / 'transcript.txt', result.text)
    save_sentences_txt(cache_dir / 'sentences.txt', transcript.get('segments', []))
    save_json(cache_dir / 'asr_result.json', result.to_dict())
    logging.info('ASR result: %d segments, %d words', len(result.segments), len(result.words))
    return result
