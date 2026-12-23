import functools
import logging
from typing import Callable, Dict, List, Tuple

from onnx_asr import load_model as load_onnx_model
from onnxruntime import SessionOptions

from .audio_preprocess import load_audio
from .config import GIGAAM_QUANTIZATION, GIGAAM_THREADS

# Модель падает на фрагментах короче одного окна признаков (20 мс), речи в таких всё равно нет.
MIN_REGION_SECONDS = 0.1


@functools.lru_cache(maxsize=1)
def load_model(model_name: str):
    logging.info('Loading GigaAM model: %s', model_name)
    session_options = SessionOptions()
    session_options.intra_op_num_threads = GIGAAM_THREADS
    model = load_onnx_model(
        model_name,
        quantization=GIGAAM_QUANTIZATION,
        sess_options=session_options,
        providers=['CPUExecutionProvider'],
    )
    return model.with_timestamps()


def transcribe_regions(
    audio_path: str,
    regions: List[Tuple[float, float]],
    model_name: str,
    progress_callback: Callable[[float], None],
) -> Dict:
    """Распознать участки речи. Формат результата совпадает с форматом Whisper."""
    regions = [(start, end) for start, end in regions if end - start >= MIN_REGION_SECONDS]
    if not regions:
        logging.warning('GigaAM: no speech regions to transcribe')
        return {'text': '', 'segments': []}

    waveform, sample_rate = load_audio(audio_path)
    model = load_model(model_name)
    total_seconds = sum(end - start for start, end in regions)
    done_seconds = 0.0
    segments = []
    for start, end in regions:
        samples = waveform[0, round(start * sample_rate):round(end * sample_rate)]
        recognized = model.recognize(samples, sample_rate=sample_rate)
        if recognized.text.strip():
            segments.append({
                'start': start,
                'end': end,
                'text': recognized.text.strip(),
                'words': _join_tokens(recognized, offset=start),
            })
        done_seconds += end - start
        progress_callback(100.0 * done_seconds / total_seconds)

    return {'text': ' '.join(segment['text'] for segment in segments), 'segments': segments}


def _join_tokens(recognized, offset: float) -> List[Dict]:
    """Собрать слова из токенов: новое слово начинается с токена с пробелом впереди."""
    words: List[Dict] = []
    for token, start, end in zip(
        recognized.tokens, recognized.timestamps, recognized.end_timestamps,
    ):
        if token.startswith(' ') or not words:
            words.append({'word': f' {token.strip()}', 'start': offset + start})
        else:
            words[-1]['word'] = f"{words[-1]['word']}{token}"
        words[-1]['end'] = offset + end
    return [word for word in words if word['word'].strip()]
