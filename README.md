# local-photo-sorter

[EN](#english) | [RU](#russian)

<a id="english"></a>

A local-first CLI that classifies images with OpenCLIP and copies them into category folders. Original files are never moved by sorting. Sorting is a dry-run unless `--apply` is supplied.

## Features

- Local CLIP inference with ViT-L/14 by default and optional ViT-B/32.
- CPU and NVIDIA CUDA device selection.
- Eight prompt-based categories.
- Resumable sorting backed by an append-only JSONL manifest.
- Collision-safe destination naming and no-overwrite copies.
- Streaming SHA-256 duplicate detection with deterministic keeper selection.
- Error details written to `sorter_errors.log`.
- Lazy PyTorch/OpenCLIP imports so tests and the CI job do not install the GPU stack.

## Requirements and installation

Python 3.11 is supported by the pinned dependency set.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The default `torch==2.5.1` and `torchvision==0.20.1` pins match the CUDA 12.1 PyTorch wheel pair. For CUDA 12.1, install the matching PyTorch wheels using:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining runtime requirements without replacing that PyTorch build:

```bash
python -m pip install Pillow==13.0.0 pillow-heif==1.9.0 open-clip-torch==3.3.0
```

OpenCLIP may download model weights on first inference. The application does not send local image bytes to a remote inference service. Do not commit model weights or personal photos.

## CLI

Without arguments, `python main.py` opens the interactive menu. The explicit subcommands are:

### Sort

```bash
python main.py sort --input "./photos" --output "./sorted" --dry-run
python main.py sort --input "./photos" --output "./sorted" --apply
```

Dry-run is the default. `--apply` performs copies and appends completed or failed records to the manifest. The model defaults to `ViT-L-14`; use `--model ViT-B-32` or `--device cpu|cuda|auto` to override.

### Resume / Find missing

```bash
python main.py resume --input "./photos" --output "./sorted" --apply
```

`resume` and the interactive menu's “Find missing” action use `<output>/.sorter_manifest.jsonl`. A source is skipped only when the latest manifest record has status `ok`, the absolute source path and its size/`mtime_ns` still match, and the recorded destination exists. Failed records and files without a valid successful record are retried.

The manifest is JSONL and is flushed after each classification batch. A damaged final line is ignored during reading so an interrupted run can resume. Older output folders without a manifest are checked after classification: a destination with the same filename, size, and `mtime_ns` is adopted into the manifest without copying again.

If two different source files map to the same category and filename, the sorter uses a short SHA-256 content suffix (and a source-path suffix for a further collision). Existing files are never overwritten. The output directory must be separate from the input directory in both directions; it is also excluded from scanning.

### Dedupe

```bash
python main.py dedupe --output "./sorted" --dry-run
python main.py dedupe --output "./sorted" --apply
```

Dry-run is the default and does not change the filesystem. It prints duplicate groups, the keeper, and potential space savings. Actual deletion requires `--apply` and then an interactive exact `yes` confirmation. Deletion is permanent; inspect every listed path and keep an independent backup. The keeper is chosen by oldest `mtime_ns`, then shortest path, then lexical path. Zero-byte files are excluded. SHA-256 is streamed in 1 MiB chunks; it is selected over MD5 to avoid relying on a collision-weakened digest for file identity.

A warning is printed when the dedupe target is the input directory or does not resemble a category output tree / contains files directly at its root. Dedupe should normally target the sorter output, not original photo archives.

## Manifest and errors

- Manifest: `<output>/.sorter_manifest.jsonl`
- Error log: `<output>/sorter_errors.log`
- Manifest fields: absolute `src`, `size`, `mtime_ns`, `category`, `dest`, `status` (`ok` or `failed`), and `error`.
- Failed files are logged with their path and cause; the CLI prints failed counts and the log path.
- Sorting copies files with metadata preservation. It never removes originals.
- CUDA out-of-memory errors trigger cache cleanup and recursive batch-size reduction. A file still failing at batch size one is recorded as failed.

## Tests

The test suite uses synthetic images and temporary directories. It does not load CLIP, use a GPU, access personal photo folders, or make network requests.

```bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest
```

CI runs Ruff and pytest on Python 3.11. The development requirements intentionally exclude PyTorch and OpenCLIP.

## Limitations and owner checklist

Real CLIP inference on the owner's GPU is not part of CI. Before using the tool on a valuable archive:

1. Run `sort --apply` against a disposable sample of approximately 20 images in different supported formats, including HEIC.
2. Run the same sort command again and confirm that it creates zero additional copies.
3. Run `dedupe --dry-run` and inspect the keeper/removal groups before considering any confirmed deletion.
4. Keep a separate backup before using `dedupe --apply`.

Classification is prompt-based and may be incorrect. Exact duplicate detection finds byte-identical files only. HEIC support depends on the platform codec wheel. Filesystem semantics, permissions, and free space can affect copy operations.

## License

MIT. See [LICENSE](LICENSE).

---

---

<a id="russian"></a>

Локальная CLI-утилита, которая классифицирует изображения с помощью OpenCLIP и копирует их в папки категорий. При сортировке оригиналы не перемещаются. По умолчанию включён dry-run; копирование выполняется только с флагом `--apply`.

## Возможности

- Локальный CLIP inference: по умолчанию ViT-L/14, опционально ViT-B/32.
- Выбор CPU или NVIDIA CUDA.
- Восемь категорий на основе текстовых prompt.
- Возобновляемая сортировка с append-only JSONL-манифестом.
- Безопасные имена файлов при совпадениях и копирование без перезаписи.
- Поиск дубликатов потоковым SHA-256 с детерминированным выбором оригинала.
- Подробности ошибок записываются в `sorter_errors.log`.
- PyTorch/OpenCLIP импортируются лениво: тесты и CI не требуют GPU-стека.

## Требования и установка

Поддерживается Python 3.11.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Пины `torch==2.5.1` и `torchvision==0.20.1` соответствуют паре PyTorch wheels для CUDA 12.1. Для CUDA 12.1 установите подходящие wheels:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Затем установите остальные runtime-зависимости, не заменяя CUDA-сборку PyTorch:

```bash
python -m pip install Pillow==13.0.0 pillow-heif==1.9.0 open-clip-torch==3.3.0
```

При первом inference OpenCLIP может скачать веса модели. Приложение не отправляет изображения во внешний inference-сервис. Не коммитьте веса моделей и личные фотографии.

## CLI

Без аргументов `python main.py` открывает интерактивное меню. Доступны явные подкоманды.

### Сортировка

```bash
python main.py sort --input "./photos" --output "./sorted" --dry-run
python main.py sort --input "./photos" --output "./sorted" --apply
```

По умолчанию выполняется dry-run. Флаг `--apply` включает копирование и добавляет успешные или неуспешные записи в манифест. По умолчанию используется `ViT-L-14`; модель и устройство можно переопределить через `--model ViT-B-32` и `--device cpu|cuda|auto`.

### Возобновление и поиск пропусков

```bash
python main.py resume --input "./photos" --output "./sorted" --apply
```

Команда `resume` и действие “Find missing” в интерактивном меню используют файл `<output>/.sorter_manifest.jsonl`. Источник пропускается только если последняя запись имеет статус `ok`, абсолютный путь и размер/`mtime_ns` совпадают, а целевой файл существует. Неуспешные записи и файлы без корректной успешной записи обрабатываются повторно.

Манифест JSONL сбрасывается на диск после каждой группы классификации. Повреждённая последняя строка игнорируется при чтении, чтобы прерванный запуск можно было продолжить. Старые выходные каталоги без манифеста проверяются после классификации: существующий файл с тем же именем, размером и `mtime_ns` добавляется в манифест без повторного копирования.

Если разные исходники получают одинаковые категорию и имя, добавляется короткий SHA-256 суффикс, а при следующем конфликте — суффикс пути. Существующие файлы не перезаписываются. Выходной каталог должен быть отделён от входного в обе стороны; он также исключается из сканирования.

### Поиск дубликатов

```bash
python main.py dedupe --output "./sorted" --dry-run
python main.py dedupe --output "./sorted" --apply
```

По умолчанию используется dry-run: файловая система не меняется. Утилита показывает группы дубликатов, выбранный файл для сохранения и потенциально освобождаемое место. Удаление требует `--apply` и отдельного интерактивного подтверждения точной строкой `yes`. Удаление необратимо: проверяйте каждый путь и храните независимую резервную копию.

Файл для сохранения выбирается по самому старому `mtime_ns`, затем по кратчайшему пути и лексикографическому порядку. Пустые файлы исключаются. SHA-256 вычисляется потоково блоками по 1 МиБ. Предупреждение выводится, если целью дедупликации выбран входной каталог или путь не похож на дерево категорий.

## Манифест и ошибки

- Манифест: `<output>/.sorter_manifest.jsonl`.
- Лог ошибок: `<output>/sorter_errors.log`.
- Поля манифеста: абсолютный `src`, `size`, `mtime_ns`, `category`, `dest`, `status` (`ok` или `failed`) и `error`.
- Ошибки сохраняются вместе с путём и причиной; CLI выводит количество неудачных файлов и путь к логу.
- Сортировка копирует файлы с сохранением метаданных и никогда не удаляет оригиналы.
- При CUDA out-of-memory очищается cache и рекурсивно уменьшается размер batch. Если файл не удаётся обработать даже при batch size 1, он отмечается как failed.

## Тестирование

Тесты используют синтетические изображения и временные каталоги. Они не загружают CLIP, не используют GPU, не обращаются к личным фотоархивам и не выполняют сетевые запросы.

```bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest
```

CI запускает Ruff и pytest на Python 3.11. В dev-зависимости намеренно не входят PyTorch и OpenCLIP.

## Ограничения и ручная проверка

Реальный CLIP inference на GPU владельца не входит в CI. Перед обработкой ценного архива:

1. Запустите `sort --apply` на отдельной тестовой папке примерно с 20 изображениями разных поддерживаемых форматов, включая HEIC.
2. Повторите ту же сортировку и убедитесь, что новые копии не создаются.
3. Запустите `dedupe --dry-run` и проверьте группы и выбранные файлы до любого подтверждённого удаления.
4. Сделайте отдельную резервную копию до использования `dedupe --apply`.

Классификация основана на prompt и может ошибаться. Поиск точных дубликатов обнаруживает только побайтно одинаковые файлы. Поддержка HEIC зависит от codec wheel платформы. На копирование влияют права, свободное место и особенности файловой системы.

## Лицензия

MIT. См. [LICENSE](LICENSE).
