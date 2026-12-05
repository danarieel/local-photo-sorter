# local-photo-sorter

[English](#english) | [Русский](#русский)

---

## Русский

Локальный инструмент для автоматической сортировки фотографий по категориям с помощью CLIP. Изображения обрабатываются на компьютере пользователя: загрузка фотографий в облачные сервисы не требуется.

Проект предназначен для пакетной организации локальных фотоархивов и поиска точных дубликатов.

### Возможности

- Классификация изображений по восьми категориям: people, docs, memes, screenshots, animals, landscapes, food и other.
- Локальный inference через OpenCLIP и PyTorch.
- Поддержка NVIDIA CUDA и CPU.
- Выбор модели CLIP: ViT-B-32 или ViT-L-14.
- Пакетная обработка изображений с настраиваемым размером batch.
- Копирование файлов в каталоги категорий без изменения оригиналов.
- Повторный поиск необработанных файлов.
- Поиск точных дубликатов по MD5-хешу с подтверждением перед удалением.
- Поддержка JPEG, PNG, WebP, BMP, GIF, HEIC и HEIF.

### Стек

- Python 3.11
- PyTorch
- OpenCLIP
- Pillow, pillow-heif
- tqdm
- CUDA (опционально)

### Требования

- Python 3.11.
- Для GPU-ускорения: совместимая NVIDIA GPU и установленная версия PyTorch с поддержкой CUDA.
- Для CPU-режима видеокарта NVIDIA не требуется.
- Свободное место для модели и кэша весов. При первом запуске OpenCLIP может загрузить выбранные веса.

### Быстрый старт

Клонировать репозиторий:

```bash
git clone https://github.com/danarieel/local-photo-sorter.git
cd local-photo-sorter
```

Установить PyTorch. Для CUDA выберите команду установки, соответствующую вашей версии CUDA, на официальной странице PyTorch. Пример для CUDA 12.1:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Установить зависимости проекта:

```bash
python -m pip install open-clip-torch Pillow pillow-heif tqdm
```

Запустить интерактивное меню:

```bash
python main.py
```

### Параметры запуска

Параметры можно передать при запуске. Если они не указаны, используются ViT-L-14, автоматический выбор устройства и batch size 16.

```bash
python main.py --model ViT-B-32 --device auto --batch-size 16
```

| Параметр | Значения | По умолчанию | Описание |
|---|---|---|---|
| `--model` | `ViT-B-32`, `ViT-L-14` | `ViT-L-14` | Модель классификации |
| `--device` | `auto`, `cpu`, `cuda` | `auto` | Устройство для inference |
| `--batch-size` | целое число больше 0 | `16` | Количество изображений в batch |

`auto` выбирает CUDA, если она доступна, иначе CPU. Если явно указать `--device cuda` без доступной CUDA, программа завершится с ошибкой.

ViT-B-32 обычно требует меньше ресурсов и подходит для более быстрого запуска. ViT-L-14 использует более крупную модель и может давать другое качество классификации, но требует больше вычислительных ресурсов. Фактическая скорость зависит от GPU, размера изображений и batch size.

### Меню

| Пункт | Действие |
|---|---|
| `1` | Классифицировать изображения и скопировать их в каталоги категорий |
| `2` | Найти файлы из исходной папки, отсутствующие в каталоге результата |
| `3` | Найти точные дубликаты и предложить удалить лишние копии |
| `0` | Завершить работу |

### Категории

| Каталог | Содержимое |
|---|---|
| `people` | Люди, портреты и групповые фотографии |
| `docs` | Документы, чеки, удостоверения и изображения с текстом |
| `memes` | Мемы и юмористические изображения |
| `screenshots` | Скриншоты приложений, игр, сайтов и переписок |
| `animals` | Домашние и дикие животные |
| `landscapes` | Природа, пейзажи, горы, море и небо |
| `food` | Еда и напитки |
| `other` | Прочие изображения |

### Принцип работы

1. OpenCLIP кодирует текстовые описания категорий в векторы признаков.
2. Для каждого изображения модель вычисляет вектор признаков.
3. Сходство векторов изображения и категорий сравнивается по cosine similarity.
4. Изображение относится к категории с максимальным значением сходства.
5. Исходный файл копируется в соответствующий каталог результата.

Поиск дубликатов выполняется отдельно: программа вычисляет MD5-хеши файлов и группирует совпадающие значения. Перед удалением требуется явное подтверждение пользователя.

### Структура проекта

```text
local-photo-sorter/
├── main.py
├── README.md
└── LICENSE
```

### Ограничения

- Классификация основана на сходстве изображения с заранее заданными текстовыми описаниями, а не на обученной под конкретный архив модели.
- Ошибочная или неоднозначная классификация возможна; результат следует проверять перед дальнейшей обработкой.
- Поиск дубликатов находит только побайтно идентичные файлы. Изображения с разным разрешением или сжатием не считаются дубликатами.
- Пункт поиска пропущенных файлов сопоставляет файлы по имени без расширения; одинаковые имена в разных исходных каталогах могут приводить к неоднозначности.
- Удаление дубликатов необратимо. Перед подтверждением проверьте список файлов и наличие резервной копии.
- Скорость и потребление памяти зависят от выбранной модели, устройства и размера batch.

### Лицензия

MIT. См. [LICENSE](LICENSE).

---

## English

A local tool for automatically sorting photos into categories with CLIP. Images are processed on the user's machine; uploading photos to cloud services is not required.

The project is intended for batch organization of local photo collections and exact duplicate detection.

### Features

- Image classification into eight categories: people, docs, memes, screenshots, animals, landscapes, food, and other.
- Local inference powered by OpenCLIP and PyTorch.
- NVIDIA CUDA and CPU support.
- Selectable CLIP models: ViT-B-32 and ViT-L-14.
- Batch image processing with a configurable batch size.
- Copies files into category directories without modifying originals.
- Finds files that were not processed during an earlier run.
- Detects exact duplicates by MD5 hash and asks for confirmation before deletion.
- Supports JPEG, PNG, WebP, BMP, GIF, HEIC, and HEIF.

### Stack

- Python 3.11
- PyTorch
- OpenCLIP
- Pillow, pillow-heif
- tqdm
- CUDA (optional)

### Requirements

- Python 3.11.
- For GPU acceleration: a compatible NVIDIA GPU and a CUDA-enabled PyTorch installation.
- NVIDIA hardware is not required for CPU mode.
- Free disk space for model weights and cache. OpenCLIP may download the selected weights on the first run.

### Quick Start

Clone the repository:

```bash
git clone https://github.com/danarieel/local-photo-sorter.git
cd local-photo-sorter
```

Install PyTorch. For CUDA, use the installation command matching your CUDA version from the official PyTorch website. CUDA 12.1 example:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Install project dependencies:

```bash
python -m pip install open-clip-torch Pillow pillow-heif tqdm
```

Start the interactive menu:

```bash
python main.py
```

### Command-line Options

Options can be passed at startup. Defaults are ViT-L-14, automatic device selection, and batch size 16.

```bash
python main.py --model ViT-B-32 --device auto --batch-size 16
```

| Option | Values | Default | Description |
|---|---|---|---|
| `--model` | `ViT-B-32`, `ViT-L-14` | `ViT-L-14` | Classification model |
| `--device` | `auto`, `cpu`, `cuda` | `auto` | Inference device |
| `--batch-size` | integer greater than 0 | `16` | Number of images per batch |

`auto` selects CUDA when available and falls back to CPU otherwise. If `--device cuda` is requested but CUDA is unavailable, the program exits with an error.

ViT-B-32 generally requires fewer resources and is suitable for a faster run. ViT-L-14 is a larger model and may produce different classification quality, but requires more compute resources. Actual performance depends on the GPU, image dimensions, and batch size.

### Menu

| Option | Action |
|---|---|
| `1` | Classify images and copy them into category directories |
| `2` | Find source files missing from the output directory |
| `3` | Find exact duplicates and offer to delete extra copies |
| `0` | Exit |

### Categories

| Directory | Contents |
|---|---|
| `people` | People, portraits, and group photos |
| `docs` | Documents, receipts, IDs, and text images |
| `memes` | Memes and humorous images |
| `screenshots` | App, game, website, and chat screenshots |
| `animals` | Domestic and wild animals |
| `landscapes` | Nature, landscapes, mountains, sea, and sky |
| `food` | Food and drinks |
| `other` | Other images |

### How It Works

1. OpenCLIP encodes category text prompts into feature vectors.
2. The model computes a feature vector for each image.
3. Image and category vectors are compared using cosine similarity.
4. The image is assigned to the category with the highest similarity score.
5. The source file is copied into the corresponding output directory.

Duplicate detection is a separate operation: the program calculates MD5 hashes and groups files with matching hashes. Explicit user confirmation is required before deletion.

### Project Structure

```text
local-photo-sorter/
├── main.py
├── README.md
└── LICENSE
```

### Limitations

- Classification relies on similarity to predefined text prompts, not a model trained specifically for the user's photo collection.
- Ambiguous images may be misclassified; review the output before further use.
- Duplicate detection only finds byte-identical files. Images with different resolutions or compression are not treated as duplicates.
- The missing-file check matches files by filename without extension; identical names in different source directories may cause ambiguity.
- Duplicate deletion is irreversible. Review the file list and ensure a backup exists before confirming.
- Runtime and memory usage depend on the selected model, device, and batch size.

### License

MIT. See [LICENSE](LICENSE).
