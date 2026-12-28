<p align="center">
  <img src="src/main/resources/com/zatikhoji/ui/app-icon.png" alt="Zati Khoji Icon" width="140" />
</p>

<h1 align="center">Zati Khoji (ذاتی کھوجی) — Personal Detective</h1>

<p align="center">
  <strong>Open-source, 100% local, privacy-first multimodal desktop file search</strong><br/>
  Search your documents, emails, images, scanned PDFs, audio, and video by meaning or keywords — completely offline.
</p>

---

## Demo

### 1. Multimodal Semantic Search (Offline)
<p align="center">
  <img src="docs/demo-search.gif" alt="Zati Khoji Multimodal Search Demo" width="840" />
</p>

### 2. Setup Wizard & Live Incremental Indexing
<p align="center">
  <img src="docs/demo-setup-indexing.gif" alt="Zati Khoji Setup and Indexing Demo" width="840" />
</p>

---

## Why Zati Khoji?

Most desktop search tools only match exact filenames or keywords, while cloud AI tools require uploading your personal files to external servers. **Zati Khoji** runs an on-device multimodal embedding model (**Google EmbeddingGemma 2**, Apache 2.0) and **Apache Lucene** completely inside your machine:

- **100% Local & Private:** Your files, index, and queries never leave your computer. No accounts, no telemetry, no cloud APIs.
- **Multimodal Understanding:** Search across **Text, Images, Scanned PDFs, Audio, and Video** using natural language — all mapped into a single unified 512-dimensional vector space.
- **Multilingual & Cross-Lingual Search:** Powered by EmbeddingGemma 2 and a custom multilingual Lucene analyzer (supports English, Urdu, Arabic, Hindi, European, and CJK scripts, including searching in one language to find documents in another).
- **Memory-Friendly Idle Offloading:** Native ONNX encoders are loaded lazily and automatically unloaded when idle (5 minutes for Text, 60 seconds for Vision and Audio) with thread-safe active-inference guards.
- **Fast Incremental Indexing:** Uses `(fileSize, lastModifiedMillis)` fast-path checks and streaming SHA-256 hashing so unchanged files are skipped instantly and deleted files are pruned automatically.

---

## Supported File Formats

| Category | Extensions | Indexing Behavior |
|---|---|---|
| **Documents & E-Books** | `.pdf`, `.docx`, `.doc`, `.odt`, `.rtf`, `.pages`, `.epub` | Page-aware `.pdf` (with bookmark headings + scanned-page vision fallback) & `.docx`, Tika for others |
| **Presentations** | `.pptx`, `.ppt`, `.odp` | Slide-aware `.pptx` (`Slide N`, including tables & speaker notes) |
| **Emails** | `.eml`, `.msg`, `.mbox` | Header-aware (`From`, `To`, `Date`, `Subject`) + per-message `.mbox` splitting |
| **Notes & Web** | `.md`, `.txt`, `.html`, `.htm`, `.xml`, `.log` | Heading-aware `.md`, recursive text splitting (`1200` chars / `180` overlap) |
| **Images** | `.jpg`, `.jpeg`, `.png`, `.gif`, `.tif`, `.tiff`, `.webp`, `.bmp` | Native pixel embeddings via EmbeddingGemma 2 Vision encoder |
| **Audio** | `.wav`, `.mp3`, `.m4a`, `.aac`, `.ogg`, `.flac` | 30-second overlapping timestamped segments (`00:00 – 00:30`) via EmbeddingGemma 2 Audio encoder |
| **Video** | `.mp4`, `.mkv`, `.mov`, `.webm`, `.avi` | Indexes **both** sampled visual keyframes (`(Video)`) and spoken audio tracks (`(Audio)`) |

---

## Key Features

- **Search Modes:** `SEMANTIC` (default), `HYBRID`, and `KEYWORD`.
- **Clean Grouped Results:** Results are grouped per file with a **percentage relevance badge**, match count, expandable inline matches, **Open File**, and **Reveal in Folder**.
- **Date Filtering:** Filter by `Any time`, `Last 24 hours`, `Last 7 days`, `Last 30 days`, or `Last year` across all search modes.
- **Live Per-Folder & Per-File Progress:** Track scanning, indexing, skipped counts, and cancel cleanly at any time.

---

## Tech Stack

- **Java 21** & **Maven** (with included Maven Wrapper `mvnw` / `mvnw.cmd`)
- **JavaFX 21** (`javafx-controls`, `javafx-fxml`)
- **Apache Lucene 10** 
- **ONNX Runtime** & **DJL HuggingFace Tokenizers** (in-process inference for **Google EmbeddingGemma 2**, Matryoshka 512d)
- **Apache PDFBox 3**, **Apache POI 5**, **Apache Tika 3**, **TwelveMonkeys ImageIO** (WebP & TIFF)
- **FFmpeg** (external CLI for non-WAV audio & video decoding; `.wav` decodes natively in pure Java)

---

## System Requirements

### Hardware
| Component | Minimum | Recommended |
|---|---|---|
| **CPU** | 64-bit (x86_64) dual-core CPU *(no GPU required)* | Quad-core CPU (Intel i5 / Ryzen 5 or better) for faster indexing |
| **RAM** | **4 GB** (Text search; idle RAM ~60–80 MB via auto-offloading) | **8 GB+** (Full Multimodal: Text + Vision + Audio) |
| **Disk Space** | **~500 MB** (App + Text model) | **~1 GB+** (App + full Multimodal models ~480 MB + Lucene index) |

### Software
- **OS:** Windows 10 / 11 (64-bit) for the prebuilt release; macOS 12+ and Linux (64-bit) supported when running from source.
- **Java:** **Not required** for the standalone Windows release (bundles an Eclipse Temurin OpenJDK runtime). **JDK 21+** is only needed when building from source.
- **FFmpeg (Optional):** Only needed for compressed audio (`.mp3`, `.m4a`, `.ogg`, `.flac`) and video (`.mp4`, `.mkv`, `.mov`, `.webm`). Documents, PDFs, emails, images, and `.wav` files work without it.
- **Internet:** Only needed once during first-run setup to download the EmbeddingGemma 2 ONNX models; **100% offline** afterward.

---

## Getting Started (From Source)

### Prerequisites
- **JDK 21+** (for packaging/distribution, use an open-source OpenJDK build such as **Eclipse Temurin**)
- **FFmpeg** on `PATH` (optional — required only for `.mp3`/`.m4a`/`.ogg`/`.flac` and video files; `.wav` works without it)
- **EmbeddingGemma 2 ONNX files** (Apache 2.0) — automatically downloaded via the built-in **Setup** wizard on first launch, or placed manually in `~/.zati-khoji/models/embeddinggemma-2/`:
  - Required (Text): `model_q4.onnx` + `model_q4.onnx_data` (or `model_q8.onnx`) and `tokenizer.json`
  - Optional (Images & Video): `vision_encoder_q4.onnx` + `vision_encoder_q4.onnx_data`
  - Optional (Audio & Video speech): `audio_encoder_q4.onnx` + `audio_encoder_q4.onnx_data`
  - Available from [`onnx-community/embeddinggemma-2-ONNX`](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)

### Build & Run Tests
```powershell
# Windows (PowerShell)
.\mvnw.cmd test

# macOS / Linux
./mvnw test
```

### Launch the Desktop App
```powershell
# Windows (PowerShell)
.\mvnw.cmd javafx:run

# macOS / Linux
./mvnw javafx:run
```

### Local Data Storage
All application data is stored locally under `~/.zati-khoji/`:
- `~/.zati-khoji/watched-roots.txt` — watched folders and drives
- `~/.zati-khoji/indexes/embeddinggemma-2-512d/` — persistent Lucene index (isolated by model ID)
- `~/.zati-khoji/models/embeddinggemma-2/` — local ONNX model weights

---

## Development Note

Zati Khoji was designed, directed, and tested on real local files by a backend engineer exploring desktop UI and on-device ONNX inference, with **Google Antigravity** used extensively as an AI implementation partner. Feedback, bug reports, code reviews, and pull requests are very welcome!

---

## License

Zati Khoji is licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for details.

Third-party libraries, models, and runtime notices are documented in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
