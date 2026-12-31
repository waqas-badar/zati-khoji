<p align="center">
  <img src="src/main/resources/com/zatikhoji/ui/app-icon.png" alt="Zati Khoji Icon" width="140" />
</p>

<h1 align="center">Zati Khoji (ذاتی کھوجی) — Personal Detective</h1>

<p align="center">
  <strong>Open-source, 100% local, privacy-first multimodal desktop file search</strong><br/>
  Search your documents, emails, images, scanned PDFs, audio, and video by meaning or keywords — completely offline.
</p>

---

## The Problem

We all have thousands of personal and work files scattered across folders and drives — PDFs, Word documents, presentations, emails, screenshots, photos, voice notes, and recorded videos. When you need something, you usually remember **what it was about**, not what you named the file:

- *"Where is that photo of a bird?"* (saved as `IMG_20260412_1842.jpg`)
- *"Which video had that scene in the mountains?"*
- *"In which voice note or meeting recording did we discuss the quote?"*
- *"Which PDF book or scanned page explained how to scale a website?"*

Traditional desktop search only matches **exact filenames or exact words** — it is blind to images, scanned PDFs, audio, video, and meaning. Cloud AI tools, meanwhile, ask you to **upload your private files to external servers**, require accounts or subscriptions, and stop working offline.

**Zati Khoji** solves this by letting you search all your local files using **plain, everyday language** — **100% on your own computer**, with zero cloud uploads, zero accounts, and zero internet needed after setup.

## What Can You Search?

- **Videos by Scene or Spoken Words:** Describe a visual scene you remember *or* words spoken in a video and jump straight to the matching timestamp (`00:30 – 01:00 (Video)` / `(Audio)`).
- **Audio Recordings by What Was Said:** Search voice notes, lectures, podcasts, and meeting recordings by spoken content and get the exact timestamp.
- **Photos & Scanned PDFs by Visual Content:** Find images and scanned pages by describing what's in them — even with random camera filenames.
- **Documents & Emails by Meaning (Multilingual):** Ask natural-language questions across PDFs, Word, PowerPoint, Markdown, and emails — even searching in Urdu to find English documents.

---

## Demo

### 1. Multimodal Semantic Search (Offline)
<p align="center">
  <img src="docs/zati-khoji-search-demo.gif" alt="Zati Khoji Multimodal Semantic Search Demo" width="840" />
</p>

### 2. Live Directory-Tree Indexing
<p align="center">
  <img src="docs/zati-khoji-indexing.gif" alt="Zati Khoji Live Directory-Tree Indexing Demo" width="840" />
</p>

### 3. First Time Run and Setup
<p align="center">
  <img src="docs/zati-khoji-setup.gif" alt="Zati Khoji Setup and Settings Demo" width="840" />
</p>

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

- **Search Modes & Quick Filters:** `SEMANTIC` (default), `HYBRID`, and `KEYWORD` modes, one-click **File-Type filter chips** (`All`, `Docs`, `Images`, `Audio`, `Video`, `Emails`), **Date filters**, inline clear button, and `Ctrl+K` / `Cmd+K` shortcut.
- **Richer Grouped Result Cards:** Results are grouped per file with color-coded **file-type badges**, **inline image thumbnails**, **highlighted query terms**, percentage relevance badges, expandable inline matches, **Open File**, and **Reveal in Folder**.
- **Directory-Tree Indexing Activity Monitor:** Live expandable folder/file tree with per-file progress bars, page/timestamp detail, status badges (`Indexed`, `Unchanged`, `Oversized`, `Error`), filter chips, drag-and-drop folders, and per-folder re-index (`↻`).
- **4-Chunk Parallel Resumable Model Downloads:** Built-in Setup wizard downloads EmbeddingGemma 2 across 4 parallel connections with live per-chunk progress bars and automatic pause/resume.
- **Settings & Privacy-First Updates:** Configure hardware acceleration (`Auto` with macOS CoreML / CPU fallback), CPU usage profile (`Low`, `Balanced`, `Fast`), search relevance strictness, Office/Image size limits, and optional manual/startup GitHub Release update checks.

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
- **OS:** Prebuilt standalone releases for **Windows 10/11 (x64)**, **macOS 12+ (Apple Silicon)**, and **Linux (x64 `.deb` & `.tar.gz`)** — plus one-step macOS source installer (`scripts/install-mac.sh`).
- **Java:** **Not required** for the prebuilt standalone releases (each bundles an Eclipse Temurin OpenJDK 21 runtime). **JDK 21+** is only needed when building from source.
- **FFmpeg (Optional):** Only needed for compressed audio (`.mp3`, `.m4a`, `.ogg`, `.flac`) and video (`.mp4`, `.mkv`, `.mov`, `.webm`). Documents, PDFs, emails, images, and `.wav` files work without it.
- **Internet:** Only needed once during first-run setup to download the EmbeddingGemma 2 ONNX models; **100% offline** afterward.

---

## Installation (Prebuilt Releases)

Download the latest release for your OS from the **[GitHub Releases](https://github.com/waqas-badar/zati-khoji/releases)** page (no Java installation required):

- **Windows (x64):** Download `Zati-Khoji-*-windows-x64.zip`, extract, and run `Zati-Khoji.exe`.
- **macOS (Apple Silicon):** Download `Zati-Khoji-*-macos-arm64.dmg`, drag `Zati-Khoji.app` to `Applications`, then run once in Terminal to clear the unsigned open-source quarantine flag:
  ```bash
  xattr -cr /Applications/Zati-Khoji.app
  ```
  *(Or build locally with zero Gatekeeper prompt using one command:)*
  ```bash
  curl -fsSL https://raw.githubusercontent.com/waqas-badar/zati-khoji/main/scripts/install-mac.sh | bash
  ```
- **Linux (x64):**
  - Ubuntu / Debian / Mint: `sudo apt install ./Zati-Khoji-*-linux-x64.deb`
  - Any Linux distro (portable): extract `Zati-Khoji-*-linux-x64.tar.gz` and run `./Zati-Khoji/bin/Zati-Khoji`.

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
