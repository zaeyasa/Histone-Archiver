# 🧬 Histone Archiver

**GPU-Accelerated Compression Engine**

> *Compression is in its genes!*

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![CUDA](https://img.shields.io/badge/CUDA-11.x%2F12.x-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Work%20In%20Progress-orange.svg)](#-work-in-progress)

<p align="center">
  <img src="Histone_Logo.png" alt="Histone Logo" width="200">
</p>

---

## 🧬 The Concept

In molecular biology, **histones** are remarkable proteins that achieve one of nature's most impressive compression feats: packaging approximately **2 meters of DNA** into a cell nucleus just **6 micrometers** wide – a compression ratio of over **300,000:1**!

DNA wraps around histone proteins like thread around a spool, forming structures called **nucleosomes**. These nucleosomes further coil and fold into increasingly compact structures, from loosely-packed **euchromatin** (actively used genes) to tightly-packed **heterochromatin** (stored genes).

**Histone Archiver** draws inspiration from this biological marvel. Just as DNA compacts around histones, your data compacts through our GPU-accelerated compression algorithm – efficiently and at blazing speeds.

---

## ⚡ Features

- 🚀 **GPU-Accelerated** – LZ77 matching using NVIDIA CUDA for parallel processing
- 🧬 **Biology-Inspired Modes** – Euchromatin (fast), Nucleosome (balanced), Heterochromatin (maximum)
- 📁 **File & Folder Support** – Compress individual files or entire directories
- 🖥️ **Modern GUI** – Dark-themed interface with drag-and-drop support
- 💻 **CPU Fallback** – Automatic fallback when GPU is unavailable
- 📦 **Single Archive Format** – `.hst` files contain everything needed for restoration

---

## 🧪 Compression Modes

| Mode | Speed | Ratio | Description |
|------|-------|-------|-------------|
| 🟢 **Euchromatin** | ⚡ Fastest | Good | Like loosely packed DNA – quick access, fast compression |
| 🟡 **Nucleosome** | ⚖️ Balanced | Better | Default mode – optimal balance of speed and compression |
| 🔴 **Heterochromatin** | 🐢 Slower | Best | Like tightly packed DNA – maximum compression |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA support (optional, for GPU acceleration)
- CUDA Toolkit 11.x or 12.x (if using GPU)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/histone-archiver.git
cd histone-archiver

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Running the GUI

```bash
# Windows - double-click or run:
Histone.bat

# Or directly with Python:
python src/gui/main_window.py
```

### Programmatic Usage

```python
from histone import HistoneCompressor, HistoneDecompressor

# Compress a file
compressor = HistoneCompressor(mode="nucleosome", use_gpu=True)
stats = compressor.compress_file("mydata.txt", "mydata.hst")
print(f"Compressed with {stats.compression_ratio:.2f}x ratio")

# Decompress
decompressor = HistoneDecompressor()
decompressor.decompress_file("mydata.hst", "restored.txt")
```

---

## 📊 Performance

Tested with 140.5 MB folder (7 files):

| Mode | Ratio | Time | Speed |
|------|-------|------|-------|
| Euchromatin | 1.58x | 76s | ~1.9 MB/s |
| Nucleosome | 1.62x | 84s | ~1.7 MB/s |
| Heterochromatin | 1.62x | 91s | ~1.5 MB/s |

*GPU: NVIDIA GPU with CUDA 12.x | Results may vary based on data compressibility*

---

## 🛠️ Project Structure

```
histone-archiver/
├── src/
│   ├── core/           # Core compression/decompression logic
│   │   ├── compressor.py
│   │   ├── decompressor.py
│   │   └── format.py   # .hst file format
│   ├── cpu/            # CPU fallback implementations
│   │   ├── lz77.py
│   │   └── encoder.py
│   ├── gpu/            # GPU-accelerated implementations
│   │   ├── matcher.py  # CUDA match finding
│   │   ├── hash_table.py
│   │   └── memory.py   # GPU memory management
│   └── gui/            # Tkinter GUI
│       └── main_window.py
├── Histone.bat         # Windows launcher
├── gpu_test.py         # GPU diagnostics
└── requirements.txt
```

---

## ⚠️ Work In Progress

This project is actively being developed. Here's the current status:

### ✅ Completed
- [x] GPU-accelerated LZ77 match finding
- [x] Three compression modes (Euchromatin, Nucleosome, Heterochromatin)
- [x] File compression and decompression
- [x] Folder compression and decompression
- [x] Modern dark-themed GUI
- [x] Drag-and-drop file selection
- [x] CPU fallback mode

### 🔄 In Progress
- [ ] Performance optimization
- [ ] Better GPU hash chain algorithm
- [ ] Cross-platform testing (Linux, macOS)

### 📋 Planned
- [ ] CLI tool
- [ ] pip installable package
- [ ] Encryption support
- [ ] Multi-file archive browsing
- [ ] Progress bar improvements

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the repository
2. Create a feature branch
3. Submit a pull request

---

## 📝 License

MIT License - see [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>🧬 Compression is in its genes! 🧬</b>
</p>
