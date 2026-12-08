# feather-qwen4

A zero-dependency, pure-C `mmap`-streaming runner for **Qwen4-35B-A3B (`Q4_K_M`, ~37.3 GB)** built to run smoothly on constrained Windows laptops (16 GB RAM + NVMe SSD) with instant startup (`~0.11–0.14 s` load) and up to **`~7.0 tok/s` prefill / `~5.7 tok/s` decode** (`--threads 8`).

---

## Original Model File Note
`feather-qwen4` reads the **original, unmodified** `Qwen4-35B-A3B-Q4_K_M.gguf` file downloaded from Hugging Face (`bartowski/Qwen4-35B-A3B-GGUF`). No weights, headers, or tensors inside the `.gguf` file are modified.

---

## Folder Structure
Everything stays self-contained inside the folder where you place `install.bat`:

```text
local_llm/
├── HF.txt               # (Optional) Your Hugging Face access token
├── install.bat          # One-click local installer
├── run.bat              # Launches feather-qwen4 with .\models\Qwen4-35B-A3B-Q4_K_M.gguf
├── LICENSE              # MIT License
├── .venv/               # Isolated Python 3.12 virtual environment
├── harness/             # Reserved for the upcoming Agent Harness
├── models/
│   └── Qwen4-35B-A3B-Q4_K_M.gguf
└── feather-qwen4/
    ├── qwen4_v2.exe     # Compiled Windows x64 binary (AVX2 + OpenMP)
    ├── qwen4_v2.c       # Main inference engine & CLI
    ├── gguf_mmap.h      # Memory-mapped GGUF v3 parser & tensor loader
    ├── quants_avx2.h    # AVX2-accelerated dequantization & dot-product kernels
    ├── tokenizer.h      # GPT-2/Qwen4 BPE tokenizer loaded from GGUF metadata
    ├── build.bat        # MSVC / clang build script
    └── LICENSE          # MIT License
```

---

## Steps to Install & Run

### 1. Manual Preparation (2 steps)
1. **Create a folder** for your local LLM (for example `D:\local_llm`) and place `install.bat` inside it.
2. **Create `HF.txt`** in that same folder and paste your Hugging Face access token inside it.
   > **Note:** If `HF.txt` is not present, running `install.bat` will still work—it simply downloads from Hugging Face at their slower unauthenticated rate limit.

### 2. Run `install.bat`
Double-click `install.bat`. Wait for it to set up the environment, verify/download the model (~37.3 GB), and pull the `feather-qwen4` runner.

### 3. Run the Model
Double-click **`run.bat`** in the same folder:
* Press **Enter** to use the default prompt and token count, or type your own.
* Or run from a terminal with direct arguments:
  ```bat
  run.bat --prompt "Explain gravity in one sentence." --max-tokens 64 --threads 8
  ```

---

## What the `.bat` Files Handle

### `install.bat`
1. **Python Check & `uv` Fallback:** Checks for Python `3.10+`. If none is found, automatically installs [`uv`](https://docs.astral.sh/uv/) and **Python 3.12** as default.
2. **Isolated `.venv`:** Creates and activates `.venv\` inside the current folder (`%~dp0`) and installs `huggingface_hub` inside `.venv` (keeping your system Python clean).
3. **Smart Model Check:** Checks if `.\models\` exists (creates it if not) and checks if `.\models\Qwen4-35B-A3B-Q4_K_M.gguf` is already present.
   * If **present**, skips Hugging Face login and download.
   * If **missing**, reads `HF.txt` (if present) for `hf auth login` and downloads `Qwen4-35B-A3B-Q4_K_M.gguf` with resumable HTTP (`HF_HUB_DISABLE_XET=1`).
4. **Runner Pull:** Checks if `.\feather-qwen4\qwen4_v2.exe` and `.\run.bat` are already present locally; if not, downloads the repository from GitHub and extracts `feather-qwen4\` and `run.bat` into the same folder.

### `run.bat`
* Works strictly from the folder where it is placed (`%~dp0`).
* Verifies `.\feather-qwen4\qwen4_v2.exe` and `.\models\Qwen4-35B-A3B-Q4_K_M.gguf` exist.
* Launches `qwen4_v2.exe` interactively (when double-clicked) or forwards CLI flags (`--prompt`, `--max-tokens`, etc.) when invoked from a terminal.

---

## What Code Is Inside `feather-qwen4/`

* **`qwen4_v2.c`:** Pure-C inference loop implementing Qwen4-35B-A3B's hybrid architecture (Gated DeltaNet linear-attention layers, sparse/full attention with RoPE, Hyper-Connections `hc_width`, PLE n-gram layer, batched MoE prefill + fused single-region OpenMP decode for 256-expert top-8 routing + shared expert, and CLI argument parsing).
* **`gguf_mmap.h`:** Zero-copy Windows/POSIX memory-mapped (`mmap` / `MapViewOfFile`) GGUF v3 reader that indexes all metadata KVs and 912 tensors directly from disk so Windows pages weights on demand within constrained RAM.
* **`quants_avx2.h`:** Fast CPU math kernels using **AVX2 / FMA** intrinsics, weight-row reuse across batched tokens (`S > 1`), and **OpenMP** multithreading for `Q4_K`, `Q5_0`, `Q6_K`, `Q8_0`, `F16`, and `BF16` matrix-vector products.
* **`tokenizer.h`:** Standalone BPE tokenizer that reads vocabulary, merges, and special tokens directly from the GGUF header (no external `tokenizer.json` required).
* **`build.bat`:** Builds `qwen4_v2.exe` with MSVC (`cl /O2 /arch:AVX2 /openmp`).

---

## License
MIT License — Copyright (c) 2026 Devasish Kumar Bindani. See [LICENSE](LICENSE) and [feather-qwen4/LICENSE](feather-qwen4/LICENSE).
