# Qwen4 INT6 conversion on Randy

Use a separate candidate directory. The input is NoKeep Unbound v1.1 BF16 at `184bef25ada4bf9e4b7f5a017ae7f267ab61e20f`. Verify the Hugging Face file digests and record that commit in `GAMPO_SOURCE_REVISION` in the source directory. The reference for tensor names, shapes and on-disk types is the stock QEngine INT6-DenseINT8 release at `0259c90a`. QEngine's source revision is `3fe0a6b01cb8662591abeae2ae8373c5851ca6fe`.

The calibration runs the Transformers Qwen4 text layers on CPU with FP32 arithmetic and source BF16 weights. Each layer pools the routed experts' actual inputs and post-SiLU activations. GPTQ uses a separate 128-column Hessian block for each input group and projection, with 1% diagonal damping. The 256 experts share these layer-level statistics. The output stores the low four bits, high two bits and FP16 group scales in separate tensors. This is a small local calibration recipe. The stock author's calibration corpus and full build tool were unavailable.

Set `SRC`, `OUT`, `CAL`, `STOCK` and `QE` to the source weights, empty candidate directory, calibration directory, reference checkpoint and pinned QEngine checkout. Use a Python environment with PyTorch, Transformers' `qwen4_exp` implementation, safetensors, tokenizers and NumPy. Run the following from the repo root on an x86-64 CPU with AVX2 and F16C.

```bash
mkdir -p "$OUT" "$CAL"
g++ -std=c++17 -O3 -ffp-contract=off -mavx2 -mf16c -fopenmp -fPIC -shared \
    scripts/qengine/int6.cpp -o "$CAL/int6.so"

python scripts/qengine/calibrate.py "$SRC" "$CAL" README.md docs/PHASE-5.md \
    strata_kernels/qwen4_training.py "$SRC/README.md" "$SRC/config.json" \
    "$(python -c 'import json.decoder; print(json.decoder.__file__)')"
OMP_NUM_THREADS=12 python scripts/qengine/export_int6.py "$SRC" "$CAL" "$OUT" "$CAL/int6.so"

python "$QE/tools/convert_ngram_int8.py" --model "$SRC" --out "$OUT/ngram.partial" --workers 4
python "$QE/tools/convert_ngram_int8.py" --model "$SRC" --out "$OUT/ngram.partial" --workers 4 --verify 64
mv "$OUT/ngram.partial" "$OUT/ngram_int8.safetensors"
python scripts/qengine/assemble.py dense "$SRC" "$STOCK" "$OUT" "$QE"
python scripts/qengine/assemble.py mtp "$SRC" "$STOCK" "$OUT" "$QE"
python scripts/qengine/assemble.py verify "$SRC" "$STOCK" "$OUT" "$QE"
python scripts/qengine/check_logits.py "$SRC" "$OUT" "$CAL/heldout-logits.json"
```

The dense step compares every saved tensor with the BF16 source. The expert step independently reproduces the quantization and reopens each layer to compare the serialized levels for sampled rows. The index check compares every tensor's name, shape and dtype to the stock format, including the INT6 high-bit planes. The held-out test compares INT6 and BF16 next-token predictions on six separate passages. Its thresholds are at most 0.15 nat mean KL and 0.15 nat mean increase in next-token loss. The CPU comparison isolates routed weight error. The live tests exercise QEngine's GPU execution and the production router.

## Live verification

Run the retrieval test against the production model name after confirming the mounted checkpoint and context size. It places a random passphrase one-third of the way through the input, counts content tokens with the candidate tokenizer, and records the server's input count, output count, timings, finish reason and retrieval result. The 1,048,192 target leaves room for the chat template and answer inside the 1,048,576-token window.

```bash
python scripts/qengine/check_context.py "$OUT/tokenizer.json" "$API_BASE" "$MODEL" 4096 short.json
python scripts/qengine/check_context.py "$OUT/tokenizer.json" "$API_BASE" "$MODEL" 1048192 million.json
```

Run the Hermes probe with the installed Hermes Python environment and a dedicated test profile. It verifies that the assistant called `read_file`, the tool returned the fresh dispatch code, and the final reply exactly matched it.

```bash
HERMES_HOME="$TEST_PROFILE" PYTHONPATH="$HERMES_CHECKOUT" "$HERMES_PYTHON" \
    scripts/qengine/check_hermes.py "$API_BASE" "$MODEL" hermes.json
```
