#!/bin/bash
# Copy each finished checkpoint from a job's local disk to a Hugging Face bucket, check it, then free the disk.
#
# Writing a multi-GB model file straight through a bucket mount can fail with no error (the file never appears),
# so the trainer saves to local disk and this loop uploads. A checkpoint counts as finished once the trainer has
# written trainer_state.json, which it writes last; after the upload, the bucket copy's model size is checked
# against the local one and a DONE file is written beside it, which is what an eval should wait for.
#
#   bash ckpt_upload.sh <local output dir> <bucket path, e.g. WhitehatD/halo-runs/checkpoints/grpo-v13b> [--once]

SRC=$1
DST=$2
ONCE=$3

upload() {
    local dir=$1 name dst want got
    name=$(basename "$dir")
    dst="hf://buckets/$DST/$name"
    want=$(stat -c %s "$dir/model.safetensors" 2>/dev/null || echo 0)
    for attempt in 1 2 3; do
        hf buckets sync "$dir" "$dst" >/dev/null 2>&1
        got=$(hf buckets ls "$DST/$name" 2>/dev/null | awk '/model.safetensors$/ {print $1}')
        if [ "$want" != 0 ] && [ "$got" = "$want" ]; then
            date -u +%FT%TZ > "$dir/DONE"
            hf buckets cp "$dir/DONE" "$dst/DONE" >/dev/null 2>&1
            echo "[ckpt_upload] $name uploaded ($got bytes)"
            rm -f "$dir/model.safetensors"
            return 0
        fi
        echo "[ckpt_upload] $name attempt $attempt: bucket has '${got:-nothing}', local $want bytes"
        sleep 30
    done
    echo "[ckpt_upload] $name FAILED to upload"
    touch "$dir/FAILED"
}

while true; do
    for dir in "$SRC"/checkpoint-*; do
        [ -f "$dir/trainer_state.json" ] && [ ! -f "$dir/DONE" ] && [ ! -f "$dir/FAILED" ] && upload "$dir"
    done
    [ "$ONCE" = "--once" ] && break
    sleep 60
done
