#!/bin/bash
# usage: run-smoke.sh <addon.node> <label> [gpu] [tests...]
S="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"
ADDON="$1"; LABEL="$2"; GPU="$3"; shift 3
TESTS="$@"
[ -z "$TESTS" ] && TESTS="whisper sensevoice qwenasr qwenalign parakeet htdemucs nec ssembed voxcpm2_zh qwen3tts_base_en qwen3tts_base_zh qwen3tts_design_zh voxcpm2_clone_en paraformer"
OUT="$S/out-$LABEL"
mkdir -p "$OUT"
for t in $TESTS; do
  node "$S/smoke.js" "$ADDON" "$OUT" "$t" "$GPU" > "$OUT/$t.log" 2>&1
  code=$?
  line=$(grep -a '^RESULT ' "$OUT/$t.log" | tail -1)
  if [ -n "$line" ]; then
    echo "$line" >> "$OUT/results.jsonl"
    echo "[$LABEL] $line" | cut -c1-900
  else
    echo "{\"test\":\"$t\",\"ok\":false,\"crash\":true,\"exit\":$code}" >> "$OUT/results.jsonl"
    echo "[$LABEL] $t CRASHED exit=$code :: $(tail -c 600 "$OUT/$t.log" | tr '\n' ' ')"
  fi
done
echo "[$LABEL] done"
