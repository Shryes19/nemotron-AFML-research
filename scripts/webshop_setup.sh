#!/usr/bin/env bash
# WebShop server for branched states (docs/WEBSHOP.md), CPU only, on the GPU box. Follows WebShop's
# own setup.sh with the full product set ("-d all"), but builds only the full search index, and
# installs into its own Python 3.8 venv with a user-space Java 11 (no conda, no sudo).
# Then builds the branched states. Long (product download ~ several GB, indexing ~1 h). Resumable.
#
#   nohup bash scripts/webshop_setup.sh > outputs/webshop_setup.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
WS=${WEBSHOP_ROOT:-$HOME/WebShop}
VENV=${WS_VENV:-$HOME/ws-venv}
JDK=${WS_JDK:-$HOME/jdk11}

[ -d "$WS/.git" ] || git clone https://github.com/princeton-nlp/WebShop "$WS"
command -v uv > /dev/null || { echo "needs uv (https://astral.sh/uv)"; exit 1; }
[ -x "$VENV/bin/python" ] || uv venv -q -p 3.8 "$VENV"
PIP="uv pip --python $VENV/bin/python"
$PIP install -q -r "$WS/requirements.txt" "torch==1.11.0" --extra-index-url https://download.pytorch.org/whl/cpu
$PIP install -q faiss-cpu "https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.3.0/en_core_web_lg-3.3.0-py3-none-any.whl"

if ! java -version 2>&1 | grep -q '"11\.'; then
    if [ ! -x "$JDK/bin/java" ]; then
        mkdir -p "$JDK"
        curl -sSL "https://api.adoptium.net/v3/binary/latest/11/ga/linux/x64/jdk/hotspot/normal/eclipse" \
            | tar -xz -C "$JDK" --strip-components=1
    fi
    export JAVA_HOME=$JDK PATH=$JDK/bin:$PATH
fi
java -version

mkdir -p "$WS/data"
( cd "$WS/data"
  [ -s items_shuffle.json ] || "$VENV/bin/gdown" "https://drive.google.com/uc?id=1A2whVgOO0euk5O13n2iYDM0bQRkkRduB"
  [ -s items_ins_v2.json ] || "$VENV/bin/gdown" "https://drive.google.com/uc?id=1s2j6NgHljiZzQNL3veZaAiyW_qDEgBNi"
  [ -s items_human_ins.json ] || "$VENV/bin/gdown" "https://drive.google.com/uc?id=14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O" )

( cd "$WS/search_engine"
  mkdir -p resources resources_100 resources_1k resources_100k indexes
  [ -s resources/documents.jsonl ] || "$VENV/bin/python" convert_product_file_format.py
  [ -d indexes ] && [ -n "$(ls indexes)" ] || "$VENV/bin/python" -m pyserini.index.lucene \
      --collection JsonCollection --input resources --index indexes \
      --generator DefaultLuceneDocumentGenerator --threads 4 --storePositions --storeDocvectors --storeRaw )

# rows + index for the env (same as the cloud build), then the branched states
WSD=$HOME/webshop_data; mkdir -p "$WSD" data/raw data/eval outputs
[ -s "$WSD/il_trajs_finalized_images.jsonl" ] || unzip -o -q "$WS/baseline_models/data/il_trajs_finalized_images.zip" -d "$WSD"
[ -s data/raw/webshop_index.json ] || "$VENV/bin/python" -m wm.webshop_import \
    --trajs "$WSD/il_trajs_finalized_images.jsonl" --goals "$WS/baseline_models/data/human_goals.json" --out-dir data/raw
export WEBSHOP_ROOT=$WS WEBSHOP_INDEX=$REPO/data/raw/webshop_index.json PYTHONPATH=$REPO
# first: does replaying a demo reproduce its pages? (prints the share of identical pages)
"$VENV/bin/python" scripts/webshop_replay_check.py --rows data/raw/webshop_heldout.jsonl --limit 20
"$VENV/bin/python" -m wm.branch_states --env webshop --data data/raw/webshop_heldout.jsonl \
    --out data/eval/webshop_branched_states.jsonl --k 5 --seed 0 --max-per-type 1
echo "webshop setup done"
