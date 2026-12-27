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
export PATH=$HOME/.local/bin:$PATH
command -v uv > /dev/null || { echo "needs uv (https://astral.sh/uv)"; exit 1; }
[ -x "$VENV/bin/python" ] || uv venv -q -p 3.8 "$VENV"
export VIRTUAL_ENV=$VENV UV_INDEX_STRATEGY=unsafe-best-match; PIP="uv pip"
$PIP install -q -r "$WS/requirements.txt" "torch==1.11.0" "werkzeug<3" "typing-extensions<4.6" --extra-index-url https://download.pytorch.org/whl/cpu
$PIP install -q faiss-cpu \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.3.0/en_core_web_sm-3.3.0-py3-none-any.whl" \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.3.0/en_core_web_lg-3.3.0-py3-none-any.whl"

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
# WebShop's Google Drive links (its setup.sh) answered 404 on 27 Dec 2026; if gdown fails, fetch the same
# files from a Hugging Face mirror (four mirrors agree on these sha256) and check them
HF=https://huggingface.co/datasets/HongbangYuan/webshop/resolve/main
fetch() {  # name drive_id sha256 (or - : no hash published, size checked instead)
    [ -s "$1" ] && return 0
    "$VENV/bin/gdown" "https://drive.google.com/uc?id=$2" -O "$1" || rm -f "$1"
    [ -s "$1" ] || { curl -fL --retry 5 -C - -o "$1.part" "$HF/$1" && mv "$1.part" "$1"; }
    if [ "$3" != - ]; then echo "$3  $1" | sha256sum -c -
    else [ "$(stat -c %s "$1")" = "$4" ] || { echo "$1: unexpected size"; exit 1; }; fi
}
( cd "$WS/data"
  fetch items_shuffle.json 1A2whVgOO0euk5O13n2iYDM0bQRkkRduB 2ef591d65df3af89e972ab72468eb82cbf124d876552d9f3678667edd620a6c8
  fetch items_ins_v2.json 1s2j6NgHljiZzQNL3veZaAiyW_qDEgBNi 1d36af476bdb8f82a5da62bd8acdabe54cd8de2fa84010d37da5c4890feb447e
  fetch items_human_ins.json 14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O - 5137548 )

# WebShop's converter and server json.load all 1.18M products (well over 11 GB of RAM). Stream them
# instead: search documents from a stream, full index, then (below) a subset holding every product
# the demo searches can show, which the server loads (scripts/webshop_subset.py, docs/WEBSHOP.md)
$PIP install -q ijson
[ -s "$WS/search_engine/resources/documents.jsonl" ] || "$VENV/bin/python" scripts/webshop_subset.py docs --ws "$WS"
( cd "$WS/search_engine"
  [ -d indexes ] && [ -n "$(ls indexes)" ] || "$VENV/bin/python" -m pyserini.index.lucene \
      --collection JsonCollection --input resources --index indexes \
      --generator DefaultLuceneDocumentGenerator --threads 4 --storePositions --storeDocvectors --storeRaw )

# rows + index for the env (same as the cloud build), then the branched states
WSD=$HOME/webshop_data; mkdir -p "$WSD" data/raw data/eval outputs
[ -s "$WSD/il_trajs_finalized_images.jsonl" ] || unzip -o -q "$WS/baseline_models/data/il_trajs_finalized_images.zip" -d "$WSD"
[ -s data/raw/webshop_index.json ] || "$VENV/bin/python" -m wm.webshop_import \
    --trajs "$WSD/il_trajs_finalized_images.jsonl" --goals "$WS/baseline_models/data/human_goals.json" --out-dir data/raw
[ -s "$WS/data/items_subset.json" ] || "$VENV/bin/python" scripts/webshop_subset.py subset --ws "$WS" \
    --rows data/raw/webshop_train.jsonl data/raw/webshop_heldout.jsonl
# point the server at the subset (products) and the full attribute file
sed -i -e "s#^DEFAULT_FILE_PATH = .*#DEFAULT_FILE_PATH = join(BASE_DIR, '../data/items_subset.json')#" \
       -e "s#^DEFAULT_ATTR_PATH = .*#DEFAULT_ATTR_PATH = join(BASE_DIR, '../data/items_ins_v2.json')#" \
    "$WS/web_agent_site/utils.py"
grep -n "^DEFAULT_FILE_PATH\|^DEFAULT_ATTR_PATH" "$WS/web_agent_site/utils.py"
export WEBSHOP_ROOT=$WS WEBSHOP_INDEX=$REPO/data/raw/webshop_index.json PYTHONPATH=$REPO
# first: does replaying a demo reproduce its pages? (prints the share of identical pages)
"$VENV/bin/python" scripts/webshop_replay_check.py --rows data/raw/webshop_heldout.jsonl --limit 20
"$VENV/bin/python" -m wm.branch_states --env webshop --data data/raw/webshop_heldout.jsonl \
    --out data/eval/webshop_branched_states.jsonl --k 5 --seed 0 --max-per-type 1
echo "webshop setup done"
