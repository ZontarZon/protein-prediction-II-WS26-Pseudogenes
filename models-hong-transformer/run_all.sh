#!/usr/bin/env bash
# Runs every compared configuration; extra arguments are passed to each run.py call.
set -euo pipefail
cd "$(dirname "$0")"
while read -r config; do
    python run.py $config "$@" < /dev/null
done <<'CONFIGS'
--branch length --model logreg
--branch length --model mlp
--branch length --model transformer
--branch comp --model logreg
--branch comp --model mlp
--branch comp --model transformer
--branch comp-len --model logreg
--branch comp-len --model mlp
--branch comp-len --model transformer
--branch meta --model logreg
--branch meta --model mlp
--branch meta --model transformer
--branch meta --model transformer --fuse
--branch plm --model logreg
--branch plm --model mlp
--branch plm --model mlp --fuse
--branch plm --model transformer
--branch plm --model la
--branch plm --model la --fuse
CONFIGS
