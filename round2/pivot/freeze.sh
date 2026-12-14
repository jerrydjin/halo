#!/usr/bin/env bash
# sha256 of every file this pipeline imports or ships. Run from halo-staging.
cd "$(dirname "$0")/../.."; P=round2/pivot
sha256sum $P/pivot_*.py $P/test_*.py $P/pivot_seeds.json $P/modal/*.py $P/modal/*.sh $P/configs/* $P/tok/chat_template.jinja $P/tok/tokenizer.json $P/tok/tokenizer_config.json \
  ladder/build_ladder.py ladder/ladder_score.py ladder/second_pass.py ladder/toy_scaled.py interp/{toy,scorer,iprotocol,loop,tools,solver_r1}.py hcr/protocol.py \
  round2/r2_second_pass.py scripts/regress.py eval/run_eval.py scripts/interp_splits.py
