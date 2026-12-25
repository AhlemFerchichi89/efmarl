#!/usr/bin/env bash
# Full experimental pipeline of the revised manuscript.
# Budget: 10 learned methods x 3 configurations x 5 seeds x 1000 episodes (+ ablation / sensitivity).
# Run stages separately on a GPU server; every stage is resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS="0 1 2 3 4"
BASINS="rur periyar cumberland"
METHODS="maddpg llm_ne marlin marlin_orig bf ddef fzf ours"

# 0. data (see data_prep/README.md) must exist in data/processed/

# 1. LLM interpretations, cached once and reused by every run
python scripts/precompute_llm.py --episodes 300
python scripts/calibrate_hedges.py                      # leave-one-basin-out zeta tables

# 2. main comparison (Tables 2-3, Fig. 7)
for m in $METHODS; do for b in $BASINS; do for s in $SEEDS; do
  python scripts/train.py --method $m --basin $b --seed $s --tag main
done; done; done
python scripts/evaluate.py --methods $METHODS rco mpc --tag main
python scripts/make_tables.py --tag main
python scripts/fusion_quality.py --tag main --variants bf ddef full          # Table 4

# 3. ablation with flood-control metrics (Reviewer 5 C4, Reviewer 1 C4, Reviewer 3)
declare -A AB=(
  [no_text]="evidence.use_text=false"
  [dempster]="evidence.within_rule=dempster"
  [yager]="evidence.within_rule=yager"
  [no_inter]="evidence.between_rule=none"
  [pcr5_between]="evidence.between_rule=pcr5"
  [fixed_rel]="reliability.fixed=true"
  [realised_ref]="reliability.reference=realised"
  [no_info]="decision.info_action=false"
  [hold_only]="decision.request_gives_evidence=false"
  [no_cred]="decision.credibility=false"
  [rho0]="decision.rho=0.0"
)
for v in "${!AB[@]}"; do for b in $BASINS; do for s in $SEEDS; do
  python scripts/train.py --method ours --basin $b --seed $s --tag abl_$v --set ${AB[$v]}
done; done
  python scripts/evaluate.py --methods ours --tag abl_$v --set ${AB[$v]}
done
python scripts/make_ablation_table.py --variants no_text dempster yager no_inter pcr5_between fixed_rel no_info no_cred rho0   # Table 8
python scripts/fusion_quality.py --tag ablation --variants full no_text dempster yager no_inter pcr5_between \
       fixed_rel realised_ref order_FT_G order_GT_F order_dynamic text_cautious prompt_numeric mapping_dynamic

# 4. sensitivity (Reviewer 4 C1): one-at-a-time, 3 seeds
python scripts/sensitivity.py --seeds 0 1 2
python scripts/make_sensitivity_table.py --seeds 0 1 2                        # Table 9, Figure 8

# 5. leave-one-basin-out generalisation (Reviewers 3, 4)
for test in $BASINS; do
  train=$(echo $BASINS | tr ' ' '\n' | grep -v $test | paste -sd' ')
  for m in ours marlin maddpg; do for s in $SEEDS; do
    python scripts/train.py --method $m --basin $train --seed $s --tag lobo
  done
  python scripts/evaluate.py --methods $m --basins $test --tag lobo_$test --train_tag lobo \
         --train_basins $(echo $train | tr ' ' '+')
  done
done

# 6. computational cost (Reviewer 3, Table 6)
python scripts/latency.py --steps 1000 --live 50
