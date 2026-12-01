#!/bin/sh
#BSUB -q hpc   # a queue to submit job to: hpc / gpua100 / gpuv100...
#BSUB -J LDP9
#BSUB -n 1
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=32GB]"
#BSUB -M 32GB  
### wall-time 24 hr
#BSUB -W 30:00

### Doesnt overwrite, just makes new.
#BSUB -o LSFlogs/%J_Output.out
#BSUB -e LSFlogs/%J_Error.err



  
source PACCEVreserve/bin/activate
module load python3/3.11.9   
module load  matplotlib/3.8.4-numpy-1.26.4-python-3.11.9  
module load pandas/2.2.2-python-3.11.9
module load scipy/1.13.0-python-3.11.9
module load gurobipy/gurobi-12.0.1-python-3.11.9 

## B simulations ##
set -e
# 1043 1044 1045 1046 1222 1224 1226 1228 1230 1235
# 1240 1500 1550 1600 1650
# 3157 3333 3444 3465 3581
# 3651 3747 3846 3855 3912
# 4012 4038 4120 4238 4327
# 4820 4873 4876 5000 5100
# 5150 6122 6450 6710 6825 
# 6840 7834 9650 36511 36522 
#47336 47895 51234 63205 71785 627282
SEEDS=(47336 47895 51234 63205 71785 627282) #7834 9650 36511 36522 47336 47895 
EPS_LIST=(8.0 4.0 2.0 1.0 0.5)

# for SEED in "${SEEDS[@]}"; do
#     OUTDIR="results/seed${SEED}"
#     mkdir -p "$OUTDIR"

#     for EPS in "${EPS_LIST[@]}"; do
#         echo "=== seed ${SEED}, eps ${EPS} ==="

#         python -u src/SOC_deviation_model.py --scale 100 --eps ${EPS} --DP LDP --seed ${SEED}
#     done
# done

SEEDS_test=(2718 3141 4096 5381 6029 7919 8191 9973 10007 12345 20240 31337 42424 65537)
L_LIST=(2 4 6 8 14 24)

for SEED in "${SEEDS[@]}"; do
    OUTDIR="results/seed${SEED}"
    mkdir -p "$OUTDIR"

    for EPS in "${EPS_LIST[@]}"; do
        echo "=== seed ${SEED}, eps ${EPS} ==="
       

        for L in "${L_LIST[@]}"; do
            echo "=== seed ${SEED}, eps ${EPS}, L ${L} ==="
            python -u src/SOC_deviation_model.py --scale 100 --eps ${EPS} --DP LDP --L ${L} --seed ${SEED}

            i=0

            for S in "${SEEDS_test[@]}"; do
                echo "=== seed ${SEED}, eps ${EPS}, L ${L}, test ${i} ==="

                INPUT="results/seed${SEED}/SOC_B_policy_results_DP_eps${EPS}_L${L}_100_LDP_0.9.pkl"
                if [ ! -f "$INPUT" ]; then
                    echo "WARNING: missing $INPUT, skipping seed=${SEED}, eps=${EPS}, L=${L}"
                    i=$((i + 1))
                    continue
                fi

                python -u src/SOC_bid_validation.py \
                    --records data/seed${S}/ev_records_100_oos.csv \
                    --input results/seed${SEED}/SOC_B_policy_results_DP_eps${EPS}_L${L}_100_LDP_0.9.pkl \
                    --output results/seed${SEED}/test${i}/SOC_B_bidvalidation_summary_records_eps${EPS}_L${L}_100_LDP_0.9.csv

            
                i=$((i + 1))
            done
        done
    done
done

