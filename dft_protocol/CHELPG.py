import os
import sys

OUTFILE = 'system_oneshot.out'

if not os.path.exists(OUTFILE):
    sys.exit(f"ERROR: {OUTFILE} not found in {os.getcwd()}")

with open(OUTFILE, 'r') as f:
    lines = f.readlines()

in_block = False
charge_list = []

for line in lines:
    if 'CHELPG Charges' in line:
        in_block = True
        continue

    if in_block:
        if 'Total charge:' in line:
            break

        tokens = line.split()

        if len(tokens) != 4:
            continue

        try:
            charge_list.append(float(tokens[3]))
        except ValueError:
            continue

if not charge_list:
    sys.exit("ERROR: No CHELPG charges found in output. "
             "Check that the CHELPG keyword was used and the job completed.")

min_chg = min(charge_list)

root = os.environ.get('ROOT', os.path.join(os.getcwd(), '..'))
result_path = os.path.join(root, 'result.txt')

label = 'Maximum negative CHELPG(PCM)' if 'pcm' in os.getcwd() \
        else 'Maximum negative CHELPG(vac)'

with open(result_path, 'a') as result:
    result.write(f'{label},{min_chg}\n')

print(f"[CHELPG] {label} = {min_chg:.6f}  → written to {result_path}")
