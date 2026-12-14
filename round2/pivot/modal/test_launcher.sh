#!/usr/bin/env bash
# Tests run_pivot.sh with a STUB modal binary and a temp proof dir. Never touches real Modal.
set -u; H="$(cd "$(dirname "$0")" && pwd)"; T=/tmp/pivot_launch_test; rm -rf $T; mkdir -p $T
cat > $T/stubmodal <<'S'
#!/usr/bin/env bash
echo "$@" >> /tmp/pivot_launch_test/stub_calls.txt
[ "$1" = run ] && case "$2" in *preflight_main) [ -f /tmp/pivot_launch_test/pf_fail ] && { echo PREFLIGHT_FAIL; exit 1; }; echo PREFLIGHT_JSON '{}'; echo PREFLIGHT_OK; exit 0;; esac
[ "$1" = run ] && { echo "Initialized. https://modal.com/apps/x/main/ap-STUB123"; echo "[pivot] spawned probe call_id fc-STUB"; exit 0; }
exit 0
S
chmod +x $T/stubmodal; export PIVOT_MODAL_BIN=$T/stubmodal PIVOT_PROOF_DIR=$T/proof; fail=0
chk() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
bash $H/run_pivot.sh probe 10 > $T/o1 2>&1; chk "dry by default: no modal call" "[ ! -s $T/stub_calls.txt ]"; chk "dry prints plan" "grep -q 'DRY RUN' $T/o1"
bash $H/run_pivot.sh sample 4.0 > $T/o2 2>&1; chk "cap refusal (sample worst 4.39 > 4.0)" "grep -q REFUSED $T/o2 && [ ! -s $T/stub_calls.txt ]"
bash $H/run_pivot.sh e2 5 adapter 1 > $T/o3 2>&1; chk "e2 tag dry" "grep -q 'e2_adapter_1' $T/o3"
touch $T/pf_fail; bash $H/run_pivot.sh probe 1.15 --launch > $T/o3b 2>&1; chk "failed preflight aborts: exit text, no GPU main run" "grep -q 'PREFLIGHT FAILED' $T/o3b && [ \$(grep -c '::main' $T/stub_calls.txt) -eq 0 ] && [ ! -f $T/proof/SPAWNED_probe ]"
rm -f $T/pf_fail; bash $H/run_pivot.sh probe 1.0 --launch > $T/o3c 2>&1; chk "worst+spent over cap refused (1.0 < worst)" "grep -q REFUSED $T/o3c"
PIVOT_SPENT_USD=0.05 bash $H/run_pivot.sh probe 1.12 --launch > $T/o3d 2>&1; chk "worst 1.1347 + spent 0.05 > 1.12 refused" "grep -q REFUSED $T/o3d"
bash $H/run_pivot.sh probe 1.15 --preflight-only > $T/o3e 2>&1; chk "preflight-only runs only preflight" "grep -q 'preflight OK' $T/o3e && [ \$(grep -c '::main' $T/stub_calls.txt) -eq 0 ]"
bash $H/run_pivot.sh probe 1.15 --launch > $T/o4 2>&1; chk "launch with fresh marker skips preflight, one GPU run" "[ \$(grep -c '::main' $T/stub_calls.txt) -eq 1 ] && grep -q 'marker present' $T/o4"
PIVOT_PREFLIGHT_SALT=changed bash $H/run_pivot.sh sample 4.40 --launch > $T/o4b 2>&1; chk "new code hash/tag reruns preflight before GPU" "grep -q 'preflight OK sample' $T/o4b && [ \$(grep -c 'preflight_main' $T/stub_calls.txt) -eq 3 ]"; chk "SPAWNED marker" "[ -f $T/proof/SPAWNED_probe ]"
bash $H/run_pivot.sh probe 1.15 --launch > $T/o5 2>&1; chk "second launch refused" "grep -q 'SPAWNED_probe exists' $T/o5 && [ \$(grep -c '::main' $T/stub_calls.txt) -eq 2 ]"
bash $H/run_pivot.sh train 2.70 > $T/o6t 2>&1; chk "train dry shows 1440/1428" "grep -q 'fn_timeout 1440' $T/o6t && grep -q 'deadline_s 1428' $T/o6t && grep -q 'worst_case_usd 2.1776' $T/o6t"
TRAIN_LAUNCH_APPROVED=0 bash $H/run_pivot.sh train 2.70 --launch > $T/o6u 2>&1; chk "train --launch refused when TRAIN_LAUNCH_APPROVED=0" "grep -q 'pending approval' $T/o6u && [ \$(grep -c '::main' $T/stub_calls.txt) -eq 2 ]"
for st in e1 e2 e3; do N0=$(grep -c . $T/stub_calls.txt); bash $H/run_pivot.sh $st 9 adapter 0 --launch > $T/o7$st 2>&1; chk "$st --launch refused while pending approval, no modal call" "grep -q 'pending approval' $T/o7$st && [ \$(grep -c . $T/stub_calls.txt) -eq $N0 ]"; bash $H/run_pivot.sh $st 9 adapter 0 --preflight-only > $T/o7p$st 2>&1; chk "$st --preflight-only refused while pending approval" "grep -q 'pending approval' $T/o7p$st && [ \$(grep -c . $T/stub_calls.txt) -eq $N0 ]"; done
bash $H/run_pivot.sh e1 4.40 > $T/o7d1 2>&1; chk "e1 dry shows 3000/2980 worst 4.3721" "grep -q 'fn_timeout 3000' $T/o7d1 && grep -q 'deadline_s 2980' $T/o7d1 && grep -q 'worst_case_usd 4.3721' $T/o7d1"
bash $H/run_pivot.sh e2 4.80 adapter 0 > $T/o7d2 2>&1; chk "e2 dry shows 3300/3280 worst 4.7963 tag e2_adapter_0" "grep -q 'fn_timeout 3300' $T/o7d2 && grep -q 'deadline_s 3280' $T/o7d2 && grep -q 'worst_case_usd 4.7963' $T/o7d2 && grep -q e2_adapter_0 $T/o7d2"
bash $H/run_pivot.sh e2 4.70 adapter 0 > $T/o7d3 2>&1; chk "e2 cap below worst refused" "grep -q REFUSED $T/o7d3"
bash $H/run_pivot.sh e0_effort 0.50 > $T/o8d 2>&1; chk "e0_effort dry shows 238/226 worst 0.4779" "grep -q 'fn_timeout 238' $T/o8d && grep -q 'deadline_s 226' $T/o8d && grep -q 'worst_case_usd 0.4779' $T/o8d"
N0=$(grep -c . $T/stub_calls.txt); bash $H/run_pivot.sh e0_effort 0.50 --launch > $T/o8r 2>&1; chk "e0_effort --launch refused without EFFORT_PROBE_LAUNCH_APPROVED" "grep -q 'EFFORT_PROBE_LAUNCH_APPROVED' $T/o8r && [ \$(grep -c . $T/stub_calls.txt) -eq $N0 ]"
bash $H/run_pivot.sh e0_effort 0.47 --launch > $T/o8c 2>&1; chk "e0_effort cap below worst refused even with approval skipped (guard first? or cap)" "grep -q REFUSED $T/o8c && [ \$(grep -c . $T/stub_calls.txt) -eq $N0 ]"
# cap check happens before the approval guard; 0.47 < 0.4779 is refused at exit 3, no modal call
EFFORT_PROBE_LAUNCH_APPROVED=1 bash $H/run_pivot.sh e0_effort 0.47 --launch > $T/o8c2 2>&1; chk "e0_effort 0.47 cap refused with approval set" "grep -q REFUSED $T/o8c2 && [ \$(grep -c . $T/stub_calls.txt) -eq $N0 ]"
# ---- GRPO + e0g (approved 5 Dec 2026, cap $3.50 combined) ----
bash $H/run_pivot.sh grpo 3.50 > $T/og1 2>&1; chk "grpo dry shows 1040/1028 worst 1.612" "grep -q 'fn_timeout 1040' $T/og1 && grep -q 'deadline_s 1028' $T/og1 && grep -q 'worst_case_usd 1.612' $T/og1"
bash $H/run_pivot.sh screen 5.08 > $T/os1 2>&1; chk "screen dry 3490/3478 worst 5.0763 <= 5.08" "grep -q 'fn_timeout 3490' $T/os1 && grep -q 'deadline_s 3478' $T/os1 && grep -q 'worst_case_usd 5.0763' $T/os1 && grep -q 'DRY RUN' $T/os1"
bash $H/run_pivot.sh screen 5.00 > $T/os2 2>&1; chk "screen refused under a 5.00 cap" "grep -q REFUSED $T/os2"
PIVOT_SPENT_USD=0.01 bash $H/run_pivot.sh screen 5.08 > $T/os3 2>&1; chk "screen refused if 0.01 already spent (5.0763+0.01>5.08)" "grep -q REFUSED $T/os3"
bash $H/run_pivot.sh screen 5.08 --launch > $T/os4 2>&1; chk "screen launch refused without SCREEN_LAUNCH_APPROVED" "grep -q 'needs SCREEN_LAUNCH_APPROVED' $T/os4"
bash $H/run_pivot.sh e0g 3.50 > $T/og2 2>&1; chk "e0g dry shows 1200/1188 worst 1.8382" "grep -q 'fn_timeout 1200' $T/og2 && grep -q 'deadline_s 1188' $T/og2 && grep -q 'worst_case_usd 1.8382' $T/og2"
N0=$(grep -c . $T/stub_calls.txt); bash $H/run_pivot.sh grpo 3.50 --launch > $T/og3 2>&1; chk "grpo --launch refused without GRPO_LAUNCH_APPROVED" "grep -q 'GRPO_LAUNCH_APPROVED' $T/og3 && [ \$(grep -c . $T/stub_calls.txt) -eq $N0 ]"
GRPO_LAUNCH_APPROVED=1 bash $H/run_pivot.sh grpo 3.50 --launch > $T/og3b 2>&1; chk "grpo --launch with approval: preflight then one GPU run" "[ \$(grep -c 'grpo.*::main\|modal_pivot_grpo.py::main' $T/stub_calls.txt) -eq 1 ] && [ -f $T/proof/SPAWNED_grpo ]"
E0G_LAUNCH_APPROVED=1 bash $H/run_pivot.sh e0g 3.50 --launch > $T/og4 2>&1; chk "e0g --launch refused without GRPO_HEALTH_PASS marker" "grep -q 'GRPO_HEALTH_PASS' $T/og4"
N1=$(grep -c . $T/stub_calls.txt); bash $H/run_pivot.sh e0g 3.50 --launch > $T/og5 2>&1; chk "e0g --launch refused without E0G_LAUNCH_APPROVED" "grep -q 'E0G_LAUNCH_APPROVED' $T/og5 && [ \$(grep -c . $T/stub_calls.txt) -eq $N1 ]"
E0G_LAUNCH_APPROVED=1 PIVOT_SPENT_USD=1.70 bash $H/run_pivot.sh e0g 3.50 --launch > $T/og6 2>&1; chk "e0g refused when worst 1.8382 + spent 1.70 > 3.50 (cap check first)" "grep -q 'REFUSED: worst case' $T/og6 && [ \$(grep -c . $T/stub_calls.txt) -eq $N1 ]"
touch $T/proof/GRPO_HEALTH_PASS; E0G_LAUNCH_APPROVED=1 PIVOT_SPENT_USD=1.60 bash $H/run_pivot.sh e0g 3.50 --launch > $T/og7 2>&1; chk "e0g launches with approval + marker + budget" "[ \$(grep -c 'modal_pivot_eval.py::main' $T/stub_calls.txt) -ge 1 ] && [ -f $T/proof/SPAWNED_e0g ]"
GRPO_LAUNCH_APPROVED=1 bash $H/run_pivot.sh grpo 1.60 > $T/og8 2>&1; chk "grpo cap below worst refused" "grep -q 'REFUSED: worst case' $T/og8"
bash $H/run_pivot.sh nonsense 1 > $T/o6 2>&1; chk "unknown stage rejected" "grep -q 'unknown stage' $T/o6"
pkill -f "pivot_launch_test/proof" 2>/dev/null; pkill -f "sleep \$(( " 2>/dev/null
# deadline table equals the literals in the modal files
python3 - "$H" <<'P'
import re,sys
d=sys.argv[1]
h=open(d+"/run_pivot.sh").read()
tab=dict((m[0],(int(m[1]),int(m[2]))) for m in re.findall(r"^\s*(\w+)\)\s+F=\S+;\s+T=(\d+);\s+DL=(\d+);;",h,re.M))
ok=True
for f,keys in (("modal_pivot_vllm.py",{"probe":710,"sample":3005}),("modal_pivot_train.py",{"train":1440}),("modal_pivot_grpo.py",{"grpo":1040}),("modal_pivot_screen.py",{"screen":3490}),("modal_pivot_eval.py",{"e0":640,"e0_effort":238,"e0g":1200,"e1":3000,"e2":3300,"e3":300})):
    src=open(d+"/"+f).read()
    tos=[int(x) for x in re.findall(r"timeout=(\d+)",src)]
    for k,v in keys.items():
        ok&= k in tab and tab[k][0]==v and v in tos
        print(k, tab.get(k), "timeout literal present:", v in tos)
print("TABLE_MATCH", ok)
sys.exit(0 if ok else 1)
P

[ $? -eq 0 ] || fail=1; echo "fail=$fail"; exit $fail
