source env.sh
while true;do
 count=$(find "$OUT" -mindepth 2 -maxdepth 2 -name test.json ! -path '*/check_*' | wc -l)
 if [[ $count == 48 ]];then
    "$p" plot.py > "$OUT/plot.log" 2>&1
    exit $?
 fi
 if ! pgrep -f '^.*/python -u (v3|neural).py ' >/dev/null;then
   echo "incomplete $count/48" > "$OUT/report.log"
   exit 1
 fi
 sleep 60
done
