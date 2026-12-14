source env.sh
set -u
m=$1
for s in 17 29 41; do
 for n in 20 500 2000;do
  id=${n}_${s}_$m
  if [[ $m == pair ]];then
    [[ -f $OUT/${n}_${s}_ensknets/test.json && -f $OUT/${n}_${s}_attensknets/test.json ]] && continue
  else
    [[ -f $OUT/$id/test.json ]] && continue
  fi
  echo "start $id $(date -Is)" >> "$OUT/$m.queue"
  if "$p" -u neural.py "$n" "$s" "$m" > "$OUT/$id.log" 2>&1;then
    echo "done $id $(date -Is)" >> "$OUT/$m.queue"
  else
    echo "failed $id $(date -Is)" >> "$OUT/$m.queue"
  fi
 done
done
