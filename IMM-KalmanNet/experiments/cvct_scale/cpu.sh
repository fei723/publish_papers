source env.sh
for n in 20 500 2000; do
 for s in 17 29 41;do
  id=${n}_${s}_immkn
  if [[ ! -f "$OUT/$id/test.json" ]];then
    "$p" -u v3.py "$n" "$s" > "$OUT/$id.log" 2>&1 &
  fi
 done
done
wait
