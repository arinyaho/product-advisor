q() { psql -U postgres -v ON_ERROR_STOP=1 -Atc "$1"; }
measure() {
  label=$1
  q "select pg_size_pretty(pg_database_size('src'))" | sed "s/^/$label size /"
  for m in clone copy; do
    for i in 1 2; do
      s=$(date +%s.%N)
      psql -U postgres -v ON_ERROR_STOP=1 -qc "set file_copy_method = $m" -c "create database c_$m$i template src strategy file_copy"
      e=$(date +%s.%N)
      echo "$label $m run$i $(awk "BEGIN{print $e - $s}") s"
      q "drop database c_$m$i"
    done
  done
}
q "create database src"
psql -U postgres -d src -v ON_ERROR_STOP=1 -qc "create table t as select g, repeat(md5(g::text), 30) as body from generate_series(1, 5000000) g"
q "checkpoint"
measure 5M
psql -U postgres -d src -v ON_ERROR_STOP=1 -qc "insert into t select g, repeat(md5(g::text), 30) from generate_series(5000001, 20000000) g"
q "checkpoint"
measure 20M
echo finished
