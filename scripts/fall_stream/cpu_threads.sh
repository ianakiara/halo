# Sourced by eval.sh and train.sh: cap CPU math threads at the container's CPU quota. Torch and OpenMP size their pools
# from the visible CPUs (224 on the measured pods) while the cgroup allows ~24; unset, the pose stage ran at 94-130 ms
# per frame instead of 29-42 (measured on the pods). An OMP_NUM_THREADS / MKL_NUM_THREADS already set by the caller is kept.
cpu_quota() {
  local q p G=${CGROOT:-/sys/fs/cgroup}
  if [ -r "$G/cpu.max" ]; then read -r q p < "$G/cpu.max"; [ "$q" != max ] && [ "${p:-0}" -gt 0 ] && { echo $(( q / p )); return; }; fi
  if [ -r "$G/cpu/cpu.cfs_quota_us" ]; then q=$(cat "$G/cpu/cpu.cfs_quota_us"); p=$(cat "$G/cpu/cpu.cfs_period_us")
    [ "${q:--1}" -gt 0 ] && [ "${p:-0}" -gt 0 ] && { echo $(( q / p )); return; }; fi
  nproc 2>/dev/null || getconf _NPROCESSORS_ONLN
}
_cores=$(cpu_quota); [ "${_cores:-0}" -ge 1 ] 2>/dev/null || _cores=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$_cores} MKL_NUM_THREADS=${MKL_NUM_THREADS:-${OMP_NUM_THREADS:-$_cores}}
