#!/bin/bash
# Серия экспериментов на кластере «Сергей Королёв» под управлением SLURM.
# Запускается из задания (lab3.sbatch). Python на узлах не требуется:
# матрицы генерирует сама MPI-программа (--generate), результат пишется в results.txt.
# Скрипт сам подбирает рабочую форму запуска: srun, srun --mpi=pmi2, mpirun или mpiexec.

set -e

SIZES="200 400 800 1200 1600 2000"
PROCS="1 2 4 8 16 32"
REPEATS=3
LOG=results.txt

SLOTS=${SLURM_NTASKS:-32}
NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null | wc -l)

{
    echo "# Протокол экспериментов (л/р №3, MPI, SLURM)"
    echo "# Задание: ${SLURM_JOB_ID:-?}, узел запуска: $(hostname)"
    echo "# Узлы: $(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null | tr '\n' ' ')"
    echo "# Выделено процессов: $SLOTS (узлов: $NODES)"
    echo "# Размеры: $SIZES"
    echo "# Число процессов: $PROCS"
    echo "# Замеров на точку: $REPEATS, прогревов: 1"
    echo "# Компилятор: $(mpicxx --version 2>/dev/null | head -1)"
} > "$LOG"

# --- запуск MPI с автоподбором рабочей команды -----------------------------
LAUNCHER=""
run_mpi() {
    local procs="$1"
    shift
    local out

    case "$LAUNCHER" in
        srun)      out=$(srun --ntasks="$procs" ./matrix_mpi "$@" 2>&1) && { printf '%s\n' "$out"; return 0; } ;;
        srun-pmi2) out=$(srun --mpi=pmi2 --ntasks="$procs" ./matrix_mpi "$@" 2>&1) && { printf '%s\n' "$out"; return 0; } ;;
        mpirun)    out=$(mpirun -np "$procs" ./matrix_mpi "$@" 2>&1) && { printf '%s\n' "$out"; return 0; } ;;
        mpiexec)   out=$(mpiexec -np "$procs" ./matrix_mpi "$@" 2>&1) && { printf '%s\n' "$out"; return 0; } ;;
    esac

    out=$(srun --ntasks="$procs" ./matrix_mpi "$@" 2>&1) && { LAUNCHER="srun"; printf '%s\n' "$out"; return 0; }
    out=$(srun --mpi=pmi2 --ntasks="$procs" ./matrix_mpi "$@" 2>&1) && { LAUNCHER="srun-pmi2"; printf '%s\n' "$out"; return 0; }
    out=$(mpirun -np "$procs" ./matrix_mpi "$@" 2>&1) && { LAUNCHER="mpirun"; printf '%s\n' "$out"; return 0; }
    out=$(mpiexec -np "$procs" ./matrix_mpi "$@" 2>&1) && { LAUNCHER="mpiexec"; printf '%s\n' "$out"; return 0; }
    printf '%s\n' "$out"
    return 1
}

# --- предполётная проверка: 1 и 2 процесса на маленькой матрице -----------
echo "== предполётная проверка MPI =="
if ! run_mpi 1 --generate 200 --repeats 1 --warmup 0 >> "$LOG" 2>&1; then
    echo "ОШИБКА: MPI не запускается даже на 1 процессе (см. $LOG)"
    exit 1
fi
if ! run_mpi 2 --repeats 1 --warmup 0 --verify >> "$LOG" 2>&1; then
    echo "ОШИБКА: не удалось запустить 2 процесса (см. $LOG)"
    exit 1
fi
echo "# Рабочая форма запуска MPI: $LAUNCHER" >> "$LOG"
echo "== MPI работает ($LAUNCHER), запускаю серию =="

# --- основная серия -------------------------------------------------------
for N in $SIZES; do
    echo "== N=$N: генерирую матрицы =="
    run_mpi 1 --generate "$N" --repeats 1 --warmup 0 > /dev/null
    for P in $PROCS; do
        if [ "$P" -gt "$SLOTS" ] && [ "$P" -gt 1 ]; then
            echo "-- p=$P пропущено: выделено только $SLOTS процессов"
            continue
        fi
        EXTRA=""
        if [ "$P" -eq 4 ]; then EXTRA="--verify"; fi
        echo "\$ $LAUNCHER -np $P ./matrix_mpi --repeats $REPEATS --warmup 1 $EXTRA" >> "$LOG"
        if ! run_mpi "$P" --repeats "$REPEATS" --warmup 1 $EXTRA | tee -a "$LOG"; then
            echo "ОШИБКА: не удалось выполнить N=$N, p=$P (см. $LOG)"
            exit 1
        fi
        if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy" 2>/dev/null; then
            python3 check.py | tee -a "$LOG"
        fi
    done
done

echo "== готово: результаты в $LOG =="
