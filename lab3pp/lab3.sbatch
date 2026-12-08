#!/bin/bash
# Задание SLURM для кластера «Сергей Королёв» (Самарский университет).
# Запуск: sbatch lab3.sbatch      Состояние: squeue -u <логин>      Отмена: scancel <jobid>
# Результат: файл lab3_matrix_mpi.o<jobid> в каталоге, откуда сделали sbatch.
#
# ВАЖНО: программу нужно собрать ЗАРАНЕЕ на головном узле (login2), потому что
# на вычислительных узлах нет заголовков glibc (stdio.h/stdint.h), и компиляция
# там падает. Этот скрипт, если бинарник уже есть, компиляцию пропускает.
#SBATCH --job-name=lab3_matrix_mpi
#SBATCH --time=00:40:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --output=lab3_matrix_mpi.o%j

echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST"

cd "$SLURM_SUBMIT_DIR" || exit 1
echo "каталог задания: $(pwd)"
echo "узлы: $(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null | tr '\n' ' ')"
echo "выделено процессов: ${SLURM_NTASKS:-?}"

# Окружение модулей в задании может быть не загружено — подключаем вручную.
if ! command -v module >/dev/null 2>&1; then
    for f in /etc/profile.d/modules.sh /usr/share/Modules/init/bash /etc/profile.d/lmod.sh; do
        if [ -f "$f" ]; then . "$f"; break; fi
    done
fi

# Загружаем Intel MPI (нужен mpirun и библиотеки времени выполнения).
for m in intel/mpi5 intel/mpi4 intel/mpi3 openmpi/openmpi-x86_64 openmpi/openmpi3-x86_64; do
    if module load "$m" >/dev/null 2>&1; then
        echo "ML: выбран модуль $m"
        break
    fi
done
echo "ML: mpirun -> $(command -v mpirun || echo 'не найден')"

# --- компиляция: только если бинарника ещё нет ----------------------------
if [ -x ./matrix_mpi ]; then
    echo "ML: найден готовый бинарник ./matrix_mpi — компиляцию пропускаю"
else
    echo "ML: бинарника нет, пробую собрать (на вычислительном узле это может не сработать)"
    BUILT=0
    for c in mpicxx mpiCC mpic++ mpiicpc; do
        if command -v "$c" >/dev/null 2>&1; then
            for std in c++11 c++14 c++17; do
                if "$c" -O2 -std=$std -o matrix_mpi main_mpi.cpp > build.log 2>&1; then
                    echo "ML: сборка ОК ($c -std=$std)"
                    BUILT=1
                    break 2
                fi
            done
        fi
    done
    # Запасной путь: g++ напрямую с путями MPI из вывода mpicxx -show.
    if [ "$BUILT" != "1" ] && command -v mpicxx >/dev/null 2>&1; then
        INC=$(mpicxx -show main_mpi.cpp 2>/dev/null | tr ' ' '\n' | grep '^-I' | tr '\n' ' ')
        LIBS=$(mpicxx -show main_mpi.cpp 2>/dev/null | tr ' ' '\n' | grep -E '^(-L|-l)' | tr '\n' ' ')
        if g++ -O2 -std=c++11 $INC main_mpi.cpp $LIBS -o matrix_mpi > build.log 2>&1; then
            echo "ML: сборка ОК (g++ напрямую, флаги из mpicxx -show)"
            BUILT=1
        fi
    fi
    if [ "$BUILT" != "1" ]; then
        echo "ОШИБКА: собрать на вычислительном узле не удалось."
        echo "Собери бинарник на головном узле и запусти задание снова:"
        echo "  module load intel/mpi5"
        echo "  g++ -O2 -std=c++11 -I/soft/intel/impi/5.1.3.210/intel64/include main_mpi.cpp -L/soft/intel/impi/5.1.3.210/intel64/lib -lmpi -o matrix_mpi"
        head -8 build.log | sed 's/^/    /'
        exit 1
    fi
fi

# Полная серия экспериментов: размеры 200..2000, число процессов 1..32
bash run_experiments.sh
