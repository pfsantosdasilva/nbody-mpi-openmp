# Benchmark do TP3 (N-corpos com MPI + OpenMP) nos ambientes B e C

Este kit roda o benchmark do Trabalho Prático 3 no **ambiente B** (notebook com Intel Core
i5-9300H, 4 núcleos físicos) e no **ambiente C** (computador do laboratório, Intel Core i7-8700,
6 núcleos físicos). Tudo é automático: um único comando compila, testa, mede e empacota os
resultados. Depois é só devolver **um arquivo** (`results_B.tar.gz` ou `results_C.tar.gz`).

O ambiente A (2 núcleos) já foi medido e está em `results/A/`.

## 1. Abrir o kit

O kit é um único arquivo, `nbody-mpi-openmp.tar.gz` (código, testes e scripts). Copie para a
máquina (pendrive, e-mail...) e extraia numa pasta sua:

```
tar -xzf nbody-mpi-openmp.tar.gz
cd nbody-mpi-openmp
```

## 2. Instalar o necessário (só se ainda não tiver)

CachyOS / Arch (ambiente B):

```
sudo pacman -S --needed base-devel openmpi python python-matplotlib python-numpy perf
```

Ubuntu / Debian (laboratório, ambiente C):

```
sudo apt install build-essential openmpi-bin libopenmpi-dev python3 python3-matplotlib \
    python3-numpy linux-tools-common linux-tools-$(uname -r)
```

Confira: `mpicc --version` e `mpirun --version` devem responder (Open MPI). Sem `sudo` no
laboratório, peça aos técnicos ou use o que já estiver instalado: o benchmark só precisa de
`gcc`, `make`, `mpicc`/`mpirun` (Open MPI) e `python3`; matplotlib só é usado para os gráficos.

## 3. Liberar os contadores de cache (perf)

O professor pediu a análise de cache, então o kit lê com `perf stat` as falhas de cache L1 e
LLC e o IPC de cada execução. Antes de rodar, uma vez por boot:

```
sudo sysctl kernel.perf_event_paranoid=1
```

(volta ao normal ao reiniciar). Sem `sudo` o benchmark roda do mesmo jeito: ele avisa
`perf cannot count here` e deixa só as colunas de cache vazias. Nesse caso, me avise.

## 4. Preparar a máquina

Para as medições valerem, a máquina precisa estar **quieta**:

- **Notebook na tomada**, carregador ligado o tempo todo; perfil de energia em
  **desempenho** (ou equilibrado), não economia.
- **Feche navegador**, Discord, Steam, IDE etc. Nada de jogos, vídeos ou downloads.
- **Não use a máquina** enquanto o benchmark roda (tela ligada ou só bloqueada, sem
  suspender).
- Não rode como `root` (o `mpirun` recusa).

## 5. Rodar

Primeiro um teste rápido (2 a 5 minutos), para ver se está tudo certo:

```
make bench-quick BENCH_NAME=B
```

Depois o benchmark completo:

```
make bench BENCH_NAME=B        # no notebook (ambiente B)
make bench BENCH_NAME=C        # no laboratório (ambiente C)
```

O nome `B` ou `C` é importante: é ele que separa os resultados de cada ambiente.

O que o kit faz, em ordem:

1. Compila e roda todos os testes. Devem aparecer linhas `Passed: ...  Failed: 0`. Se algum
   teste falhar, ele para: mande a saída do terminal.
2. Mede a comunicação (`MPI_Allgatherv`) com 1 até o número de núcleos físicos.
3. Detecta a máquina e imprime, por exemplo no B:
   `physical cores used: 4 | configurations: seq, omp_1, omp_2, omp_4, mpi_2, mpi_4, hyb_2x2 | perf: yes`
   (só configurações com P x T <= núcleos físicos; o hyper-threading não entra).
4. Roda o programa sequencial e cada configuração (OpenMP puro, MPI puro, híbrido) em 13
   entradas: 4 cenários de cache (l1, l2, l3, ram, calculados a partir das caches detectadas)
   e N = 256 até 65536, 3 repetições cada. Toda saída paralela é conferida (SHA-256) com a
   sequencial; se alguma diferir, ele para com erro.
5. Grava `results/B/` e empacota `results_B.tar.gz`.

**Tempo estimado: cerca de 1 hora no B e 1,5 a 2 horas no C.** O cenário `ram`
(N = 200000) é o mais demorado; as linhas `... | rep 1/3 | loop ... s` mostram o progresso.

No final aparece:

```
Done. Send back results_B.tar.gz (contains results/B without the inputs).
```

Se quiser ver os gráficos (opcional): `make plots BENCH_NAME=B` e abra
`results/B/plots/B_pt_*.png`.

## 6. Devolver os resultados

Mande para o Paulo **só o arquivo** `results_B.tar.gz` (ou `results_C.tar.gz`), que fica na
pasta `nbody-mpi-openmp/` e tem poucos KB (e-mail, WhatsApp, pendrive). Ele contém
`results/B/` sem as entradas geradas: `bench_raw.csv`, `bench_summary.csv`,
`allgather.csv` e `machine.txt` (modelo do processador, caches, versões; nenhum dado pessoal).

Do lado do Paulo, na pasta do projeto: `tar -xzf results_B.tar.gz` cria `results/B/`, e
`make plots BENCH_NAME=B` gera os gráficos.

## 7. Opcional (laboratório): vários computadores

Se os PCs do laboratório tiverem Open MPI, o mesmo caminho do projeto e SSH sem senha entre
eles, dá para medir também em vários nós. Crie um arquivo `hosts` com um PC por linha
(`lab01 slots=6`, `lab02 slots=6`, ...), copie o projeto compilado para todos no mesmo caminho e
rode:

```
python3 tools/run_bench.py --hostfile hosts --out results/C-cluster --no-scenarios
```

Isso é só um extra: o principal é o `make bench BENCH_NAME=C` em um único PC.

## Problemas comuns

- `mpirun: not enough slots`: rode só com `make bench ...` (o kit escolhe P x T dentro dos
  núcleos físicos); não use `--oversubscribe` nas medições.
- `perf cannot count here`: veja o passo 3.
- Algum `FAIL` nos testes ou `output differs from nbody_seq`: pare e mande a saída inteira do
  terminal.
- Visualizar a simulação (opcional): `python3 viewer/nbody_view.py` (precisa de `python-tk` /
  `python3-tk`).
