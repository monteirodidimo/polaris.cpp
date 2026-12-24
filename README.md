<p align="center"><img src="docs/brand/polaris-logo.png" alt="polaris.cpp" width="420"></p>

# polaris.cpp

[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/monteirodidimo/polaris.cpp/badge)](https://scorecard.dev/viewer/?uri=github.com/monteirodidimo/polaris.cpp)

[Português](#português) · [English](#english)

## Português

**Inferência de LLMs em GPUs AMD Polaris (RX 470/480/570/580, gfx803).**
Fork do [llama.cpp da PrismML](https://github.com/PrismML-Eng/llama.cpp) com kernels Vulkan feitos para a
GCN4: wave64, sem dp4a, sem fp16 rápido e sem matrix cores. O objetivo é rodar qualquer modelo mais
rápido nessas placas; o primeiro alvo é o Ternary-Bonsai 2.5 27B (PTQ1_0).

> Em desenvolvimento. As otimizações são, em geral, opt-in por variável de ambiente.

### Hardware

RX 580 8GB (2304SP; a 2048SP também é alvo), Linux, Mesa RADV/ACO, Vulkan.
CPU x86-64 com AVX2 + FMA (medido num Xeon E5-2680 v4).

### Números

Ternary-Bonsai 2.5 27B PTQ1_0, 100% na GPU, RX 580 8GB. Limite de potência de 115 W salvo indicação. Medidos em 24/12/2026
no código do commit `986c3fae8` ou em builds anteriores.

| Medida | tokens/s | Condição |
|---|---|---|
| Chat com MTP (n=1) | ~32 | 115 W; alta aceitação do rascunho; varia com o texto e a amostragem |
| Geração (tg128) | ~20 | sem MTP, limite de 115 W |
| Geração (tg128) | ~22 | sem MTP, limite de 145 W (build anterior) |
| Prefill (pp512) | ~133 | limite de 115 W |
| Contexto | 32k | KV q8_0 |

A saída com MTP foi idêntica à sem MTP (30/30 prompts, greedy) dentro da mesma configuração. Entre
configurações diferentes (por exemplo KV q8_0 contra f16) há divergências pequenas.

### PrismML x polaris.cpp

_TBD: medição em andamento (mesma máquina e mesmo limite de potência)._

| Medida | PrismML | polaris.cpp |
|---|---|---|
| tg128 | TBD | TBD |
| pp512 | TBD | TBD |
| Chat com MTP | TBD | TBD |
| J/token | TBD | TBD |

### Compilar

```bash
git clone -b polaris https://github.com/monteirodidimo/polaris.cpp && cd polaris.cpp
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF \
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DCMAKE_C_FLAGS=-march=broadwell -DCMAKE_CXX_FLAGS=-march=broadwell -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build -j
```

Com essa opção o servidor é compilado sem a interface web embutida (a API continua), como no CI e nos releases.

### Rodar

```bash
GGML_VK_POLARIS_PF_INT8=l16 GGML_VK_POLARIS_V16X=1 \
./build/bin/llama-server -m Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768 -np 1 --min-p 0.0 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -ctkd q8_0 -ctvd q8_0 --spec-draft-window 4096
```

| Variável | Efeito |
|---|---|
| `GGML_VK_POLARIS_PF_INT8=l16` | prefill com ativações int16 |
| `GGML_VK_POLARIS_V16X=1` | GEMV V16 para N=1..4 (decode e verificação do MTP) |
| `GGML_VK_POLARIS_GDNCONV=0` | desliga a fusão da convolução do GDN (ligada por padrão em GCN) |
| `GGML_VK_POLARIS_ATTORDER=1`, `GGML_VK_POLARIS_GDNRAW=1` | reordenação na atenção e gates crus no GDN (experimentais) |
| `GGML_VK_POLARIS_FA2=1` | atenção v2 no decode (experimental) |
| `POLARIS_MM_WEIGHTS=host` | visão: pesos do mmproj na RAM e conta na GPU |
| `POLARIS_POWER_*` | governador de energia: perfil e clock por fase (opt-in; precisa de permissão de escrita no sysfs da GPU) |

### Em desenvolvimento

Ainda **não** fazem parte desta branch: cache de prompt 2.0 (política de checkpoints e camada em disco),
limite de potência por fase e a atenção v2 com split por waves.

## Verificação

- **Proveniência dos binários.** Os releases futuros (tags `v*`) são compilados pelo GitHub Actions
  ([release.yml](.github/workflows/release.yml)), com `SHA256SUMS` e atestado de proveniência. Para conferir:

  ```bash
  sha256sum -c SHA256SUMS
  gh attestation verify polaris-<versão>-linux-x86_64-vulkan.tar.gz --repo monteirodidimo/polaris.cpp
  ```

- **Reproduzir o build.** Use os comandos de [Compilar](#compilar) sobre a tag ou o commit desejado. O CI e os
  releases compilam para x86-64 com AVX2/FMA, sem `-march`; o build usado nas medições usa `-march=broadwell`.
  Compiladores e bibliotecas diferentes podem gerar binários diferentes, portanto não se promete igualdade byte a byte.
- **O que o CI cobre.** Compilação Linux CPU+Vulkan, um subconjunto de testes de CPU, CodeQL e OpenSSF Scorecard.
  O CI **não** executa nada em GPU.
- **Testes de GPU** são feitos em hardware próprio. Os scripts de benchmark serão publicados em
  `scripts/benchmarks/` (_em preparação_); até lá, os números acima não são verificáveis por terceiros só com
  este repositório.
- **Vulnerabilidades:** ver [SECURITY.md](SECURITY.md).

### O que foi removido do fork

Para reduzir a superfície de dependências, esta branch não traz o que o build acima não usa: código-fonte da
Web UI (o servidor compila sem UI embutida), scripts Python de conversão e seus `requirements`, Dockerfiles,
Nix, o CI do upstream e o exemplo Android. Para converter modelos ou usar essas partes, use o
[llama.cpp](https://github.com/ggml-org/llama.cpp) ou o [fork da PrismML](https://github.com/PrismML-Eng/llama.cpp).
A documentação herdada em `docs/` e nos `README` de `tools/` ainda pode citá-las.

### Mais

[Arquitetura](docs/arch/README.md). A documentação do llama.cpp continua em [`docs/`](docs/).

### Créditos

- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), dos autores do ggml.
- [PrismML](https://github.com/PrismML-Eng/llama.cpp): fork base, formato PTQ1_0 e os modelos Bonsai.
- Mesa RADV / ACO.

### Licença

[MIT](LICENSE). Copyright (c) 2023-2026 The ggml authors; Copyright (c) 2026 Didimo Monteiro.
Componentes de terceiros mantêm os próprios avisos.

## English

LLM inference for AMD Polaris GPUs (RX 470/480/570/580, gfx803): a fork of PrismML's llama.cpp with Vulkan
kernels written for GCN4. Work in progress; optimizations are mostly opt-in through environment variables.

Ternary-Bonsai 2.5 27B (PTQ1_0) on an RX 580 8GB: ~32 t/s chat with MTP (high draft acceptance), ~20 t/s tg128
at 115 W (~22 at 145 W, earlier build), ~133 t/s pp512 at 115 W, 32k context with q8_0 KV cache. Measured at commit `986c3fae8` or earlier builds; power limit 115 W unless noted. PrismML comparison: TBD
(measurement in progress). Still in development: prompt cache 2.0, per-phase power cap, wave-split attention v2.

Verification: future `v*` releases carry build provenance (`gh attestation verify <file> --repo
monteirodidimo/polaris.cpp`). CI builds and runs CPU tests only; GPU tests run on the author's own hardware.
See [SECURITY.md](SECURITY.md) to report a vulnerability.

Removed from this fork (not used by the build): Web UI sources, Python conversion scripts and their
requirements, Dockerfiles, Nix, upstream CI and the Android example. Use upstream llama.cpp or PrismML's fork
for those; inherited docs may still mention them.

Build and run: see the commands above. License: [MIT](LICENSE). Credits: llama.cpp / ggml, PrismML,
Mesa RADV/ACO.
