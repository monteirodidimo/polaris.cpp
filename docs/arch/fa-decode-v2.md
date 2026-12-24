> Nota de desenho do desenvolvimento, publicada como registro histórico. Números e estados são os da data do texto; alguns arquivos citados (jobs, relatórios, outras notas) não fazem parte deste repositório.

# FA decode v2 para gfx803 (frente C, patches 1100-1104)

> Data: 2026-12-22. Estado: **desenho aprovado para implementação**; nenhum job enfileirado.
> Marcas: [M] medido, [E] estimado, [H] hipótese a confirmar no ISA.

## 1. Ponto de partida

| Fato | Fonte |
|---|---|
| `flash_attn_f32_f16_aligned` (decode, 27B, KV q8_0): **256 VGPR, 1 wave/SIMD, 36 352 B de LDS**, 33,3 µs/camada em contexto curto | `docs/arch/isa-audit-rc2.md` A2 [M] |
| No mini16 (4 camadas FA), módulos de FA compilados entre **104 e 191 VGPR**; nenhuma combinação de RS/DS/WG/BC desce de 191 | log `01q16-930-1059` §4b [M] |
| 1059 (split-K tail): hash idêntico, mas tg −0,3%, d4k −0,4 a −1,2%, d16k −0,6 a −1,3% | mesmo log [M] |
| mini16, KV q8_0: tg d4096 = 76,8 t/s, d16384 = 67,85 t/s → **+1,72 ms/token por +12 288 posições em 4 camadas** | mesmo log [M] |
| KV q8_0 por posição por camada: 2 (K,V) × 4 cabeças KV × 256 × 34/32 B = **2 176 B** | formato |
| ⇒ banda efetiva atual do FA no contexto longo: 4 × 12 288 × 2 176 B / 1,72 ms ≈ **62 GB/s** (31% do pico de ~200 GB/s) | [E], derivado de [M] |

O tile de KV fica preso na latência: com 1 wave/SIMD, cada leitura de K/V espera ~500-700 ciclos de DRAM sem outra wave para cobrir.

## 2. Por que o kernel atual chega a 256 VGPR [H]

O `flash_attn.comp` escalar foi escrito para head 64-128 com f16 rápido. Com HSK=HSV=256, GQA 6 (Br=8 após dobrar 6 cabeças Q por cabeça KV), `row_split=4`, `d_split=8`, Bc=32:

1. **Acumulador `Of` em registrador:** cada lane guarda `Br/row_split × HSV/d_split` = 2 × 32 = **64 floats** de saída.
2. **Q em registrador:** o mesmo recorte de Q (`Qf`), mais 64 floats quando o compilador o tira da LDS para dentro do laço (o caminho `aligned` faz isso).
3. **Scores do tile:** `Sf[rows][Bc/…]` + `M`, `L` por linha: ~16-24 floats.
4. **Dequant q8_0 desenrolado:** o laço de Bc é desenrolado (`[[unroll]]`) e cada bloco q8_0 vira 8 bytes→float, mais escala, para vários tokens em voo: 30-60 VGPR transitórios.
5. Somando: 64 + 64 + 20 + 40 ≈ 190 (bate com os 191 do mini); com o desenrolamento maior do 27B o ACO sobe para 256 em vez de fazer spill.

Mudar RS/DS/BC só move peso entre (1) e (2); por isso a varredura do 1059 ficou presa em 191. **O problema é a forma do kernel, não os parâmetros.**

## 3. Desenho novo: duas fases dentro de uma wave64, Q na LDS

Ideia: separar QK e PV no mesmo WG (como o `flash_attn_decode_phase_1/2` do Intel já presente no fork, atrás de `GGML_VK_POLARIS_FA`, mas nativo q8_0 e wave64), e **nunca** guardar Q no registrador.

### 3.1 Grade

- **1 WG = 64 lanes = 1 wave** (sem barreira de WG; `barrier()` vira só `s_barrier` trivial ou some).
- `gl_WorkGroupID.x` = split s, `.y` = cabeça KV h (0..3), `.z` = token de query (N=1..4 no MTP).
- Todas as 6 cabeças Q do grupo GQA no mesmo WG: cada token de KV é lido **uma vez** para as 6.
- Tile de KV: **Bc = 64 posições** por iteração.

### 3.2 Fase QK (scores) - 8 lanes por posição

- Lane `l`: posição `t = tile + (l >> 3) + 8·i` (i = 0..7), sub-bloco `b = l & 7` = um bloco q8_0 de 32 dims (dims 32b..32b+31).
- A lane lê o bloco q8_0 dela (2 B de escala + 32 B) como 8 `u32` (alinhado a 2 B: ler `u16` de escala + 16 `u16`, ou um buffer `u32` com `bitfieldExtract` de deslocamento; ver §3.6).
- Q vem da LDS: `Qs[6][256]` f32 = **6 KiB**, escalado por `scale·log2e` na entrada. As 8 lanes de uma mesma posição leem endereços diferentes; lanes de posições diferentes leem o mesmo endereço (broadcast, sem conflito de banco).
- Produto: 6 acumuladores (1 por cabeça Q) × 32 dims: byte → float com `v_cvt_f32_ubyte*` sobre o valor com sinal corrigido (`(x ^ 0x80808080)` e subtrai 128·soma, ou `bitfieldExtract` com sinal → `v_bfe_i32` + `v_cvt_f32_i32`), FMA FP32.
- Redução das 8 lanes: XOR 1, 2, 4 com DPP `quad_perm` + `row_shr` ou `ds_swizzle_b32` (dentro do grupo de 32, §7.3: OK). Escala do bloco aplicada **depois** da redução de 32 dims (1 mul por bloco, não 32).
- Lane `b == 0` grava `Ps[6][64]` f32 na LDS (1,5 KiB).
- **VGPR da fase:** 8 dados + 6 acumuladores + 4-6 temporários + endereços ≈ **24-28**.

### 3.3 Softmax online (por tile)

- 6 cabeças × 64 scores: lane `l` lê `Ps[h][l]` para h = 0..5; max e soma por cabeça com redução de 64 lanes (XOR 1..16 por DPP/`ds_swizzle`, estágio 32 por `v_readlane` 31/63 ou `ds_bpermute`). Resultado uniforme na wave (`readFirstInvocation` → SGPR).
- `m_new = max(m, max_tile)`, `alpha = exp2(m - m_new)`, `p = exp2(s - m_new)` regravado em `Ps`, `l = l·alpha + Σp`.
- `m[6]`, `l[6]`, `alpha[6]` são uniformes → **SGPR**, não VGPR.
- Máscara/posição causal embutida aqui (score = −inf fora de `[0, kv_len)` do split); sem `mask_opt`.

### 3.4 Fase PV - 4 dims por lane

- Lane `l` dona das dims `4l..4l+3` de V para as 6 cabeças: `O[6][4]` = **24 VGPR** (o maior bloco do kernel).
- Para cada posição t do tile: a wave lê a linha V q8_0 (272 B: os 8 blocos; lane `l` lê os 4 bytes `l&7` do bloco `l>>3` + a escala do bloco, que é a mesma para 8 lanes → leitura coalescida, ~1 transação de 256 B + escalas); `v = scale · float(byte)`; `O[h][k] = O[h][k]·alpha[h]` (só uma vez por tile) e depois `O[h][k] += Ps[h][t] · v[k]` (Ps em broadcast da LDS).
- 24 FMA por posição por lane; 64 posições por tile.
- **VGPR da fase:** 24 (O) + 4 (v) + 2 (escala, byte cru) + endereço/contadores ≈ **34-38**.

### 3.5 Orçamento

| Recurso | Valor | Comentário |
|---|---|---|
| VGPR | **≤ 48 meta (6 waves/SIMD com ≤ 40; 5 com ≤ 48); teto contratual 64** | máximo vivo = fase PV ≈ 38 [E]; `[[dont_unroll]]` no laço de posições, desenrolar só ×2 |
| SGPR | ≤ 64 | m/l/alpha das 6 cabeças + bases |
| LDS | Qs 6 KiB + Ps 1,5 KiB = **7,5 KiB/WG** | 8 WG/CU pelo LDS; a ocupação fica limitada por VGPR |
| scratch | **0** (gate) | |
| Ocupação | 5-6 waves/SIMD [E] contra 1 hoje | é daqui que vem o ganho |

### 3.6 Leitura q8_0 alinhada

O bloco q8_0 tem 34 B (não múltiplo de 4). Duas opções, em ordem:

1. **Leitura `u16` + montagem** (buffer `uint16_t`, `16-bit storage` existe no RADV gfx8 [verificar em F0]): 17 leituras `u16` por bloco; o ACO junta em `buffer_load_ushort`. Sem mudar o formato do KV.
2. **KV q8_0 "SoA" (1104, opcional):** escalas f16 num plano separado e bytes num plano de 32 B alinhados. Muda o layout do KV cache = decisão de arquitetura; só se o (1) ficar abaixo de 150 GB/s.

### 3.7 Split-K e combinação

- Partição **só em função de `kv_len`** (nunca de N): `split_len = max(256, roundup(kv_len / S, 64))` com `S = clamp(ceil(144 / (4·N)), 1, 64)` - alvo ~144 WGs (36 CUs × 4) [E, varrer no 1102]. Com isso o resultado para a mesma posição é igual em N=1 e N=2..4 (exigência do D-51/D-52).
- Cada WG grava a parcial `(m[6], l[6], O[6][256])` FP32 = 6 KiB + 48 B num buffer de scratch; ~144 × 6 KiB ≈ 0,9 MiB.
- **Combinação padrão (1101):** reaproveitar o `fa_split_k_reduce` atual (8 VGPR, 2 µs) ou um reduce novo 1 WG por (cabeça Q, token), 64 lanes × 4 dims, soma em **ordem fixa de s** (determinístico). Custa 1 dispatch extra (~3-4 µs com barreira).
- **Combinação fundida (1103, opcional):** "último a chegar combina" - cada WG faz `atomicAdd` num contador por (h, token) depois de `memoryBarrierBuffer()`; quem lê `S−1` combina. Sem *spin*, então §9.4 não se aplica, mas é protocolo atômico → **auditoria ISA de arquitetura antes de virar default** (`s_waitcnt vmcnt(0)` antes do atômico, `buffer_wbinvl1_vol` depois). Ordem de soma fixa (por s, não por chegada). Contador zerado pelo próprio combinador.
- Com `kv_len ≤ 256` (contexto curto): S = 1, sem combinação, saída direta.

### 3.8 Estimativa por token (27B, 16 camadas FA, KV q8_0) [E]

Bytes de KV por token = 16 × d × 2 176 B. Hoje: ~62 GB/s no contexto longo, 33 µs/camada no curto. v2: 150-180 GB/s de leitura + ~8 µs fixos por camada (2 dispatches).

| Contexto d | KV lido/token | Hoje (ms/token) | v2 (ms/token) | Ganho |
|---|---|---|---|---|
| 512 | 18 MB | ~0,53 (custo fixo) | ~0,20-0,25 | −0,3 ms (~+0,7% tg) |
| 4 096 | 143 MB | ~2,3 | ~0,95-1,1 | −1,2 a −1,4 ms (~+3%) |
| 16 384 | 570 MB | ~9,2 | ~3,3-3,9 | **−5,3 a −5,9 ms (~+12-14% tg a 16k)** |

No mini16 (4 camadas) o ganho esperado a 16k é ~−1,4 ms/token: 67,9 → ~74 t/s. **Gate mínimo para continuar: d16k ≥ +5% no mini.**

## 4. Patches (1100-1104)

| Nº | O quê | Dono | Gate |
|---|---|---|---|
| **1100** | `fa_dec_q8_w64.comp` (fases QK+softmax+PV, §3.1-3.6), sem split (S=1); env `GGML_VK_POLARIS_FA2=1` (default 0); só N=1..4, HSK=HSV=256, KV q8_0 e f16 (variante f16: mesma forma, leitura `f16vec4`) | - | VGPR ≤ 64 (meta 48), scratch 0; `test-backend-ops -o FLASH_ATTN_EXT` PASS; D-25 |
| **1101** | split-K (§3.7) + reduce em ordem fixa; tabela de S só por `kv_len` | - | invariância N=1 vs N=4 no hash da mesma posição; d4k/d16k ABBA |
| **1102** | varredura de alvo de WGs (72/144/288) e Bc (32/64) por env; escolha fixada no código | - | melhor d16k sem regredir d0 |
| **1103** | combinação fundida "último a chegar" (opcional) | - | sem ganho ≥ 0,3% em d4k → descarta |
| **1104** | KV q8_0 SoA (opcional) | - | só se 1100-1102 < 150 GB/s |

## 5. Numérica (D-25)

A ordem das somas muda (QK por 8 lanes × 32 dims, softmax por tile de 64, split por `kv_len`). Não é bit-exato contra o kernel atual. Gate D-25 contra o binário base: **greedy ≥ 29/30, |ΔPPL| ≤ 0,1%, KLD médio < 1e-4** (16 chunks, D-52), no 27B e com prompt longo (≥ 6k, para ter split > 1). `test-backend-ops` com a tolerância padrão do FA. `nonfinite == 0`.

## 6. Riscos

- O ACO pode desenrolar o laço de 64 posições e voltar a 100+ VGPR: usar `[[dont_unroll]]` e conferir no ISA antes de medir velocidade (falha rápida no job).
- Leitura `u16` lenta no gfx8: medir GB/s do kernel isolado (`GGML_VK_PERF_LOGGER`); se < 120 GB/s, ir para 1104.
- Contexto curto: com S=1 e 4 WGs × N, só 4-16 waves na GPU; o custo fixo pode não cair. Aceitável: o alvo é d ≥ 4k; d0 só não pode regredir (≥ −0,3%).
