> Nota de desenho do desenvolvimento, publicada como registro histórico. Números e estados são os da data do texto; alguns arquivos citados (jobs, relatórios, outras notas) não fazem parte deste repositório.

# GDN2 bit-exato: desenho normativo (patch 1007 v3)

Data: 2026-12-21
Evidência: ISA gfx803 offline na máquina de build (Mesa 26.0.3), dump `RADV_DEBUG=shaders` do job 210 (servidor, Mesa **26.2.4**), jobs 02b e 01b-210, perfil 03b.

## 1. Onde a ordem difere (original GDN_INPLACE × GDN2 16/1)

O original na RX 580 usa `LANES_PER_COLUMN = 8`, 16 linhas/lane e 8 colunas/WG. A lane `p` possui as linhas `8r+p`, com r = 0..15.

| Grandeza | Original (ISA) | GDN2 16/1 (ISA) | Exato? |
|---|---|---|---|
| `gs = g·s`, `s' = gs + k·δ`, `δ = (v−kv)·β`, `exp(g)`, `·scale` | `v_mul`/`v_mac`/`v_sub` por elemento | idem | sim (δ só se o kv for igual) |
| `kv = Σ gs·k` | por lane: `v_mul` (r=0), depois `v_mac` em série r = 1..15. *Cluster-8*: `quad_perm[1,0,3,2]` → `quad_perm[2,3,0,1]` → `row_half_mirror` sobre p | linhas 4l..4l+3 e 64+4l..+3 por lane; `dot(vec4)` em ordem inversa (w,z,y,x); soma dos 2 vec4; *cluster-16* (+`row_mirror`) | **não** |
| `attn = Σ s'·q` | idem ao kv | idem ao kv do GDN2 | **não** |
| L2 q/k, sigmoid β, softplus | fora do kernel | fora do kernel | sim |

**Invariante:** o ACO do gfx8 não emite FMA fundido (`v_fma_f32 = 0` nos ISAs offline e no dump do servidor). `v_mac`/`v_mad` são MAD não fundido com *flush* de denormais, iguais a `mul` + `add`. Portanto qualquer remapeamento por elemento é exato; só a partição e a ordem das somas importam.

**De onde vem o ganho** (µs do 02b × ACO offline):

| Config | lanes/col × col/WG | VGPR | waves | µs |
|---|---|---:|---:|---:|
| original | 8 × 8 | 64 | 4 | 61,0 |
| L8_N1 (vec4) | 8 × 8 | 64 | 4 | 57,0 |
| L16_N2 | 16 × 8 | 48 | 5 | 58,6 |
| L32_N1 | 32 × 2 | 32 | 8 | 54,7 |
| **L16_N1** | **16 × 4** | **32** | **8** | **46,9** |

O vec4 vale só ~7%. O resto vem da forma 16 lanes × 8 linhas com 8 waves e redução intra-row. (O `in_use=0` do 02b era detector quebrado.)

## 2. Desenho B (normativo)

**Mapeamento.** WG = 64 = 1 wave; 4 colunas/WG; grid `{H, n_seqs, 32}`.
- `li = sid % 16`, `h = li / 8`, `p = li % 8`, `col = z*4 + sid/16`.
- A lane possui as linhas `64h + p + 8·jj`, com jj = 0..7. Isso é exatamente o `r = 8h + jj` da lane `p` do original.

```glsl
float a = 0.0;                                   // r = 0..7 a partir de zero (válido em h == 0)
[[unroll]] for (uint jj = 0; jj < 8; jj++) a += g_val * s[jj] * k_reg[jj];
float b = subgroupShuffleXor(a, 8u);             // h == 1 recebe o parcial do mesmo p
[[unroll]] for (uint jj = 0; jj < 8; jj++) b += g_val * s[jj] * k_reg[jj];   // r = 8..15
float kv = subgroupClusteredAdd(b, 8u);          // cluster 16c+8..16c+15 = p 0..7
const float kv_x = subgroupShuffleXor(kv, 8u);  kv = (h == 1u) ? kv : kv_x;
const float delta = (v_val - kv) * beta_val;
[[unroll]] for (uint jj = 0; jj < 8; jj++) s[jj] = g_val * s[jj] + k_reg[jj] * delta;
// attn: as mesmas 2 cadeias com s[jj] * q_reg[jj], subgroupClusteredAdd(d, 8u); a lane li == 8 grava attn * scale
```

**Protótipo compilado** (build): **VGPR 32, 8 waves/SIMD, scratch 0, LDS 0**. O ISA mostra:
- a cadeia do original cortada em r = 8: `v_mul` + 7 `v_mad`/`v_mac`, depois `v_add_f32 … row_ror:8` + 7 `v_mac`;
- a mesma árvore *cluster-8* do original;
- o kv propagado via `row_ror:8`.

**Projeção:** 49–52 µs/dispatch, ou seja, 65–85% do ganho do GDN2, **bit-exato**.

**Regras**
- **B1.** Loads e stores em `float` (sem vec4), em `base + col*128 + 64h + p + 8*jj`, para estado, q/k, snapshots K>1 e escrita final. A mesma lane lê e grava o mesmo elemento (invariante do 1001).
- **B2.** Bindings e push constants iguais aos do `gated_delta_net_f32_ip`.
- **B3.** O B **substitui** `pipeline_gated_delta_net_ip[3][0]` (S_v=128, KDA=0) em AMD_GCN com subgroup 64 e `subgroup_clustered`.
  - Valem os predicados do scan in-place, mais `out_rel % (S_v·S_v) == 0`.
  - Não há limite de `n_tokens` nem exigência de alinhamento de 16 B: o B cobre decode, MTP (qualquer K) **e prefill** (ub=512).
  - Saem as envs `_LANES`/`_NC`. Fica `GGML_VK_POLARIS_GDN2=0` como A/B.
- **B4.** Expressões copiadas literalmente do original, inclusive os `0.0 +` iniciais. Sem `precise`, sem mudança de *float controls*, sem reassociação.
- **B5. ISA**, no offline **e** no servidor (`RADV_DEBUG=shaders`, porque o driver lá é 26.2.4): VGPR ≤ 40, scratch 0, waves ≥ 8, `v_fma_f32 = 0`, e o padrão de instruções descrito acima.

**Aceitação bit a bit.** O `test-backend-ops` não serve: compara com a CPU por NMSE, e o GDN2 passou 92/92 e ainda assim divergiu.
- **T1.** Greedy 30×256, B × `GDN2=0`: 30/30.
- **T2.** Vulkan × Vulkan: em cada config, salvar o slot do llama-server (`--slot-save-path`) após 256 tokens greedy, com os 48 estados recorrentes + KV. Rodar `cmp` entre os arquivos: 0 bytes diferentes.
- **T3.** `llama-perplexity -ub 1` e `-ub 3` (formas de decode), além do `ub` padrão (prefill), com `--kl-divergence-base` de `GDN2=0`: KLD = 0 e *same top p* 100%.
- **T4.** MTP n=2: texto, `draft_n` e `accepted` idênticos.
- **T5.** pp512 e pp2048 sem regressão (o B tem 32 WGs/cabeça contra 16 no original).
- **Novo caso no `test-backend-ops`:** `neq1=16` com H=48, e q/k como *views* com offset dentro do tensor conjunto L2.

**Fallback C** (só se B > 52 µs): *staging* do vec4 na LDS, com a aritmética do B (exatidão automática).
- Global `dwordx4` → LDS: layout `c·144 + (row<64 ? row : row+8)` floats, sem conflito de banco.
- LDS → `ds_read_b32` no mapeamento B; o *store* faz o inverso.
- 2304 B/WG → 7 waves/SIMD. Ganho esperado: −2 a −3 µs.

**Se nada for exato:** só GDN2 com, medido em `-ub 1`, ΔPPL ≤ 0,05%, KLD ≤ 1e-5, *same top p* ≥ 99,5% e `parity_full`. O preço da exatidão (B × GDN2) é de 0,1–0,25 ms/token.

## 3. MTP n=2 sem ganho (18,99 → 19,01)

1. **O 210 não mostra o gate no modelo.**
   - A linha `gate … ntok=1 K=1` é do `test-backend-ops` (geometria do teste: `sq2=6144`).
   - O llama-bench e o servidor engoliam o `GGML_LOG_INFO`.
   - Os binários com `fprintf` são das 14:02, depois do job.
2. **Conta esperada.**
   - ~400 verificações × 48 dispatches (n=3, K=3: 3 MiB lidos + 9 MiB de snapshots por camada) × Δ de 14–30 µs ≈ 0,3–0,6 s em 53,9 s, ou seja, **+0,5–1,1%** (há uma verificação a cada ~2,4 tokens).
   - Os deltas por prompt foram de ±0,7%: o run não distingue "não despachou" de "ganhou pouco".
3. **Gate estático na geometria real:** deve passar em tudo.
   - K = n_rs_seq+1 = 3 e ntok de 1 a 3.
   - q/k são *views* do L2 conjunto, com strides múltiplos de 4.
   - `neq1=16` é suportado.
   - *Misalign* 0 (RADV = 4 B).
   - `out_rel = kv_head·D` e `slot_stride = mem_size·D`.
4. **Ajuste:** o B cobre ntok 2..4 e K 2..4 sem predicado próprio, porque ele é o pipeline in-place. Esperado: +0,5–1% no MTP n=2.
   - **Job diagnóstico:** llama-server MTP n=2 com `GGML_VK_POLARIS_GDN2_DEBUG=1`, stderr capturado e `GGML_VK_PERF_LOGGER=1` + `parse_perf.py`.
   - Comparar µs/dispatch do GDN nos grafos "T n=3" com `GDN2=0`, GDN2 e B; no e2e, 3 repetições alternadas.

## 4. Outras alavancas no GDN decode

| Alavanca | ms/token | Veredito |
|---|---|---|
| **Prólogo fundido**, 1 dispatch/camada: GET_ROWS + CONT + CONCAT + SSM_CONV/SiLU + CPY do conv-state, L2(q,k), sigmoid(β), softplus·A. Hoje ≈ 1,9–2,0 ms em ~8×48 dispatches (03b). | **−1,0 a −1,5** | Próximo, depois do B. |
| Estado S em LDS persistente entre tokens | — | Impossível: 144 MiB contra 2,25 MiB de LDS total, e a LDS não sobrevive ao dispatch. O possível (estado em registradores pelos n tokens de um dispatch) já ocorre na verificação MTP. |
| Piso de banda (o GDN2 já roda a 134 GB/s) | ≤ 0,35 | Medir um kernel de controle (3+3 MiB in-place, mesmo grid). Se der ~40 µs, sobra só o C. |

Ficam abaixo de 0,5 ms ou são inviáveis:
- o prólogo **dentro** do GDN (q/k normalizados para 32 WGs/cabeça; conv-state com *race* entre WGs);
- `norm_gated` no epílogo (RMS espalhada por 32 WGs; vai para o 1008/N2);
- layout de S (já contíguo) e estado f16 (proibido);
- sobreposição com o GEMV `z` (≤ 0,3 ms).

**Regras do prólogo** (o casamento de padrão do grafo é aprovado na revisão antes do código):
- conv `dot(vec4(x), vec4(w))` na ordem do `ssm_conv.comp`;
- SiLU, sigmoid e softplus com o texto exato dos shaders de origem;
- L2 com o par intra-lane (i, i+64) e depois *butterfly* XOR 32→1. Isso reproduz a árvore do `l2_norm.comp` (BLOCK 512; os níveis 256 e 128 somam zeros), com `scale = 1/max(sqrt(sum), eps)`;
- conv-state in-place com **uma thread por canal** (argumento de `gdn-snapshots.md` §4); K>1 como no 1002;
- aceitação T1–T5.

## 5. Orçamento, revisão e ordem

- **Orçamento:** B com VGPR 32, scratch 0, 8 waves. C com VGPR ≤ 40, LDS 2304 B, 7 waves. Prólogo com WG 64, VGPR ≤ 40, scratch 0.
- **Revisão:**
  - **#1:** obsoleto (mapeamento fixo; comprovar no ISA).
  - **#2** (`out_rel` alinhado ao plano): válido; aplicar também ao shader escalar.
  - **#3:** comentário.
  - **#4:** resolvido por este desenho.
  - **#5–#7:** corrigidos só na árvore **não commitada** do servidor; commitar antes do patch.
- **Ordem:**
  1. B (1 job: ISA, T1–T5, perf logger): tg +0,8–1,0%.
  2. Diagnóstico MTP.
  3. Prólogo.
  4. C, se preciso.
- **Expectativa com 1 + 3:** tg 16,52 → **~17,0–17,1 t/s**, com a saída idêntica.
