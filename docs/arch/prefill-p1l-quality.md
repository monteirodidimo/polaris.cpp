> Nota de desenho do desenvolvimento, publicada como registro histórico. Números e estados são os da data do texto; alguns arquivos citados (jobs, relatórios, outras notas) não fazem parte deste repositório.

# P1-L com qualidade de fp32: ativação int16 com escala pela norma L1 ("L16")

>  **Data:** 2026-12-22 · **Escopo:** a GEMM de prefill P1-L (1064, `GGML_VK_POLARIS_PF_INT8=lut`) do Bonsai 2.5 27B PTQ1_0. Pedido do D-46: achar uma variante com qualidade de fp32 que mantenha a velocidade.
> **Base:** `prefill-ternary-lut.md` (D-43, P1-L, M-L G = 1,40), `prefill-p1-gemm.md` §4 (P1-S, D-25b), `prefill-epilogue-1060.md` (emissores Q8), patches 1044/1064, `tests/kernel/test_p1_s8_vk.cpp`.
> **Legenda:** **[M]** medido · **[A]** ACO offline (Mesa 26.0.3 + drm-shim polaris10 na máquina de build; o servidor roda 26.2.4, conte ±8 VGPR) · **[P]** provado · **[E]** estimado.
> **Nenhum job de GPU foi escrito nem enfileirado.** Tudo aqui roda só em CPU, na máquina de build.

## 0. Resumo

1. **Achado: a P1-L aceita ativação int16 sem mudar o laço quente.**
   - A soma do par empacotado (int16×2 linear) só precisa caber em 16 bits **no fim** de cada unidade de descarga. As somas intermediárias são módulo 2³².
   - Para qualquer peso ternário vale |Σ w·q| ≤ Σ |q|. Logo basta escolher a escala de cada (token, bloco) pela **norma L1** do bloco, e não pelo máximo: `Δ = L1 / (32767 − n/2 − 16)`.
   - Assim `q = round(y/Δ)` vira um int16 com **Σ|q| ≤ 32767 garantido** [P]. A conta inteira continua exata para **qualquer** linha de pesos.
   - Tabelas 27+9, leituras de LDS, somas e epílogo continuam iguais. Mudam só o preparo de Y e uma linha da montagem das tabelas.
2. **Erro por GEMM (27B real, 512 tokens de prefill, 64 camadas) [M]:**
   - **int8/128 de hoje:** NMSE 0,7–3,4e-5.
   - **L16 com 1 descarga por bloco ("F1"):** ~40× menor (1,6–8,3e-7).
   - **L16 com 2 descargas ("F2", uma por estágio):** ~140× menor (0,45–2,4e-7).
   - O piso do fp32 (só trocar a ordem da soma) fica em ~1e-13.
3. **Ponta a ponta (KLD contra o caminho fp32, 27B, 4×512, ub512, harness de CPU) [M]:** tabela no §3.
   - **int8 de hoje:** KLD médio **8,2e-5**, top-1 igual em 99,0%. Passa raspando no limite do D-25 (1e-4).
   - **L16-F1:** **2,9e-6** (~28× menor), top-1 igual em **100%**.
   - **L16-F2:** **1,4e-6** (~57× menor), top-1 igual em 100%.
   - **Piso da própria medida:** 0,75e-6. É só a ordem de soma fp32 trocada; o KLD do `llama-perplexity` guarda a base em uint16.
     - Descontado o piso: **F1 ≈ 2,2e-6** e **F2 ≈ 0,7e-6**.
   - **Referência CPU da PrismML** (`ptq1_0 × q8_0`, ativação q8_0 por 32): KLD **5,6e-5**, top-1 igual em 99,6%.
     - O int8 de hoje fica no mesmo nível do runtime de referência.
     - O L16 fica **~20× (F1) a ~40× (F2) mais perto do fp32** que o próprio CPU da PrismML.
4. **Custo [A]:**
   - **L16-F1:** 64 VGPR, 4 waves e LDS idêntica; VALU estático **−2%** (a montagem perde a máscara). Velocidade = a da P1-L.
   - **L16-F2:** 64 VGPR e 4 waves, **+5,6% de VALU estático**. Estimativa **−2 a −4%** na GEMM.
   - **F3/F4 (3–4 descargas) estão descartadas:** o ACO vai a 128 VGPR, ou seja 2 waves.
5. **Recomendação: patch 1069 = P1-L16, com F2 como padrão (preferência do usuário, D-48) e F1 compilado como reserva.**
   - **F2:** KLD ~0,7e-6 acima do piso, com a cauda igual à do fp32 nesta medida. Fica **~14× abaixo** do gate do D-48 (1e-5) e ~140× abaixo do D-25. Custa −2 a −4% na GEMM [E].
   - **F1:** custo zero e KLD ~2,2e-6 acima do piso (~5× abaixo do gate do D-48). Vira o padrão só se o microbench do F2 passar de −4%.
   - **Com isso a P1-L sai do *stand-by* pelo critério D-25 normal** (KLD < 1e-4, ΔPPL ≤ 0,1%, greedy ≥ 29/30), **sem precisar do D-25b** nem dos benchmarks da PrismML.
   - A P1-L int8 (1064) e a P1-S (1044) viram referência e microbench; não vão para o padrão.
6. **O que não serve (números no §2):**
   - 2 planos int8 (hi/lo): qualidade de fp32, mas dobra as leituras de LDS e fica na velocidade da P1-F, que já é bit-exata.
   - Escala por 32: ganho de só 1,4×.
   - Arredondamento estocástico e realimentação de erro: o erro **dobra**.
   - Recorte ótimo do int8: ganho 1,0×.
   - Outliers em fp32: 1,5×.
   - Termo de correção pela média do resíduo × Σw: remove 1/128 do erro.
7. **Consequências:**
   - A P1-S (SWAR, 1044) não aceita int16 (os campos u16 do `v_mad_u32_u24` estouram). Ela fica como referência int8 e sai do caminho principal.
   - O gate "hash L = S" do 1064 deixa de valer. Ele é trocado por "bit-exato com o modelo C++" no lavapipe (§5).
   - O formato do `yq` continua com 2 B por elemento, e o contrato do emissor do 1060 muda (§5.4).

## 1. Por que o int8 perde precisão e onde está a folga

### 1.1 O orçamento de exatidão da P1-L

- **Acumulador:** um `uint` por par de tokens, `acc = F₀ + 65536·F₁ (mod 2³²)`, com `F = Σ_k w_k·q_k` sobre uma **unidade de descarga** (hoje o bloco de 128).
- **Extração (`pf8_flush`):** `F₀ = sext16(acc)` e `F₁ = (acc − F₀) >> 16`. Ela é exata **se e só se** F₀ e F₁ ∈ [−32768, 32767].
- **Linearidade:** tabelas, somas e estouros intermediários são todos módulo 2³². Só o valor **final** de cada unidade precisa caber em 16 bits.
- **Limite usado no int8:** |F| ≤ 128·127 = 16 256. Esse é o pior caso com |q| ≤ 127 em todos os elementos. Ele usa só metade do campo, e a escala vem do **máximo** do bloco.

### 1.2 A troca: escala pela L1

- **Cota exata para qualquer ternário:** |Σ w·q| ≤ Σ|w|·|q| ≤ Σ|q|. Ela é justa: é atingida com w = sinal(q).
- **Escolha:** `Δ = max_u L1_u / (32767 − n_u/2 − m)`, com `L1_u = Σ_{k∈u} |y_k|`, n_u = elementos da unidade u e margem m = 16.
  - Com `q = roundEven(y·(1/Δ))`, vale Σ_u|q| ≤ L1_u/Δ + n_u/2 ≤ 32767 − m.
  - O arredondamento fp32 de `1/Δ`, do produto e da soma de L1 desloca isso em < 1. A margem de 16 cobre com sobra, e o pós-cheque inteiro do §5.1 fecha a questão.
  - **Medido [M]:** com margem 1, o maior Σ|q| visto no 27B inteiro foi **32 763**; nunca passou de 32 767.
- **Ganho esperado por bloco:** o passo cai de `amax/127` para `L1/32700`. A razão dos NMSE é `(258·amax/L1)²`.
  - Ativação pós-Hadamard típica do 27B (medida em 7 tensores): amax/σ ≈ 2,7, L1/σ ≈ 103, curtose ≈ 2,8, ou seja quase gaussiana.
  - Daí **(258·2,7/103)² ≈ 46×**. Medido: **37× (média geométrica)**.
  - Onde há *outliers* (amax/σ maior), o ganho é maior. No bloco quase plano da camada 0 (`attn_qkv`, amax/σ = 1,3), o ganho é menor (~9×).
- **Folga real:** o maior |F| visto em 512 linhas × 512 tokens foi 14 600–20 000, de um teto de 32 767. A cota L1 fica só ~2× acima do pior caso real.
  - Uma escala "estatística" ganharia no máximo ~4× de NMSE, com risco de estouro catastrófico. Rejeitada.

### 1.3 Mais descargas por bloco

- O passo é proporcional a n_u: com unidades menores, a mesma garantia aceita um Δ menor. O ganho no NMSE é ~(128/n_u)².
- **Ordem dos elementos no bloco PTQ1_0:** o byte b cobre os k abaixo (`dequantize_row_ptq1_0`). Por isso as unidades seguem os **bytes** e **não são faixas contíguas de k**.

  | Bytes | Elementos k |
  |---|---|
  | `qs[0..15]` | 16i + b |
  | `qs[16..23]` | 80 + 8i + (b − 16) |
  | `qh[h]` | 120 + 2i + h |

| Variante | Unidades (bytes) | n_u | Ganho sobre F1 [M] | Custo [A] |
|---|---|---|--:|---|
| **F1** | 0–25 | 128 | 1× | nenhum |
| **F2** | 0–11 (estágio 0) / 12–25 (estágio 1) | 60 / 68 | **3,5×** | +1 descarga por bloco: +53 VALU estático (+5,6%), 64 VGPR |
| F3 | 0–7 / 8–15 / 16–25 | 40 / 40 / 48 | 7× | **128 VGPR, 2 waves**: descartada |
| F4 | 0–5 / 6–11 / 12–17 / 18–25 | 30 / 30 / 30 / 38 | 11× | ≥ F3: descartada |
| F7 | uma palavra de peso (4 bytes) | 20 (8 no `qh`) | 28× | +6 descargas (~+40% VALU): descartada |

**Mapa normativo da unidade do elemento k (F2):** `byte(k) = k < 80 ? k & 15 : (k < 120 ? 16 + ((k − 80) & 7) : 24 + ((k − 120) & 1))` e `u(k) = byte(k) ≥ 12`. Isso dá n₀ = 60 e n₁ = 68.

## 2. Variantes avaliadas: modelo de erro e medida por GEMM

### 2.1 Método

- **Harness de CPU:** o fork compilado só para CPU, com `ggml-cpu.c` interceptando toda `MUL_MAT` PTQ1_0 com `ne11 ≥ 9` (a mesma rota de prefill da GPU).
  - Os pesos ternários são decodificados exatos (`d·t`).
  - A ativação passa por uma quantização simulada por (token, bloco), a do modo escolhido.
  - A GEMM é fp32 com FMA.
  - Modo 0 = o caminho fp32 (a referência).
- **Diagnóstico por GEMM:** a cada `MUL_MAT`, 1 linha a cada 61 é recalculada com todos os modos e comparada com o fp32. A saída é o NMSE por (camada, classe de tensor).
- **Dados:** 27B, 1 *chunk* de 512 tokens do `ppl.txt` da fila (o mesmo dos jobs), 401 GEMMs.

### 2.2 NMSE por classe de tensor, 64 camadas [M]

| Classe | int8/128 (hoje) | int9/128 | **L16-F1** | **L16-F2** | L16-F3 | 2 planos | int8/32 | fp32 (ordem trocada) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `attn_qkv` | 1,38e-5 | 3,42e-6 | **3,25e-7** | **9,46e-8** | 4,78e-8 | 2,09e-10 | 9,67e-6 | 1,2e-13 |
| `attn_gate` | 8,76e-6 | 2,17e-6 | **2,08e-7** | **6,05e-8** | 3,06e-8 | 1,33e-10 | 6,15e-6 | 8,6e-14 |
| `ssm_out` | 3,43e-5 | 8,53e-6 | **8,34e-7** | **2,42e-7** | 1,21e-7 | 5,18e-10 | 2,41e-5 | 3,1e-13 |
| `ffn_gate` | 1,10e-5 | 2,71e-6 | **2,16e-7** | **6,26e-8** | 3,15e-8 | 1,66e-10 | 7,51e-6 | 9,0e-14 |
| `ffn_up` | 2,63e-5 | 6,52e-6 | **5,20e-7** | **1,51e-7** | 7,61e-8 | 3,99e-10 | 1,81e-5 | 1,8e-13 |
| `ffn_down` | 2,56e-5 | 6,39e-6 | **6,50e-7** | **1,87e-7** | 9,34e-8 | 3,89e-10 | 1,82e-5 | 7,0e-13 |
| `attn_q` | 7,01e-6 | 1,74e-6 | **2,24e-7** | **6,49e-8** | 3,25e-8 | 1,06e-10 | 5,02e-6 | 8,3e-14 |
| `attn_k` | 1,50e-5 | 3,70e-6 | **4,64e-7** | **1,35e-7** | 6,74e-8 | 2,25e-10 | 1,07e-5 | 1,4e-13 |
| `attn_v` | 2,01e-5 | 4,99e-6 | **5,27e-7** | **1,51e-7** | 7,63e-8 | 3,08e-10 | 1,41e-5 | 1,6e-13 |
| `attn_output` | 3,31e-5 | 8,15e-6 | **6,72e-7** | **1,92e-7** | 9,79e-8 | 4,98e-10 | 2,30e-5 | 2,7e-13 |
| `output` (cabeça) | 7,92e-6 | 1,98e-6 | **1,58e-7** | **4,55e-8** | 2,31e-8 | 1,22e-10 | 5,49e-6 | 7,7e-14 |

- **O pior ponto** é a `ssm_out` da camada 0, que tem *outliers*: int8 7,5e-5, F1 7,6e-6, F2 2,2e-6.
- **Por camada,** o padrão é o mesmo da tabela: F1 fica 30–50× e F2 120–160× abaixo do int8 em todas as camadas.
- **Por que o NMSE medido fica abaixo do modelo "ruído branco":** pelo modelo (Δ/σ)²/12, o int8 daria ~6e-5. Os pesos treinados se alinham à estrutura da ativação e aumentam o sinal. As **razões** entre as variantes seguem o modelo: F1/int8 previsto 46×, medido 37×; F2/F1 previsto 3,5×, medido 3,5×.

### 2.3 As outras ideias do pedido [M] (7 tensores das camadas 0, 32 e 63, e cabeça; NMSE em média geométrica)

| Ideia | NMSE | × int8 | Por que não serve |
|---|--:|--:|---|
| int8/128 RTN (hoje) | 2,57e-5 | 1 | — |
| Arredondamento estocástico | 5,15e-5 | **0,5** | Sem viés, mas a variância dobra (Δ²/6 contra Δ²/12). O RTN já não tem viés com entrada contínua |
| Realimentação de erro (sigma-delta em k) | 5,12e-5 | **0,5** | Molda o ruído para alta frequência, e pesos ternários aleatórios não filtram nada. O erro vira Σ(w_k − w_{k+1})·u_k: variância 2× |
| Recorte ótimo do int8 (busca de c·amax) | 2,57e-5 | 1,0 | Bloco de 128 quase gaussiano tem amax ≈ 2,7σ, abaixo do recorte ótimo. A busca escolhe c = 1 |
| Escala por 32 (int8/32, granularidade do Q8_0) | 1,83e-5 | 1,4 | O amax de 32 elementos é só ~15% menor. E o epílogo fica 4× maior (P1-S32: −11%) |
| *Outliers*: top-2 do bloco em fp32 | 1,79e-5 | 1,4 | Pouca cauda depois da Hadamard. O caminho esparso custa ~160 VALU por bloco (+25%) |
| int9/128 (amax/255) | 6,38e-6 | 4 | Grátis na P1-L, mas é um caso particular do L16 com o limite do pior caso |
| Correção pela média do resíduo (ē·Σw por bloco) | — | ~1,008 [P] | Σw é conhecida, mas o termo só remove a componente DC do erro. A variância dela é Δ²/(12·128), ou seja 1/128 da energia do erro |
| **L16-F1** | **6,9e-7** | **37** | — |
| **L16-F2** | **2,0e-7** | **130** | — |
| 2 planos int8 (hi/lo) | 3,9e-10 | 66 000 | Qualidade de fp32, mas o par passa a ser (hi, lo) do **mesmo** token: 2× as leituras de LDS por token, que são o gargalo. A GEMM dobra e o pp512 cai para ~82, o nível da P1-F, que já é bit-exata com o `pf` |
| int32 por *dword* (1 token por palavra, ~24 bits) | ~fp32 | — | O mesmo custo dos 2 planos (variante 6 do `prefill-ternary-lut.md` §3.3) |

## 3. Ponta a ponta: KLD contra o caminho fp32 (27B, 4×512, ub512) [M]

- **Harness de CPU** (§2.1) com `--kl-divergence`. A base é o modo 0 (fp32), com o mesmo texto e os mesmos parâmetros do passo 4 do job `00zdg-890`.
- Só as GEMMs PTQ1_0 de prefill mudam entre os braços. O resto (GDN, atenção, normas, cabeça CPU) é idêntico.
- **Inclui a cabeça `output` em int.** No servidor, só o último token passa pela cabeça, e ele vai pela GEMV com `ne11 = 1`. Então a medida é **conservadora**.

| Braço (só as GEMMs PTQ1_0 de prefill mudam) | KLD médio | Mediana | p99 | Máximo | PPL(Q)/PPL(base) | RMS Δp | Top-1 igual |
|---|--:|--:|--:|--:|--:|--:|--:|
| fp32, ordem da soma invertida (**piso da medida**) | 7,5e-7 ± 4,2e-7 | 1,1e-8 | 4,1e-5 | 5,2e-5 | 1,000003 | 0,001% | 100% |
| **int8/128 (P1-S/P1-L de hoje)** | **8,2e-5** ± 0,5e-5 | 3,8e-5 | 6,3e-4 | 2,7e-3 | 1,000125 ± 0,00042 | 0,243% | **99,02%** |
| **L16-F1** | **2,9e-6** ± 0,5e-6 | 7,4e-7 | 5,0e-5 | 8,0e-5 | 0,999954 ± 0,00007 | 0,039% | **100%** |
| **L16-F2** | **1,4e-6** ± 0,4e-6 | 3,2e-7 | 4,1e-5 | 5,4e-5 | 1,000057 ± 0,00004 | 0,023% | **100%** |
| 2 planos int8 (qualidade de fp32, velocidade da P1-F) | 7,6e-7 ± 4,2e-7 | 3,8e-8 | 4,0e-5 | 5,1e-5 | 1,000001 | 0,002% | 100% |
| CPU da PrismML (`ptq1_0 × q8_0`, = base do D-25b) | 5,6e-5 ± 0,3e-5 | 2,5e-5 | 5,2e-4 | 1,1e-3 | 1,000520 ± 0,00035 | 0,211% | 99,61% |

**Leitura:**
- **O piso da medida é ~0,75e-6.** Trocar só a ordem da soma fp32 nas GEMMs (NMSE ~1e-13) já dá esse KLD médio.
  - Ele não vem dos logits (o RMS Δp é 0,001%). Vem do `llama-perplexity`, que guarda a base em uint16 por token, e ~1% dos tokens fica com ~4e-5.
  - Abaixo de ~1e-6, o KLD médio não separa variantes. A **mediana** e o **RMS Δp** separam.
- **int8 de hoje:**
  - KLD 8,2e-5: passa o D-25 (< 1e-4) **com só 18% de folga**. É por isso que o D-46 o pôs em *stand-by*.
  - O top-1 muda em 1% dos tokens, e o pior token chega a 2,7e-3.
- **L16-F1:**
  - KLD 28× menor (mediana 51× menor). Descontado o piso: **~2,2e-6**.
  - Top-1 idêntico em 100% dos 1024 tokens avaliados; ΔPPL −0,005% ± 0,007%, ou seja zero.
  - O pior token (8e-5) é o mesmo nível do p99 do piso.
- **L16-F2:**
  - Mais 2× sobre o F1 (mediana 3,2e-7).
  - A cauda (p99/máximo) já é a do piso, ou seja indistinguível do fp32 nesta medida.
- **2 planos int8:** igual ao piso (mediana 3,8e-8). Ou seja, é fp32 na prática, mas com o custo de LDS da P1-F (§2). Ele confirma que o harness separa bem.
- **CPU da PrismML:**
  - KLD 5,6e-5 e top-1 99,6%. É a referência do D-25b, e o int8 da P1-L (8,2e-5) fica só 1,5× acima dela.
  - O L16-F2 fica 39× abaixo dela, e o F1 19× abaixo.
- **Erro por GEMM × KLD:** a razão int8/F1 é 37× no NMSE por GEMM e 28× no KLD (51× na mediana). O ruído das GEMMs se propaga de forma ~linear em energia até os logits. Não há amplificação caótica.

## 4. Velocidade [A][E]

| Kernel | VGPR | Waves | LDS | VALU estático | Leituras de LDS (`ds_read2_b32`) | Estimativa na GEMM |
|---|--:|--:|--:|--:|--:|---|
| P1-L int8 (1064, hoje) | 64 | 4 | 32 256 | 957 | 208 | G = 1,40 sobre a P1-S [M, M-L] |
| **L16-F1** | 64 | 4 | 32 256 | **939** | 208 | **= P1-L** (0 a +1%) |
| **L16-F2** | 64 | 4 | 32 256 | **992** | 208 | **−2 a −4%** (VALU/LDS ≈ 0,95 → ~1,0) |
| L16-F3 | **128** | **2** | 32 256 | 995 | 208 | Descartada (precisaria reestruturar) |

- **Arquivos:** `l16.comp` = `ptq1_0_pf_l8.comp` com `-DL16=1 -DFLUSHU=1|2|3` (§5.2).
- **Preparo `yq16`:** o mesmo custo do `yq`. Ele faz 1 leitura e 1 gravação por elemento, com as 2 reduções de L1 (F2) e a soma inteira do pós-cheque no lugar do `max` e da soma de hoje.
- **pp512 esperado:** com F1, igual ao da P1-L (~150–160 no clock térmico [E], ainda sem número fim a fim). Com F2, ~3% abaixo (~145–155). A P1-F fp32 fica em ~85–95.

## 5. Especificação do patch 1069 (P1-L16)

| Item | Conteúdo |
|---|---|
| Env | `GGML_VK_POLARIS_PF_INT8=l16` (**F2**, padrão do 1069) e `=l16f1` (F1, reserva), padrão OFF até o gate do §6. Mantém `1` (P1-S) e `lut` (P1-L int8) |
| Numeração do harness (cuidado) | O `POLARIS_QV` do harness conta ao contrário: **`l16` (F2) ↔ `POLARIS_QV=4`** e **`l16f1` (F1) ↔ `POLARIS_QV=3`**. O modelo C++ e os números do §3 têm de ser casados por variante (F2/F1), nunca por número |
| Preparo | `ptq1_0_pf_yq.comp` com `-DL16=1` → SPV `ptq1_0_pf_yq16` (§5.1) |
| GEMM | `ptq1_0_pf_l8.comp` com `-DL16=1 -DFLUSHU=2` → SPV `ptq1_0_pf_l16` (modo `l16`); com `-DFLUSHU=1` → `ptq1_0_pf_l16f1` (modo `l16f1`) (§5.2) |
| Preparo por variante | O F1 e o F2 usam mapas de unidade diferentes, então o `yq16` também sai em duas versões (`-DFLUSHU=1|2`). O par GEMM/preparo **tem** de usar o mesmo `FLUSHU` (assert no host) |
| Host | Mesmo *tile* da P1-L (16 tokens × 512 linhas), mesmo *scratch* (`yq` com o mesmo tamanho; `yc` não é gravado nem lido), roteamento em `ggml_vk_ptq1_pf_try` |
| Gates offline | §5.3 |

### 5.1 Preparo `yq16` (normativo)

- **Mapa dos fios:** o mesmo do `yq` atual (1 WG por (pg, ib), 256 *threads* = 16 tokens × 16 lanes de 8 k).
- **Somas parciais por lane:** para cada token, cada lane soma `|y|` dos seus 8 k **por unidade** (`u(k)` do §1.3), na ordem de k. Com F2, os 8 k de uma lane podem cair nas duas unidades (lanes ímpares com k < 80).
- **Redução:** pela LDS, na árvore 8/4/2/1 do `yq` atual, uma por unidade.
- **Escala:** `Δ = max_u L1_u / (32767 − n_u/2 − 16)` em fp32 (F2: divisores 32 721 e 32 717; F1: 32 687). Depois `inv = Δ > 0 ? 1/Δ : 0` e `q = int(roundEven(y·inv))`.
- **Pós-cheque inteiro** (nunca deve disparar):
  1. somar `|q|` por unidade em `int`, com a mesma árvore;
  2. se algum `> 32767`, refazer o bloco com `Δ ← 2Δ` (a garantia passa a ter folga de 2×);
  3. contar o evento num contador de depuração (`GGML_VK_POLARIS_PF_DEBUG`).
- **Saídas:**
  - `yq[(pg·K + k)·8 + p] = uint(q(2p) + 65536·q(2p+1))`, o par **linear** em complemento de 2, já no formato que a montagem soma;
  - `ys[(pg·nb + ib)·16 + j] = Δ`;
  - `yc` não é gravado.
- **Tokens ≥ N:** `q = 0` e `Δ = 0`.
- **Não finitos:** com `L1 = inf/NaN`, a escala zera o bloco (mesmo comportamento do `yq` int8). Fica registrado como diferença conhecida para o fp32.

### 5.2 GEMM `l16` (diferença contra o `ptq1_0_pf_l8.comp` do 1064)

```glsl
// L16: o preparo ja grava Y = q0 + 65536 q1 (mod 2^32), q em int16 com sum|q| <= 32767 por unidade de descarga
#if L16
uint ypair(const uint yb, const uint k) { return yq[yb + k * NP]; }
#else
uint ypair(const uint yb, const uint k) { return (yq[yb + k * NP] & PF8_MASK) - 0x00800080u; }
#endif
...
    for (uint ib = 0u; ib < pc.nb; ++ib) {
        ...                                   // prefetch das palavras de peso (igual)
        const float dr = unpackHalf2x16(((cz >> 8u) & 0xFFu) | ((cz >> 16u) & 0xFF00u)).x;   // antes do laco de estagios
        const uint sbase = (tn * pc.nb + ib) * (2u * NP);
#define FLUSH_ALL() [[unroll]] for (uint p = 0u; p < NP; ++p) { pf8_flush(acc[p], dr, ys[sbase + 2u * p], ys[sbase + 2u * p + 1u], accf[2u * p], accf[2u * p + 1u]); acc[p] = 0u; }
        [[unroll]] for (uint st = 0u; st < 2u; ++st) {
            ...                               // montagem + 12 bytes de qs (igual)
#if FLUSHU == 2
            if (st == 0u) { FLUSH_ALL() }     // fim da unidade 0 = bytes 0..11 (60 elementos)
#endif
            ...                               // bytes qh no estagio 1 (igual); barrier()
        }
        FLUSH_ALL()                            // fim do bloco
    }
```

- O resto é idêntico: montagem, índices 27+9, `ds_read2_b32`, ordem dos WGs e epílogo `pf8_flush`.
- **Exatidão:** a conta inteira é a mesma da P1-L. Só a cota mudou (§1.2). `pf8_flush` continua com `fma(float(F), dr·s, c)`, e F cabe exato em fp32.
- **Arquivo de referência:** `l16.comp` (não publicado). Foi gerado a partir do 1064 e conferido no ACO (§4).

### 5.3 Gates offline (antes de qualquer GPU)

| Gate | Critério |
|---|---|
| ACO | `l16` ≤ 64 VGPR, 4 waves, 0 scratch, LDS 32 256; `yq16` ≤ 32 VGPR, 0 scratch |
| Modelo C++ (estender `tests/kernel/test_p1_s8_vk.cpp`) | Preparo `yq16` e GEMM L16 em C++, reproduzindo a ordem das somas fp32 do shader (8 em ordem de k por lane, árvore 8/4/2/1) e o `fma` do epílogo |
| Lavapipe, 19 formas | `yq16` == modelo e `l16` == modelo, **bit a bit**, para **as duas** variantes (F2 em `l16`, F1 em `l16f1`), cada uma contra o modelo do seu próprio `FLUSHU` |
| Casos adversários (novos) | (a) blocos planos ±c com w = sinal(y) em todo k (atinge \|F\| = Σ\|q\|); (b) um pico (y₀ = 1e3, resto 1e-3); (c) todos com o mesmo sinal e trits todos +1; (d) toda a massa numa só unidade; (e) bloco zero. Em todos: \|F\| ≤ 32 767 no modelo, saída == modelo e pós-cheque nunca disparado |
| NMSE contra o `pf` fp32 (dados gaussianos) | F2 ≤ 1e-6, F1 ≤ 3e-6 (esperado ~2e-7 / ~7e-7) |

### 5.4 Efeito no 1060 (emissores Q8 → emissores L16)

- O contrato `pf8_emit` do `prefill-epilogue-1060.md` §4.1 muda em três pontos:
  - a escala vem da L1 por unidade, não do `amax`;
  - grava o par linear int16;
  - não grava `yc`.
- **Bytes:** os mesmos (2 B por elemento em `yq`).
- **As duas variantes:** como o F1 é a reserva, o emissor também tem de sair com os dois mapas de unidade (`FLUSHU=1|2`), escolhido pelo mesmo modo do host que escolhe a GEMM.
- O produtor (norma/GLU/GDN-OUT + FWHT) já tem a linha inteira do token. Ele calcula as 2 L1 por bloco com a mesma árvore e usa a mesma função `pf16_quant`, movida para o `.glsl` comum.
- **Gate do emissor:** bytes idênticos ao `yq16`.
- O 1060 em modo int8 deixa de ser o alvo; o alvo passa a ser o 1060 em modo L16.

## 6. Gate na GPU (barato; escrever o job só depois do build do 1069)

1. **Microbench no mesmo processo:** `l8` (int8) × `l16` (F2) × `l16f1` (F1), com as formas reais do 27B (M = 5120/6144/17408/248 320 × K = 5120/6144/17408, N = 512) e o sclk amostrado. Pode usar o `test-backend-ops perf` com o env de cada modo, ou o `ubench_u7` com os SPV reais.
   - **Gate:** `t(l16)/t(l8) ≤ 1,04` para o F2 ficar como padrão. Acima disso, o padrão passa ao F1, que deve dar `≤ 1,02`.
2. **Mini (D-40: só fumaça e hash, sem KLD):** carrega e gera, e o hash do `llama-ptq1-mm-hash` é estável entre 2 execuções (determinismo).
3. **27B, KLD 4×512 ub512 contra REF (`pf`/`pf2` fp32):** é o mesmo passo 4 do `00zdg-890`, com um braço L16 a mais (minutos de GPU).
   - **Gate D-48 (vira padrão sem nova consulta):** KLD < 1e-5, |ΔPPL| ≤ 0,1%, greedy ≥ 29/30, `nonfinite` 0, VGPR ≤ 64 e scratch 0. Ele é mais estrito que o D-25 e dispensa o D-25b.
   - **Coerência com este doc:** o KLD da GPU deve ficar a ≤ 2× do número de CPU do §3. Os valores brutos, com o piso, são 2,9e-6 (F1) e 1,4e-6 (F2). O RMS Δp deve ficar a ≤ 1,5× de 0,039% (F1) / 0,023% (F2).
     - Se passar disso, o kernel não implementa a numérica modelada: é bug, não ruído.
     - O braço int8 (`lut`) do mesmo job deve dar ~8e-5 e RMS Δp ~0,24%. Ele serve de controle do método.
4. **pp512 ABBA** (mini para o relativo, 27B só no RC): L16 contra P1-L int8, com sclk/temp/W por linha.
   - **Gate:** ≥ 0,96× (F2) ou ≥ 0,98× (F1).

## 8. Riscos e notas

| Risco | Efeito | Mitigação |
|---|---|---|
| Estouro de um campo de 16 bits (troca de sinal de F) | Erro catastrófico num bloco | Cota L1 provada + margem 16 + pós-cheque inteiro com `Δ ← 2Δ` + casos adversários no lavapipe |
| Ordem das somas da L1 diferente entre GPU e modelo | Δ difere em 1 ulp, q muda: o gate bit-exato quebra | O modelo C++ replica a ordem do shader (§5.3). Se o ACO reassociar, usar `precise` nas somas |
| F2 custa mais que o estimado | −5% ou mais na GEMM | O microbench decide F1 × F2; F1 é a reserva |
| A medida de CPU não representa a GPU | KLD diferente | Gate de coerência ≤ 2× (§6.3) |
| Mesa 26.2.4 ±8 VGPR | 64 → 72: 3 waves | Pré-*sched* da P1-L = 51; ler as estatísticas reais no passo 1 |
| MTP: o 1074 (int16×2 no *verify*) pode usar o mesmo truque | Qualidade ~fp32 no *verify* | O D-48 permite o L16 em todo o caminho do MTP, mas o D-45 exige logits idênticos para qualquer N. Então é **tudo ou nada**: *verify* e N=1 (decode) na mesma numérica L16, ou ambos em fp32. Um *verify* em L16 contra o N=1 em fp32 quebra o D-45. O decode GEMV em L16 é um desenho à parte (não é a GEMM da P1-L) e fica para decidir com o 1074 |
