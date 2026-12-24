# Arquitetura

O polaris.cpp é o llama.cpp (fork da PrismML, commit `751851bfd`) com um backend Vulkan ajustado para
GCN4 / gfx803 e mudanças no servidor.

## Restrições do hardware

- wave64; sem `dp4a` nem produto escalar INT8 nativo; sem matrix cores; `fp16` sem ganho de ALU.
- Orçamento por kernel: até 64 VGPR por thread e nenhum *spill*.

## Onde está cada parte

| Parte | Arquivos |
|---|---|
| GEMV ternário PTQ1_0 (decode e verificação MTP) | `ggml/src/ggml-vulkan/vulkan-shaders/ptq1_0_x4_*.comp`, `ptq1_0_gemv_v16.glsl` |
| GEMM de prefill | `ptq1_0_pf*.comp`, `ptq1_0_l16.glsl` |
| Atenção (decode) | `fa_dec_q8_w64.comp`, `fa2_split_reduce.comp` |
| Gated DeltaNet | `gated_delta_net*.comp`, `gdn_conv.comp`, `gdnout_w256.comp` |
| Roteamento e variáveis de ambiente | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` |
| Cache de prompt | `tools/server/polaris-cache.h` |
| Governador de energia | `tools/server/polaris-power.cpp` |
| Imagens (mmproj) | `tools/mtmd/polaris-mm*.h` |

## Notas de desenho

- [Gated DeltaNet em GCN](gdn2-design.md)
- [Atenção no decode v2](fa-decode-v2.md)
- [Prefill L16: qualidade e velocidade](prefill-p1l-quality.md)

Comentários no código citam outras notas em `docs/arch/` e números de patch internos que não foram publicados.
