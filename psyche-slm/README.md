# Psyche-chan, psyche-slm

Treino, inferência e quantização da SLM local do CoplandOS. Entrada é transcrição de voz, saída é opcode executável. Não explica. Decoder pequeno, híbrido recorrente ou neuro-simbólico com CtxTable e shards no estilo AMADEUS. Runtime Wired-Cortex em Rust, CPU-only. Precisão e desempenho medidos juntos: exact, válida, destrutivo fora do gabarito, latência, RAM e tamanho.

Marco M4 do ROADMAP.md. Modo NAVI no T490: menos de 1 GB de RAM, mais de 50 tok/s, pelo menos 95% de saída válida no schema.
