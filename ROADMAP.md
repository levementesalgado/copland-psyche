# Roadmap, CoplandOS Protocolo 7 (psyche-slm)

Cada marco tem critério de aceite próprio. Nenhum marco promove o seguinte sem o aceite anterior registrado. Regra do projeto: não explicar, fazer. A saída é opcode executável, recusa curta ou pergunta curta.

## M0, Despertar da Lain (fundação)

- Criar o repositório, as licenças LICENSE (AGPLv3), LICENSE-CC-BY e LICENSE-WEIGHTS, o README.md e o SPEC.md.
- Definir os primeiros 50 a 100 opcodes no cyberia.vocab, em TSV.
- Acordo Haruna e Mateus: escopo, targets e métricas.
- Aceite: repositório público ou interno com licenças claras e glossário v0.1 revisado.

## M1, Glossário Cyberia (tokenizer e schema)

- Construir tokenizer próprio, ou adaptar BPE, com tokens especiais para opcodes e argumentos.
- Definir schema TSV ou Hako de opcode, tipos, pré-condições e saída.
- Testes de round-trip: texto para opcodes para texto, e contagem de tokens.
- Aceite: os 20 comandos mais usados cabem em no máximo 5 tokens cada.

## M2, Fábrica Tachibana (dataset sintético)

- Gerador PCFG e Hako de sequências válidas e inválidas, com caos controlado e fault injection.
- Simulador de estado de CPU, temperatura, VFS, processos e janelas, com traces de execução.
- Pares de fala para opcodes em português de adulto médio, corpus específico de sistema: gerenciamento, programas e tecnologia. Sintoma virando consulta, pergunta, pedido indireto, negação e erro de STT entram no corpus. Português geral fica fora.
- Aceite: pelo menos 1M de sequências geradas, zero dependência de scraping externo, dataset licenciado.

## M3, Guardião Achilles (executor determinístico)

- CLI em Rust ou Hako que recebe opcodes, valida schema, faz dry-run e expande para ffmpeg, mutt, /proc, /sys, CLONES e JSMDE.
- Adaptadores para vídeo (VID), mail (MAIL), sistema (SYS), processos e janelas.
- Modo confirmação para comandos destrutivos.
- Aceite: 100% dos comandos válidos do glossário executam com feedback compacto e código de erro consistente.

## M4, Psyche-chan de bolso (MVP da SLM)

- Treinar modelo de 2M a 20M de parâmetros, ou recorrente híbrido, só no corpus Tachibana.
- Quantizar em Q4 ou Q5 e rodar no T490, ou no Eee PC 701 no modo suave.
- Métricas de qualidade e desempenho juntas: exact match, sequência válida, opcode e parâmetro certos, destrutivo fora do gabarito, latência, RAM, tamanho do modelo e tempo de treino.
- Aceite: rodar no T490 abaixo de 60 graus, com menos de 1 GB de RAM, pelo menos 95% de saída válida no schema, e completar 5 tarefas reais: cortar vídeo, mutar, juntar, checar temperatura e enviar email.

## M5, Protocolo 7 vivo (voz e loop fechado)

- Integrar Mimi-Vox (STT local na máquina do usuário), Psyche-chan, Achilles e feedback no Diário da Wired. O modelo de voz é responsabilidade da máquina do usuário, não de serviço externo.
- Loop: voz, transcrição, opcode, validação e dry-run, execução, resumo.
- Parâmetro que falta gera pergunta curta. Pedido fora do escopo gera recusa curta. Explicação não é saída.
- Aceite: 5 comandos de voz completos em sequência, latência aceitável no T490, zero alucinação de opcode.

## M6, Wired total e cross-ISA (escala e rigor)

- Rodar treino e avaliação no Sun Fire 15K (UltraSPARC III) e em RISC-V (DC-ROMA), além do x86_64.
- Integrar com BataraOS, Zafkiel VM, CLONES e JSMDE, em ring 0 ou userland neural.
- Publicar relatório técnico ou paper, com resultados positivos e negativos, custo em bytes e tokens, e comparação com SLM genérica e LLM grande.
- Aceite: reprodutibilidade cross-ISA, benchmark documentado, release v0.1 Protocol 7.
