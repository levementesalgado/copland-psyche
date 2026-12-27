# SPEC, contrato técnico da Psyche-chan

Especificação inicial, v0.1, organizada em 2026-12-26 a partir da referência de Mateus com a DeepSeek. Escopo, targets e métricas finais dependem de acordo com a Haruna, marco M0 do ROADMAP.md.

## 1. O que o modelo é

- SLM local e de baixo recurso. Sistema comandado por voz: a pessoa fala, o modelo emite opcode executável, o Achilles valida e executa. Não explica. Faz.
- Separada do sistema: este repositório não é o CoplandOS nem o BataraOS.
- Só conhece o CoplandOS e o glossário de opcodes. Corpus específico de sistema, português de adulto médio: gerenciamento, programas e tecnologia. Fora do domínio, recusa curta. Parâmetro que falta, pergunta curta.

## 2. Escopo fechado

Famílias de opcode da v0.1, detalhadas em cyberia.vocab/opcodes.v0.1.tsv, com 68 opcodes:

- VID: cortar, juntar, mutar, música de fundo, aparar, velocidade, redimensionar, converter, miniatura e metadados de vídeo.
- AUD: misturar, volume, cortar, juntar, converter, normalizar, extrair e metadados de áudio.
- SYS: temperatura, CPU, memória, disco, uptime, bateria, data, usuário, máquina e serviços.
- MAIL: enviar, listar, ler, buscar, responder e apagar, via Mutt e msmtp.
- PROC e WIN: listar, detalhar e encerrar processos; listar, focar, fechar, minimizar e maximizar janelas; abrir aplicativo.
- FS: listar, remover, mover, copiar, criar diretório, detalhar, buscar, tamanho, abrir e compactar.
- NET: estado, ping, IP, wifi, DNS, velocidade, portas e download.
- META: ajuda, pedir parâmetro que falta, recusar fora do escopo, confirmar, cancelar e estado do modelo.

Fora do escopo: geografia, política, poesia, explicação geral, flags de CLI fora do schema e código arbitrário sem validação. Pergunta sobre o estado do sistema vira consulta, quando o glossário cobre.

## 3. Arquitetura

- Modelo base: decoder pequeno, de 2M a 20M de parâmetros para o MVP no T490, ou híbrido recorrente (RWKV, Mamba, DeltaNet), ou neuro-simbólico usando CtxTable e shards no estilo AMADEUS.
- Vocabulário: de 4k a 16k tokens, Glossário Cyberia. Opcodes e argumentos comuns valem 1 token.
- Entrada: transcrição curta de voz do Mimi-Vox, rodando na máquina do usuário, ou sequência de estado (PROMPT).
- Saída: sequência curta de opcodes tipados em sintaxe Hako ou TSV, recusa curta ou pergunta curta. Nunca bash livre. Nunca explicação longa.
- Memória: constante e curta. Estado pesado fica no runtime e no sistema operacional, não no KV cache.
- Decodificação restrita ao glossário: opcode fora do schema não sai. Placeholder de parâmetro sem valor extraído não sai, vira pergunta curta.

## 4. Formato de opcode

Cada linha do glossário tem as colunas: opcode, categoria, descrição, argumentos, tipos, pré-condições, destrutivo, confirmação e saída.

Tipos usados na v0.1: path, path[], tempo, float, int, enum, texto, email, url e duração. O sufixo ? marca argumento opcional.

Exemplo de sequência de saída, em TSV conceitual:

```text
VID.CUT	entrada.mp4	00:01:00	00:02:30	saida.mp4
SYS.TEMP
MAIL.SEND	destino@exemplo.org	assunto	corpo
```

## 5. Validação, Guardião Achilles

O modelo propõe. O Achilles decide se executa.

1. Parser confere sintaxe Hako ou TSV e rejeita opcode fora do glossário.
2. Typechecker confere tipos, faixas e argumentos obrigatórios.
3. Pré-condições são checadas contra o estado real: arquivo existe, pid existe, janela existe, formato conhecido.
4. Comando destrutivo roda em dry-run por padrão e pede confirmação explícita: FS.RM, PROC.KILL, WIN.CLOSE, MAIL.DELETE, FS.MV com sobrescrita e qualquer sobrescrita de arquivo.
5. Adaptadores executam: ffmpeg para VID e AUD, Mutt e msmtp para MAIL, procfs e sysfs para SYS e PROC, e CLONES e JSMDE na integração com o BataraOS.
6. Feedback compacto volta para o contexto: exit_code, stderr resumido e estado relevante. Log gigante não entra no contexto.
7. Toda chamada é registrada no Diário da Wired, em JSONL ou TSV com hash, para auditoria.

## 6. Segurança e governança, Protocolo 7

1. Zero alucinação de opcode: saída fora do glossário é rejeitada.
2. Dry-run por padrão em comandos destrutivos.
3. Confirmação explícita para ações irreversíveis.
4. Feedback compacto, sem despejar log gigante no contexto.
5. Auditabilidade completa no Diário da Wired.
6. Parâmetro que falta gera pergunta curta via META.CLARIFY, nunca invenção.
7. Pedido fora do escopo gera META.REFUSE com motivo curto.

## 7. Hardware alvo

- Modo NAVI: T490 com i7-8665U, AVX2, CPU-only, de 8 a 40 GB de RAM. Modelo abaixo de 1 GB de RAM, mais de 50 tok/s, quantização Q4 ou Q5. Eee PC 701 como modo suave.
- Modo Wired: Sun Fire 15K com UltraSPARC III, Sun2 e RISC-V, para treino, batch e validação cross-ISA, Protocolo 7-Sun.
- Aceite do MVP, marco M4: T490 abaixo de 60 graus, menos de 1 GB de RAM, pelo menos 95% de saída válida no schema e 5 tarefas reais completas.

## 8. Dataset e treino

- Fábrica Tachibana gera pares de fala em português de adulto médio para opcodes, corpus específico de sistema, com PCFG e Hako, sequências válidas e inválidas, sintoma virando consulta, pergunta, pedido indireto, negação, erro de STT e fault injection.
- Simulador de estado de CPU, temperatura, VFS, processos e janelas produz traces de execução.
- Aceite do marco M2: pelo menos 1M de sequências, zero scraping externo, dataset licenciado.
- Treino só no corpus Tachibana. Nenhum dado pessoal entra sem permissão de todo mundo envolvido.

## 9. Voz e loop fechado

Loop do marco M5: voz, transcrição local do Mimi-Vox na máquina do usuário (Whisper.cpp, Vosk ou sherpa-onnx), opcode da Psyche-chan, validação e dry-run do Achilles, execução e registro no Diário da Wired. Resumo é estado compacto, não explicação.

## 10. Licenciamento

- Código: AGPLv3, arquivo LICENSE.
- Documentação e especificações: CC BY 4.0, arquivo LICENSE-CC-BY.
- Pesos e dataset sintético: Copland-Psyche-1.0, arquivo LICENSE-WEIGHTS, rascunho estilo OpenRAIL para revisão da Haruna.
- Ligação com OpenJDK e Zafkiel, se houver: GPL v2 com Classpath Exception.
