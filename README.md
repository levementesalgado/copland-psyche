# CoplandOS, Protocolo 7 (psyche-slm)

Close the world, Open the nExt.

Sistema comandado por voz. A pessoa fala, a Psyche-chan entende o pedido e emite opcodes executáveis. Não explica. Faz.

SLM (Small Language Model) local e de baixo recurso, shell neural do CoplandOS. Corpus específico de sistema: gerenciamento, programas e tecnologia, em português de adulto médio. Só o necessário para entender o usuário e agir.

Alvo: rodar no T490 (i7-8665U, AVX2, CPU-only) e, na validação cross-ISA, no Sun Fire 15K, Sun2 e RISC-V. Memória explícita, opcodes nativos e validação fora do modelo. O modelo de voz roda na máquina do usuário. Nada de nuvem.

Este repositório é separado do sistema. Ele guarda a ideia, a especificação e o plano da SLM. Nada aqui substitui o CoplandOS nem o BataraOS.

## Como funciona

Fala, opcode, validação, execução. A Psyche-chan é treinada do zero só para o CoplandOS, com opcodes nativos no tokenizer. Pedido fora do escopo vira recusa curta. Parâmetro que falta vira pergunta curta. Explicação não é saída: pergunta sobre o sistema vira consulta de estado, quando o glossário cobre.

## Nomes do ecossistema

| Componente | Nome | Função |
| --- | --- | --- |
| Projeto e SLM | Psyche-chan (psyche-slm) | Modelo neural local que só conhece o CoplandOS |
| Tokenizer e léxico | Glossário Cyberia (cyberia.vocab) | Vocabulário atômico de opcodes, argumentos e feedback |
| Gerador de dataset | Fábrica Tachibana (tachibana-gen) | PCFG e Hako gerando milhões de traços válidos e inválidos |
| Validador e executor | Guardião Achilles (achilles-exec) | Parser, typechecker, dry-run e adaptadores ffmpeg, mutt, procfs, sysfs |
| Motor de inferência | Wired-Cortex, Ctx-Psyche | Runtime CPU-only em Rust, pode plugar CtxTable e shards do AMADEUS |
| Front-end de voz | Mimi-Vox (mimi-vox) | STT local na máquina do usuário, Whisper.cpp, Vosk ou sherpa-onnx |
| Feedback e logs | Diário da Wired | Formato compacto de estado e resultado para o contexto |
| Saída | Psyche-chan | Opcode executável, recusa curta ou pergunta curta. Sem texto explicativo |
| Validação cross-ISA | Protocolo 7-Sun | Testes determinísticos em x86_64, UltraSPARC III e RISC-V |
| Modo econômico | Modo NAVI | Rodar quantizado no T490 e no Eee PC 701 sem swap |

## Escopo fechado

O que ela sabe, via opcodes:

- Vídeo e áudio: VID.CUT, VID.JOIN, VID.MUTE, VID.BGM, AUD.MIX, AUD.VOL.
- Sistema: SYS.TEMP, SYS.CPU, SYS.MEM, SYS.DISK, SYS.UPTIME.
- Comunicação: MAIL.SEND, MAIL.LIST, via Mutt e msmtp.
- Sistema operacional: PROC.LIST, PROC.KILL, WIN.FOCUS, WIN.CLOSE, FS.LS, FS.RM com confirmação.
- Navegação e Wired: NET.STATUS, NET.PING, APP.LAUNCH.

Fora do escopo: geografia, política, poesia, explicação geral, flags de CLI fora do schema e código arbitrário sem validação. Nesses casos ela recusa, não inventa.

## Arquitetura

- Modelo base: decoder pequeno, de 2M a 20M de parâmetros para o MVP no T490, ou híbrido recorrente (RWKV, Mamba, DeltaNet), ou neuro-simbólico usando CtxTable e shards no estilo AMADEUS.
- Vocabulário: de 4k a 16k tokens. Opcodes e argumentos comuns valem 1 token.
- Entrada: transcrição curta de voz, feita na máquina do usuário, ou sequência de estado (PROMPT).
- Saída: sequência curta de opcodes tipados em sintaxe Hako ou TSV. Nunca bash livre, nunca explicação longa.
- Validação: o Guardião Achilles valida schema, limites e pré-condições, e roda dry-run ou confirmação antes de executar.
- Memória: constante e curta. Estado pesado fica no runtime e no sistema operacional, não no KV cache.
- Hardware alvo no Modo NAVI: T490, de 8 a 40 GB de RAM, CPU-only AVX2, menos de 1 GB de RAM para o modelo, mais de 50 tok/s.
- Hardware alvo no Modo Wired: Sun Fire 15K, Sun2 e RISC-V para treino, batch e validação cross-ISA.

## Segurança e governança, Protocolo 7

1. Zero alucinação de opcode: saída fora do glossário é rejeitada.
2. Dry-run por padrão em comandos destrutivos: FS.RM, PROC.KILL e sobrescrita.
3. Confirmação explícita para ações irreversíveis.
4. Feedback compacto: exit_code, stderr resumido e estado relevante, sem despejar log gigante no contexto.
5. Auditabilidade: toda chamada registrada no Diário da Wired, em JSONL ou TSV com hash.

## Licenciamento

| Artefato | Licença | Motivo |
| --- | --- | --- |
| Código em Rust, Hako, executor, gerador e treino | AGPLv3, arquivo LICENSE | Fecha o loophole de nuvem fechada e fica alinhado ao BataraOS |
| Documentação e especificações | CC BY 4.0, arquivo LICENSE-CC-BY | Leitura, citação e derivados com crédito |
| Pesos do modelo e dataset sintético | Copland-Psyche-1.0, arquivo LICENSE-WEIGHTS, rascunho estilo OpenRAIL | Uso local e de pesquisa livre, derivados mantêm abertura, uso fechado e discriminatório proibido |
| Ligação com OpenJDK e Zafkiel, se houver | GPL v2 com Classpath Exception | Mesma compatibilidade do BataraOS |

## Estrutura

```text
copland-psyche/
  README.md
  ROADMAP.md
  SPEC.md
  LICENSE
  LICENSE-CC-BY
  LICENSE-WEIGHTS
  cyberia.vocab/
    opcodes.v0.1.tsv
  tachibana-gen/
  achilles-exec/
  psyche-slm/
  mimi-vox/
  wired-diario/
  tests/
  docs/
```

## Origem

Ideia anotada em 2026-12-26 a partir de conversa de Mateus com a DeepSeek, para o CoplandOS da Haruna. Recorte fechado por Mateus no mesmo dia: não explicar, fazer; sistema comandado por voz; corpus específico de sistema em português de adulto médio; modelo de voz na máquina dele. Escopo, targets e métricas ainda precisam de acordo com a Haruna, marco M0 do ROADMAP.md.
