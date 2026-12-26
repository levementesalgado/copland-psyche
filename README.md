# CoplandOS, Protocolo 7 (psyche-slm)

Close the world, Open the nExt.

Uma SLM (Small Language Model) local, determinística e de baixo recurso para ser o shell e daemon neural nativo do CoplandOS.

Alvo: rodar desde o T490 (i7-8665U, AVX2, CPU-only) até o Sun Fire 15K, Sun2 e RISC-V, com memória explícita, opcodes nativos e validação fora do modelo.

Este repositório é separado do sistema. Ele guarda a ideia, a especificação e o plano da SLM. Nada aqui substitui o CoplandOS nem o BataraOS.

## Pitch

CoplandOS Protocolo 7, psyche-slm: uma SLM treinada do zero só para o CoplandOS, com ISA e opcodes nativos no tokenizer, memória explícita e validação determinística fora do modelo. Zero alucinação de mundo externo. Zero nuvem. Roda do T490 ao Sun Fire 15K. Código AGPLv3, docs CC BY 4.0, pesos sob licença aberta de pesquisa. O Protocolo 7 vira fala, opcode e execução verificável.

## Nomes do ecossistema

| Componente | Nome | Função |
| --- | --- | --- |
| Projeto e SLM | Psyche-chan (psyche-slm) | Modelo neural local que só conhece o CoplandOS |
| Tokenizer e léxico | Glossário Cyberia (cyberia.vocab) | Vocabulário atômico de opcodes, argumentos e feedback |
| Gerador de dataset | Fábrica Tachibana (tachibana-gen) | PCFG e Hako gerando milhões de traços válidos e inválidos |
| Validador e executor | Guardião Achilles (achilles-exec) | Parser, typechecker, dry-run e adaptadores ffmpeg, mutt, procfs, sysfs |
| Motor de inferência | Wired-Cortex, Ctx-Psyche | Runtime CPU-only em Rust, pode plugar CtxTable e shards do AMADEUS |
| Front-end de voz | Mimi-Vox (mimi-vox) | STT local leve, Whisper.cpp, Vosk ou sherpa-onnx |
| Feedback e logs | Diário da Wired | Formato compacto de estado e resultado para o contexto |
| Persona e system prompt | Psyche-chan | Direta, calma, nya só em debug, zero alucinação fora do domínio |
| Validação cross-ISA | Protocolo 7-Sun | Testes determinísticos em x86_64, UltraSPARC III e RISC-V |
| Modo econômico | Modo NAVI | Rodar quantizado no T490 e no Eee PC 701 sem swap |

## Escopo fechado

O que ela sabe, via opcodes:

- Vídeo e áudio: VID.CUT, VID.JOIN, VID.MUTE, VID.BGM, AUD.MIX, AUD.VOL.
- Sistema: SYS.TEMP, SYS.CPU, SYS.MEM, SYS.DISK, SYS.UPTIME.
- Comunicação: MAIL.SEND, MAIL.LIST, via Mutt e msmtp.
- Sistema operacional: PROC.LIST, PROC.KILL, WIN.FOCUS, WIN.CLOSE, FS.LS, FS.RM com confirmação.
- Navegação e Wired: NET.STATUS, NET.PING, APP.LAUNCH.

Fora do escopo, ela não sabe e não inventa: geografia, política, poesia, flags obscuras de CLI fora do schema e código arbitrário sem validação.

## Arquitetura

- Modelo base: decoder pequeno, de 2M a 20M de parâmetros para o MVP no T490, ou híbrido recorrente (RWKV, Mamba, DeltaNet), ou neuro-simbólico usando CtxTable e shards no estilo AMADEUS.
- Vocabulário: de 4k a 16k tokens. Opcodes e argumentos comuns valem 1 token.
- Entrada: texto curto, transcrição de voz, ou sequência de estado (PROMPT).
- Saída: sequência curta de opcodes tipados em sintaxe Hako ou TSV, nunca bash livre sem validação.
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

Ideia anotada em 2026-12-26 a partir de conversa de Mateus com a DeepSeek, para o CoplandOS da Haruna. Este texto organiza aquela referência. Decisões de escopo, targets e métricas ainda precisam de acordo com a Haruna, como pede o marco M0 do ROADMAP.md.
