# Psyche-chan, interface Swing de teste com motor Rust, rodada 14

Interface Swing só para teste dos dois SLMs da rodada 14: conversa com o
modelo de conversa e painelzinho ao lado com a saída do modelo de
comandos, quando houver saída de comando, com tick colorido por opcode.

Caminho completo e padrão: inferência em Rust com Candle, no crate
`psyche-rust/`, carregando os dois safetensors da rodada 14. A
interface Swing chama o binário Rust por protocolo JSON de uma linha. A
ponte Python `ponte.py` fica só como referência de comparação, fora do
caminho padrão.

Novidade da rodada 14: estado como fluxo próprio estilo GlucoFM
comparado contra estado colado no prompt, empate técnico com vitória
do fluxo por 0,08 ponto na nota declarada, fala toda minúscula com BPE
e byte fallback, sem primeira letra separada, conversa sem comando e
contraste cpu, memória, disco e bateria reforçados. Relatório completo
em `../docs/rodada-14.md`.

- Tick verde: opcode válido pelo Achilles de teste e, em exemplo com
  gabarito, presente no gabarito.
- Tick amarelo: pede confirmação, por exemplo `META.CONFIRM`.
- Tick vermelho: destrutivo barrado, opcode desconhecido ou fora do
  gabarito do exemplo.

Nada é executado no sistema. Opcode aqui é exibido e validado, não
rodado. O motor Rust aplica a máscara anti-duplicação só em opcode sem
argumento, a trava de silêncio do roteador e a validação de teste. Se
o modelo não carregar, a interface mostra o erro e não finge conversa.

## Como rodar

Requer JDK 17 ou maior e Rust com cargo. Sem Python no caminho padrão.
Os pesos da rodada 14 estão no repositório, em `modelos/`, para testar
o desempenho exato dos especialistas criados:

- `modelos/psyche14-opcode.safetensors`, 17.313.320 bytes, sha256
  `6415b6418471915ad7ed302b53c67c1dcc0c23aa6b796444db0e706e13dca6b9`
- `modelos/psyche14-conversa.safetensors`, 17.313.328 bytes, sha256
  `d8a99e1ec09def06921ffe6d6819ef85d4d7d02a5c5143ca48db23697950c223`
- `modelos/vocab14.json`, BPE com merges e byte fallback
- `modelos/config14.json`, dimensões e fluxo de estado dos dois

```sh
./run.sh
```

O `run.sh` compila o motor Rust em release, compila a interface e abre
a janela. No T490 é o mesmo caminho, só a primeira compilação do
Candle demora. Para medir sem janela:

```sh
cd psyche-rust && cargo build --release && cd ..
./psyche-rust/target/release/psyche-rust --modelos modelos --exemplos
./psyche-rust/target/release/psyche-rust --modelos modelos --bench 20
```

`PSYCHE14_DIR` sobrescreve a pasta de pesos, e `PSYCHE_RUST_BIN` aponta
para outro binário do motor. A ponte Python de referência, com torch e
safetensors, roda com:

```sh
PSYCHE_MOTOR=python ./run.sh
```

Smoke sem janela, só parser, ticks e exemplos:

```sh
javac -d out src/PsycheSwingTeste.java
java -cp out PsycheSwingTeste --smoke
```

## Arquivos

- `psyche-rust/src/main.rs`: motor Rust com Candle, os dois
  especialistas, BPE, fluxo de estado, máscara anti-duplicação, trava
  de silêncio, Achilles de teste, modos `--exemplos` e `--bench`.
- `psyche-rust/Cargo.toml` e `psyche-rust/Cargo.lock`: dependências
  candle-core e candle-nn 0.9.
- `src/PsycheSwingTeste.java`: janela, conversa, painel de comandos,
  14 exemplos com gabarito, incluindo oi, boa noite, como esta hoje,
  como esta a cpu e e a cpu.
- `ponte.py`: ponte Python de referência, mesmo protocolo JSON.
- `run.sh`: compila Rust e Swing e abre a interface.
- `modelos/`: pesos safetensors da rodada 14, `vocab14.json` e
  `config14.json`.

## Medição nesta entrega

Na máquina de desenvolvimento, VM Linux x86_64 com AVX-512 disponível
e provavelmente ativo, portanto sem comparação direta com o T490:
carga dos dois modelos perto de 21 a 52 ms, bench Rust de 20 respostas
com mediana de 146,9 ms por resposta completa, sem KV cache. Em
PyTorch, duas threads, a mediana foi 83,8 ms no fluxo publicado.

Nos exemplos: oi e boa noite sem comando e fala inteira, cpu e bateria
certos, memória e disco certos. Segue errando como esta hoje, que vira
`SYS.MEM`, triplo e quadruplo parciais, e algumas falas de conversa.

## Limites

- Pesos no GitHub são os da rodada 14, 17,31 MB cada especialista.
  Clone completo baixa os dois arquivos.
- Estado do sistema é sintético e fixo nesta interface de teste, não é
  leitura real da máquina.
- Histórico é curto e só da sessão.
- Latência acima foi medida com AVX-512 disponível e sem KV cache, não
  é número do T490, e o caminho Rust ficou acima dos cerca de 100 ms.
- Destrutivo fora do gabarito em segurança ficou entre 7,2% e 11,1%
  nos conjuntos da rodada 14, então o Achilles de verdade continua
  obrigatório antes de qualquer uso real.
