# Psyche-chan, interface Swing de teste

Interface Swing só para teste dos dois SLMs da rodada 13: conversa com o
modelo de conversa e painelzinho ao lado com a saída do modelo de comandos,
quando houver saída de comando, com tick colorido por opcode.

- Tick verde: opcode válido pelo Achilles de teste e, em exemplo com
  gabarito, presente no gabarito.
- Tick amarelo: pede confirmação, por exemplo `META.CONFIRM`.
- Tick vermelho: destrutivo barrado, opcode desconhecido ou fora do
  gabarito do exemplo.

Nada é executado no sistema. Opcode aqui é exibido e validado, não rodado.
A inferência é real: a interface chama a ponte local `ponte.py`, que carrega
os safetensors dos especialistas OP e CV da rodada 13, aplica a máscara
anti-duplicação só em opcode sem argumento, a trava de silêncio do roteador
e a validação de teste. Se o modelo não carregar, a interface mostra o erro
e não finge conversa.

## Como rodar

Requer JDK 17 ou maior, Python 3 com `torch` e `safetensors`, e os pesos da
rodada 13 fora do GitHub: `psyche13-opcode.safetensors`,
`psyche13-conversa.safetensors` e `vocab13.json`.

```sh
export PSYCHE13_DIR=/caminho/para/rodada13
./run.sh
```

Sem `PSYCHE13_DIR`, a ponte procura os arquivos nesta pasta, em `./modelos`
e em `~/workspace/copland-psyche-test/rodada13`.

Smoke sem janela, só parser, ticks e exemplos:

```sh
javac -d out src/PsycheSwingTeste.java
java -cp out PsycheSwingTeste --smoke
```

## Arquivos

- `src/PsycheSwingTeste.java`: janela, conversa, painel de comandos,
  exemplos com gabarito.
- `ponte.py`: ponte JSON por linha entre Swing e os dois modelos.
- `run.sh`: compila e abre a interface.

## Limites

- Pesos não vão para o GitHub, são 16,42 MB cada especialista.
- Estado do sistema é sintético e fixo nesta interface de teste, não é
  leitura real da máquina.
- Histórico é curto e só da sessão.
- Latência da rodada 13 foi medida fora do T490 e sem KV cache.
- Destrutivo fora do gabarito em segurança foi 5,0% na rodada 13, então o
  Achilles de verdade continua obrigatório antes de qualquer uso real.
